# Copyright 2026 INT21 AI
# SPDX-License-Identifier: MIT

import argparse
import importlib
import math
import os
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PROJECT = HERE.parents[0]
sys.path.insert(0, str(PROJECT))

import rmsnorm as rmsnorm_cuda


MN_PAIRS = [
    (32768, 256),
    (32768, 512),
    (32768, 1024),
    (32768, 2048),
    (32768, 4096),
    (32768, 8192),
    (32768, 16384),
    (32768, 32768),
    (32768, 65536),
    (16384, 131072),
    (8192, 262144),
]


def dtype_from_name(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return torch.float32
    raise ValueError(name)


@dataclass
class BenchEntry:
    x: torch.Tensor
    weight: torch.Tensor
    residual: Optional[torch.Tensor] = None
    rstd: Optional[torch.Tensor] = None
    dout: Optional[torch.Tensor] = None
    dresidual_out: Optional[torch.Tensor] = None
    x_bwd: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class QuackAPI:
    fwd_tuned: Callable
    bwd_tuned: Callable
    get_sm_count: Callable
    source: str
    root: str
    revision: str


class TensorPool:
    def __init__(self, entries):
        if not entries:
            raise ValueError("tensor pool must not be empty")
        self.entries = entries
        self.index = 0

    def next(self):
        entry = self.entries[self.index]
        self.index = (self.index + 1) % len(self.entries)
        return entry

    def __len__(self):
        return len(self.entries)

    def reset(self):
        self.index = 0


class ProviderTimingError(RuntimeError):
    def __init__(self, provider: str, trial: int):
        super().__init__(f"{provider} timing failed on trial {trial}")
        self.provider = provider


def first_error_line(exc: BaseException) -> str:
    for line in str(exc).splitlines():
        if line.strip():
            return line.strip()
    return type(exc).__name__


def is_expected_quack_unsupported(exc: BaseException) -> bool:
    message = str(exc).lower()
    return any(
        marker in message
        for marker in (
            "shared memory exceeds",
            "too many resources requested for launch",
        )
    )


def prepend_python_path(path: Path) -> None:
    path_str = str(path.resolve())
    if path_str not in sys.path:
        sys.path.insert(0, path_str)
    env_paths = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    env_paths = [p for p in env_paths if str(Path(p).resolve()) != path_str]
    os.environ["PYTHONPATH"] = os.pathsep.join([path_str, *env_paths])


def git_revision(path: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def guard_quack_candidate_launch_failures(tuner: Callable) -> None:
    original_bench = tuner._bench

    def guarded_bench(*args, **kwargs):
        try:
            return original_bench(*args, **kwargs)
        except Exception as exc:
            message = str(exc).lower()
            if type(exc).__name__ == "CUDADialectError" and any(
                marker in message
                for marker in (
                    "cudaerrorinvalidvalue",
                    "cudaerrorlaunchoutofresources",
                    "cudaerrormemoryallocation",
                )
            ):
                return [float("inf"), float("inf"), float("inf")]
            raise

    tuner._bench = guarded_bench


def prune_quack_bwd_impossible_smem(tuner: Callable) -> None:
    original_prune = tuner.early_config_prune

    def smem_prune(configs, named_args, **kwargs):
        candidates = (
            original_prune(configs, named_args, **kwargs)
            if original_prune is not None
            else configs
        )
        call_args = named_args | kwargs
        x = call_args["x"]
        dout = call_args["dout"]
        N = int(x.size(-1))
        props = torch.cuda.get_device_properties(x.device)
        max_smem = int(
            getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block)
        )
        valid = []
        for autotune_config in candidates:
            config = autotune_config.kwargs["config"]
            rows_per_cta = config.num_threads // config.threads_per_row
            tile_n = (N + config.cluster_n - 1) // config.cluster_n
            data_smem = (
                rows_per_cta
                * tile_n
                * config.smem_stages
                * (x.element_size() + dout.element_size())
            )
            if data_smem <= max_smem:
                valid.append(autotune_config)
        tuner.smem_configs_considered = len(candidates)
        tuner.smem_configs_pruned = len(candidates) - len(valid)
        return valid

    tuner.early_config_prune = smem_prune


def prune_quack_fwd_impossible_smem(tuner: Callable) -> None:
    original_prune = tuner.early_config_prune

    def smem_prune(configs, named_args, **kwargs):
        candidates = (
            original_prune(configs, named_args, **kwargs)
            if original_prune is not None
            else configs
        )
        call_args = named_args | kwargs
        x = call_args["x"]
        residual = call_args.get("residual")
        N = int(x.size(-1))
        props = torch.cuda.get_device_properties(x.device)
        max_smem = int(
            getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block)
        )
        element_bytes = x.element_size()
        if residual is not None:
            element_bytes += residual.element_size()
        valid = []
        for autotune_config in candidates:
            config = autotune_config.kwargs["config"]
            rows_per_cta = config.num_threads // config.threads_per_row
            tile_n_lower_bound = (N + config.cluster_n - 1) // config.cluster_n
            data_smem_lower_bound = rows_per_cta * tile_n_lower_bound * element_bytes
            if data_smem_lower_bound <= max_smem:
                valid.append(autotune_config)
        tuner.smem_configs_considered = len(candidates)
        tuner.smem_configs_pruned = len(candidates) - len(valid)
        return valid

    tuner.early_config_prune = smem_prune


def load_quack(quack_path: Optional[str]) -> QuackAPI:
    paths = []
    if quack_path:
        explicit = Path(quack_path).expanduser()
        if not explicit.exists():
            raise RuntimeError(f"--quack-path does not exist: {explicit}")
        paths.append(explicit)
    sibling = REPO / "quack"
    if sibling.exists():
        paths.append(sibling)
    for path in reversed(paths):
        prepend_python_path(path)

    rmsnorm_mod = importlib.import_module("quack.rmsnorm")
    config_mod = importlib.import_module("quack.rmsnorm_config")
    source_path = Path(rmsnorm_mod.__file__).resolve()
    source_root = source_path.parents[1]
    prepend_python_path(source_root)
    if paths and not source_path.is_relative_to(paths[0].resolve()):
        raise RuntimeError(
            f"Requested QuACK checkout {paths[0].resolve()}, but imported {source_path}"
        )
    missing = [
        name
        for name in ("rmsnorm_fwd_tuned", "rmsnorm_bwd_tuned")
        if getattr(rmsnorm_mod, name, None) is None
    ]
    if missing:
        source = getattr(rmsnorm_mod, "__file__", "<unknown>")
        raise RuntimeError(
            "Imported QuACK does not expose tuned RMSNorm entry points "
            f"{missing}; imported {source}. Pass --quack-path or QUACK_PATH "
            "pointing to a QuACK checkout with rmsnorm_fwd_tuned/rmsnorm_bwd_tuned."
        )
    guard_quack_candidate_launch_failures(rmsnorm_mod.rmsnorm_fwd_tuned)
    guard_quack_candidate_launch_failures(rmsnorm_mod.rmsnorm_bwd_tuned)
    prune_quack_fwd_impossible_smem(rmsnorm_mod.rmsnorm_fwd_tuned)
    prune_quack_bwd_impossible_smem(rmsnorm_mod.rmsnorm_bwd_tuned)
    return QuackAPI(
        fwd_tuned=rmsnorm_mod.rmsnorm_fwd_tuned,
        bwd_tuned=rmsnorm_mod.rmsnorm_bwd_tuned,
        get_sm_count=config_mod.get_sm_count,
        source=str(source_path),
        root=str(source_root),
        revision=git_revision(source_root),
    )


def quack_tuning_result(tuner: Callable, cache_size_before: int, force_retune: bool):
    cache_size_after = len(getattr(tuner, "cache", {}))
    bench_time = float(getattr(tuner, "bench_time", 0.0))
    timings = getattr(tuner, "configs_timings", {})
    best_config = getattr(tuner, "best_config", None)
    if best_config is None:
        raise RuntimeError("QuACK autotuner did not expose a selected config")
    if force_retune and (cache_size_after != cache_size_before + 1 or bench_time <= 0.0):
        raise RuntimeError(
            "QuACK force-retune was requested, but this case did not run a fresh autotune "
            f"(cache {cache_size_before}->{cache_size_after}, bench_time={bench_time})"
        )
    failed = 0
    for timing in timings.values():
        median = timing[0] if isinstance(timing, (tuple, list)) else timing
        failed += not math.isfinite(float(median))
    smem_pruned = int(getattr(tuner, "smem_configs_pruned", 0))
    return best_config, bench_time, len(timings), failed, smem_pruned


def print_quack_tuning(
    *,
    tuner: Callable,
    cache_size_before: int,
    force_retune: bool,
    op: str,
    variant: str,
    dtype: str,
    M: int,
    N: int,
):
    (
        best_config,
        tune_seconds,
        configs_benchmarked,
        configs_failed,
        configs_pruned_smem,
    ) = quack_tuning_result(tuner, cache_size_before, force_retune)
    print(
        f"quack_autotune op={op} variant={variant} dtype={dtype} M={M} N={N} "
        f"tune_s={tune_seconds:.3f} configs_benchmarked={configs_benchmarked} "
        f"configs_failed={configs_failed} configs_pruned_smem={configs_pruned_smem} "
        f"best_config={best_config}"
    )
    return (
        best_config,
        tune_seconds,
        configs_benchmarked,
        configs_failed,
        configs_pruned_smem,
    )


def make_pool(
    M: int,
    N: int,
    dtype: torch.dtype,
    backward: bool,
    residual: bool,
    pool_size: int,
):
    pool = []
    for _ in range(pool_size):
        x = torch.randn(M, N, device="cuda", dtype=dtype)
        weight = torch.randn(N, device="cuda", dtype=torch.float32)
        residual_tensor = torch.randn_like(x) if residual else None
        if backward:
            out, residual_out, rstd = rmsnorm_cuda.rmsnorm_fwd(
                x, weight, residual=residual_tensor, eps=1e-6, store_rstd=True
            )
            dout = torch.randn_like(out)
            dresidual_out = torch.randn_like(residual_out) if residual else None
            pool.append(
                BenchEntry(
                    x=x,
                    weight=weight,
                    residual=residual_tensor,
                    rstd=rstd,
                    dout=dout,
                    dresidual_out=dresidual_out,
                    x_bwd=residual_out if residual else x,
                )
            )
        else:
            pool.append(BenchEntry(x=x, weight=weight, residual=residual_tensor))
    torch.cuda.synchronize()
    return TensorPool(pool)


def time_ms(fn, pool: TensorPool, warmup: int, iterations: int) -> float:
    pool.reset()
    for _ in range(warmup):
        fn(pool.next())
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn(pool.next())
    stop.record()
    torch.cuda.synchronize()
    return start.elapsed_time(stop) / iterations


def time_providers(ptx_fn, quack_fn, pool, warmup, iterations, trials):
    timings = {"ptx": [], "quack": []}
    providers = {"ptx": ptx_fn, "quack": quack_fn}
    for trial in range(trials):
        order = ("ptx", "quack") if trial % 2 == 0 else ("quack", "ptx")
        for provider in order:
            try:
                timings[provider].append(time_ms(providers[provider], pool, warmup, iterations))
            except Exception as exc:
                raise ProviderTimingError(provider, trial) from exc
    return statistics.median(timings["ptx"]), statistics.median(timings["quack"])


def assert_close_chunked(actual: torch.Tensor, expected: torch.Tensor, *, atol: float, rtol: float):
    max_elems = int(os.environ.get("RMSNORM_COMPARE_CHUNK_ELEMS", str(16 * 1024 * 1024)))
    if actual.numel() <= max_elems or actual.dim() == 0:
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        return
    if actual.shape != expected.shape:
        raise AssertionError(f"shape mismatch: {actual.shape} != {expected.shape}")
    if actual.dtype != expected.dtype:
        raise AssertionError(f"dtype mismatch: {actual.dtype} != {expected.dtype}")
    if actual.device != expected.device:
        raise AssertionError(f"device mismatch: {actual.device} != {expected.device}")

    row_elems = actual[0].numel()
    rows_per_chunk = max(1, max_elems // row_elems)
    for start in range(0, actual.size(0), rows_per_chunk):
        end = min(start + rows_per_chunk, actual.size(0))
        actual_chunk = actual[start:end]
        expected_chunk = expected[start:end]
        close = torch.isclose(actual_chunk, expected_chunk, atol=atol, rtol=rtol)
        if not bool(close.all().item()):
            bad = ~close
            bad_count = int(bad.sum().item())
            max_abs_diff = float((actual_chunk.float() - expected_chunk.float()).abs().max().item())
            raise AssertionError(
                f"tensor mismatch in row chunk [{start}:{end}]: "
                f"{bad_count} elements differ, max_abs_diff={max_abs_diff}"
            )


def quack_fwd_tuned(api: QuackAPI, entry: BenchEntry):
    out = torch.empty_like(entry.x)
    residual_out = torch.empty_like(entry.x) if entry.residual is not None else None
    api.fwd_tuned(
        entry.x,
        entry.weight,
        out,
        residual=entry.residual,
        residual_out=residual_out,
        eps=1e-6,
        is_layernorm=False,
        per_head=False,
    )
    return out, entry.x if residual_out is None else residual_out, None


def quack_bwd_tuned(api: QuackAPI, entry: BenchEntry, has_residual: bool):
    x = entry.x_bwd
    dx = torch.empty_like(x)
    dresidual = None
    if (
        has_residual
        and entry.dresidual_out is not None
        and entry.dresidual_out.dtype != dx.dtype
    ):
        dresidual = torch.empty_like(x, dtype=entry.dresidual_out.dtype)

    per_head = x.dim() == 3
    N = x.size(-1)
    sm_count = api.get_sm_count(N, x.device)
    H = x.size(1) if per_head else None
    if per_head:
        sm_count = max(round(sm_count / H), 1)
    dw_shape = (sm_count, H, N) if per_head else (sm_count, N)
    dw_partial = torch.empty(dw_shape, device=x.device, dtype=torch.float32)

    api.bwd_tuned(
        x,
        entry.weight,
        entry.dout,
        entry.rstd,
        dx,
        dw_partial=dw_partial,
        dresidual_out=entry.dresidual_out,
        dresidual=dresidual,
        sm_count=sm_count,
        per_head=per_head,
        has_dw_partial=True,
        has_db_partial=False,
    )
    dw = dw_partial.sum(dim=0).to(entry.weight.dtype)
    if has_residual and dresidual is None:
        dresidual = dx
    return dx, dw, None, dresidual


def sample_indices(size: int, device: torch.device) -> torch.Tensor:
    return torch.tensor(sorted({0, size // 2, size - 1}), device=device)


def validate_forward(entry, ptx_outputs, quack_outputs, dtype):
    atol = 1e-1 if dtype == torch.bfloat16 else 1e-2 if dtype == torch.float16 else 1e-4
    out_ptx, residual_out_ptx, _ = ptx_outputs
    out_quack, residual_out_quack, _ = quack_outputs
    assert_close_chunked(out_ptx, out_quack, atol=atol, rtol=1e-3)
    rows = sample_indices(entry.x.size(0), entry.x.device)
    x_ref = entry.x[rows].float()
    if entry.residual is not None:
        x_ref = x_ref + entry.residual[rows].float()
    out_ref = x_ref * torch.rsqrt(x_ref.square().mean(dim=-1, keepdim=True) + 1e-6)
    out_ref = (out_ref * entry.weight.float()).to(dtype)
    for out in (out_ptx, out_quack):
        torch.testing.assert_close(out[rows], out_ref, atol=atol, rtol=1e-3)
    if entry.residual is not None:
        residual_ref = x_ref.to(dtype)
        for residual_out in (residual_out_ptx, residual_out_quack):
            torch.testing.assert_close(residual_out[rows], residual_ref, atol=atol, rtol=1e-3)


def validate_backward(entry, ptx_outputs, quack_outputs, dtype, residual):
    dx_atol = 1e-1 if dtype == torch.bfloat16 else 2e-2 if dtype == torch.float16 else 1e-4
    dx_ptx, dw_ptx, _, dres_ptx = ptx_outputs
    dx_quack, dw_quack, _, dres_quack = quack_outputs
    assert_close_chunked(dx_ptx, dx_quack, atol=dx_atol, rtol=1e-3)
    assert_close_chunked(
        dw_ptx, dw_quack, atol=1e-1 if dtype != torch.float32 else 1e-3, rtol=1e-3
    )
    rows = sample_indices(entry.x_bwd.size(0), entry.x_bwd.device)
    cols = sample_indices(entry.x_bwd.size(1), entry.x_bwd.device)
    x_rows = entry.x_bwd[rows].float()
    dout_rows = entry.dout[rows].float()
    rstd_rows = entry.rstd[rows, None]
    x_hat = x_rows * rstd_rows
    wdy = dout_rows * entry.weight.float()
    dx_ref = ((wdy - x_hat * (x_hat * wdy).mean(dim=-1, keepdim=True)) * rstd_rows).to(dtype)
    if residual:
        dx_ref = (dx_ref.float() + entry.dresidual_out[rows].float()).to(dtype)
    dw_ref = (
        entry.dout[:, cols].float()
        * entry.x_bwd[:, cols].float()
        * entry.rstd[:, None]
    ).sum(dim=0)
    for dx in (dx_ptx, dx_quack):
        torch.testing.assert_close(dx[rows], dx_ref, atol=dx_atol, rtol=1e-3)
    for dw in (dw_ptx, dw_quack):
        torch.testing.assert_close(dw[cols].float(), dw_ref, atol=1e-3, rtol=1e-3)
    if residual:
        assert_close_chunked(dres_ptx, dres_quack, atol=dx_atol, rtol=1e-3)
        for dres in (dres_ptx, dres_quack):
            torch.testing.assert_close(dres[rows], dx_ref, atol=dx_atol, rtol=1e-3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--backward", action="store_true")
    parser.add_argument("--M", type=int, default=None)
    parser.add_argument("--N", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--pool-size", type=int, default=4)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--residual", action="store_true")
    parser.add_argument(
        "--quack-path",
        default=os.environ.get("QUACK_PATH"),
        help="Path to a QuACK source checkout exposing RMSNorm autotuned entry points",
    )
    parser.add_argument(
        "--quack-cache-autotuning",
        action="store_true",
        help="Persist QuACK autotune results through QUACK_CACHE_AUTOTUNING=1",
    )
    parser.add_argument(
        "--quack-force-retune",
        action="store_true",
        help="Ignore persisted QuACK autotune results through QUACK_FORCE_CACHE_UPDATE=1",
    )
    args = parser.parse_args()

    if (args.M is None) != (args.N is None):
        parser.error("--M and --N must be provided together")
    if args.pool_size <= 0:
        parser.error("--pool-size must be positive")
    if args.trials <= 0 or args.trials % 2 != 0:
        parser.error("--trials must be a positive even number so timing order is balanced")
    if args.quack_cache_autotuning:
        os.environ["QUACK_CACHE_AUTOTUNING"] = "1"
    if args.quack_force_retune:
        os.environ["QUACK_FORCE_CACHE_UPDATE"] = "1"
    quack_api = load_quack(args.quack_path)
    print(
        f"quack_source={quack_api.source} quack_root={quack_api.root} "
        f"quack_revision={quack_api.revision} quack_mode=autotuned "
        "quack_candidate_failure_guard=1 "
        "quack_smem_lower_bound_prune=1 "
        f"quack_compile_workers={os.environ.get('QUACK_COMPILE_WORKERS', '8')} "
        f"quack_force_retune={int(args.quack_force_retune)}"
    )

    pairs = [(args.M, args.N)] if args.M is not None else MN_PAIRS
    if args.backward and args.dtype == "fp32":
        # Matches quack/benchmarks/benchmark_rmsnorm.py: QuACK rejects fp32
        # backward above 128K because the generated kernel exceeds smem.
        skipped = [(M, N) for M, N in pairs if N > 128 * 1024]
        pairs = [(M, N) for M, N in pairs if N <= 128 * 1024]
        for M, N in skipped:
            print(f"skip bwd dtype=fp32 M={M} N={N}: Quack does not support this case")
    dtype = dtype_from_name(args.dtype)
    torch.manual_seed(0)

    for M, N in pairs:
        pool = make_pool(M, N, dtype, args.backward, args.residual, args.pool_size)
        variant = "residual" if args.residual else "plain"
        if args.backward:
            op = "bwd"
            ptx_fn = lambda e: rmsnorm_cuda.rmsnorm_bwd(
                e.x_bwd,
                e.weight,
                e.dout,
                e.rstd,
                dresidual_out=e.dresidual_out,
                has_residual=args.residual,
            )
            quack_fn = lambda e: quack_bwd_tuned(quack_api, e, args.residual)
            quack_tuner = quack_api.bwd_tuned
            quack_cache_size = len(getattr(quack_tuner, "cache", {}))
            entry = pool.entries[0]
            ptx_outputs = ptx_fn(entry)
            try:
                quack_outputs = quack_fn(entry)
            except Exception as exc:
                _, _, configs_benchmarked, configs_failed, _ = print_quack_tuning(
                    tuner=quack_tuner,
                    cache_size_before=quack_cache_size,
                    force_retune=args.quack_force_retune,
                    op=op,
                    variant=variant,
                    dtype=args.dtype,
                    M=M,
                    N=N,
                )
                all_configs_failed = (
                    configs_benchmarked > 0 and configs_failed == configs_benchmarked
                )
                if not is_expected_quack_unsupported(exc) and not all_configs_failed:
                    raise
                print(
                    f"skip bwd variant={variant} dtype={args.dtype} M={M} N={N}: "
                    f"Quack validation launch failed: {first_error_line(exc)}"
                )
                del pool
                torch.cuda.empty_cache()
                continue
            validate_backward(entry, ptx_outputs, quack_outputs, dtype, args.residual)
            moved = 3 * entry.x.numel() * entry.x.element_size() + entry.weight.numel() * 4
            if args.residual:
                moved += entry.dresidual_out.numel() * entry.dresidual_out.element_size()
        else:
            op = "fwd"
            ptx_fn = lambda e: rmsnorm_cuda.rmsnorm_fwd(
                e.x, e.weight, residual=e.residual, eps=1e-6
            )
            quack_fn = lambda e: quack_fwd_tuned(quack_api, e)
            quack_tuner = quack_api.fwd_tuned
            quack_cache_size = len(getattr(quack_tuner, "cache", {}))
            entry = pool.entries[0]
            ptx_outputs = ptx_fn(entry)
            try:
                quack_outputs = quack_fn(entry)
            except Exception as exc:
                _, _, configs_benchmarked, configs_failed, _ = print_quack_tuning(
                    tuner=quack_tuner,
                    cache_size_before=quack_cache_size,
                    force_retune=args.quack_force_retune,
                    op=op,
                    variant=variant,
                    dtype=args.dtype,
                    M=M,
                    N=N,
                )
                all_configs_failed = (
                    configs_benchmarked > 0 and configs_failed == configs_benchmarked
                )
                if not is_expected_quack_unsupported(exc) and not all_configs_failed:
                    raise
                print(
                    f"skip fwd variant={variant} dtype={args.dtype} M={M} N={N}: "
                    f"Quack validation launch failed: {first_error_line(exc)}"
                )
                del pool
                torch.cuda.empty_cache()
                continue
            validate_forward(entry, ptx_outputs, quack_outputs, dtype)
            moved = 2 * entry.x.numel() * entry.x.element_size() + entry.weight.numel() * 4
            if args.residual:
                moved += 2 * entry.residual.numel() * entry.residual.element_size()

        print_quack_tuning(
            tuner=quack_tuner,
            cache_size_before=quack_cache_size,
            force_retune=args.quack_force_retune,
            op=op,
            variant=variant,
            dtype=args.dtype,
            M=M,
            N=N,
        )
        del ptx_outputs, quack_outputs
        torch.cuda.empty_cache()

        try:
            ptx_ms, quack_ms = time_providers(
                ptx_fn, quack_fn, pool, args.warmup, args.iterations, args.trials
            )
        except ProviderTimingError as exc:
            if exc.provider != "quack" or not is_expected_quack_unsupported(exc.__cause__):
                raise
            print(
                f"skip {op} variant={variant} dtype={args.dtype} M={M} N={N}: "
                f"Quack timing failed: {first_error_line(exc.__cause__)}"
            )
            del pool
            torch.cuda.empty_cache()
            continue
        ptx_gbs = moved / (ptx_ms * 1e-3) / 1e9
        quack_gbs = moved / (quack_ms * 1e-3) / 1e9
        print(
            f"{op} variant={variant} dtype={args.dtype} M={M} N={N} pool={len(pool)} trials={args.trials} "
            f"ptx_ms={ptx_ms:.6f} quack_ms={quack_ms:.6f} ratio={ptx_ms / quack_ms:.6f} "
            f"ptx_GBps={ptx_gbs:.1f} quack_GBps={quack_gbs:.1f}"
        )
        del pool
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
