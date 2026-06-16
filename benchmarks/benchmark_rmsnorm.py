# Copyright 2026 INT21 AI
# SPDX-License-Identifier: MIT

import argparse
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PROJECT = HERE.parents[0]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(REPO / "quack"))

import rmsnorm as rmsnorm_cuda
from quack.rmsnorm import rmsnorm_bwd as quack_bwd
from quack.rmsnorm import rmsnorm_fwd as quack_fwd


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
    return str(exc).splitlines()[0] if str(exc) else type(exc).__name__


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


def sample_indices(size: int, device: torch.device) -> torch.Tensor:
    return torch.tensor(sorted({0, size // 2, size - 1}), device=device)


def validate_forward(entry, ptx_outputs, quack_outputs, dtype):
    atol = 1e-1 if dtype == torch.bfloat16 else 1e-2 if dtype == torch.float16 else 1e-4
    out_ptx, residual_out_ptx, _ = ptx_outputs
    out_quack, residual_out_quack, _ = quack_outputs
    torch.testing.assert_close(out_ptx, out_quack, atol=atol, rtol=1e-3)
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
    torch.testing.assert_close(dx_ptx, dx_quack, atol=dx_atol, rtol=1e-3)
    torch.testing.assert_close(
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
        torch.testing.assert_close(dres_ptx, dres_quack, atol=dx_atol, rtol=1e-3)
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
    args = parser.parse_args()

    if (args.M is None) != (args.N is None):
        parser.error("--M and --N must be provided together")
    if args.pool_size <= 0:
        parser.error("--pool-size must be positive")
    if args.trials <= 0 or args.trials % 2 != 0:
        parser.error("--trials must be a positive even number so timing order is balanced")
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
            ptx_fn = lambda e: rmsnorm_cuda.rmsnorm_bwd(
                e.x_bwd,
                e.weight,
                e.dout,
                e.rstd,
                dresidual_out=e.dresidual_out,
                has_residual=args.residual,
            )
            quack_fn = lambda e: quack_bwd(
                e.x_bwd,
                e.weight,
                e.dout,
                e.rstd,
                dresidual_out=e.dresidual_out,
                has_residual=args.residual,
            )
            entry = pool.entries[0]
            ptx_outputs = ptx_fn(entry)
            try:
                quack_outputs = quack_fn(entry)
            except Exception as exc:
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
            op = "bwd"
        else:
            ptx_fn = lambda e: rmsnorm_cuda.rmsnorm_fwd(
                e.x, e.weight, residual=e.residual, eps=1e-6
            )
            quack_fn = lambda e: quack_fwd(e.x, e.weight, residual=e.residual, eps=1e-6)
            entry = pool.entries[0]
            ptx_outputs = ptx_fn(entry)
            try:
                quack_outputs = quack_fn(entry)
            except Exception as exc:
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
            op = "fwd"

        try:
            ptx_ms, quack_ms = time_providers(
                ptx_fn, quack_fn, pool, args.warmup, args.iterations, args.trials
            )
        except ProviderTimingError as exc:
            if exc.provider != "quack":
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
