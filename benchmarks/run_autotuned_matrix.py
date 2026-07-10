#!/usr/bin/env python3
# Copyright 2026 INT21 AI
# SPDX-License-Identifier: MIT

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
BENCHMARK = HERE / "benchmark_rmsnorm.py"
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

HEADER_RE = re.compile(
    r"^quack_source=.* quack_force_retune=([01])$", re.MULTILINE
)
TUNE_RE = re.compile(
    r"^quack_autotune .* tune_s=([0-9.]+) configs_benchmarked=([0-9]+) "
    r"configs_failed=([0-9]+) ",
    re.MULTILINE,
)
RESULT_RE = re.compile(
    r"^(?:fwd|bwd) .* ptx_ms=([0-9.]+) quack_ms=([0-9.]+) ratio=([0-9.]+) ",
    re.MULTILINE,
)
SKIP_RE = re.compile(r"^skip (?:fwd|bwd) ", re.MULTILINE)
KNOWN_SKIP_RE = re.compile(r"^skip bwd dtype=fp32 .*Quack does not support", re.MULTILINE)
COMPILE_WORKERS_RE = re.compile(r"quack_compile_workers=([0-9]+)")
SMEM_PRUNED_RE = re.compile(r"configs_pruned_smem=([0-9]+)")


def command_output(command, *, cwd=None):
    try:
        return subprocess.check_output(
            command, cwd=cwd, text=True, stderr=subprocess.STDOUT
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def git_metadata(path: Path):
    return {
        "revision": command_output(["git", "rev-parse", "HEAD"], cwd=path),
        "status": command_output(["git", "status", "--short"], cwd=path),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes():
    paths = [
        BENCHMARK,
        HERE / "run_autotuned_matrix.py",
        PROJECT / "rmsnorm" / "rmsnorm.py",
        PROJECT / "rmsnorm" / "rmsnorm_cuda.cu",
    ]
    return {str(path.relative_to(PROJECT)): sha256(path) for path in paths}


def classify_log(path: Path, returncode: int, force_retune: bool):
    text = path.read_text(errors="replace") if path.exists() else ""
    header = HEADER_RE.search(text)
    header_ok = (
        header is not None
        and bool(int(header.group(1))) == force_retune
    )
    tune = TUNE_RE.search(text)
    result = RESULT_RE.search(text)
    skipped = SKIP_RE.search(text) is not None
    known_skip = KNOWN_SKIP_RE.search(text) is not None
    compile_workers_match = COMPILE_WORKERS_RE.search(text)
    smem_pruned_match = SMEM_PRUNED_RE.search(text)

    tune_s = float(tune.group(1)) if tune else None
    configs = int(tune.group(2)) if tune else None
    failed_configs = int(tune.group(3)) if tune else None
    compile_workers = int(compile_workers_match.group(1)) if compile_workers_match else None
    smem_pruned = int(smem_pruned_match.group(1)) if smem_pruned_match else None
    fresh_tune = tune_s is not None and tune_s > 0.0 and configs is not None and configs > 1

    tune_ok = fresh_tune if force_retune else tune is not None
    if returncode == 0 and result and header_ok and tune_ok:
        return {
            "status": "passed",
            "tune_s": tune_s,
            "configs": configs,
            "failed_configs": failed_configs,
            "compile_workers": compile_workers,
            "smem_pruned": smem_pruned,
            "ptx_ms": float(result.group(1)),
            "quack_ms": float(result.group(2)),
            "ratio": float(result.group(3)),
        }
    skip_tune_ok = fresh_tune or known_skip if force_retune else True
    if returncode == 0 and skipped and header_ok and skip_tune_ok:
        return {
            "status": "skipped",
            "tune_s": tune_s,
            "configs": configs,
            "failed_configs": failed_configs,
            "compile_workers": compile_workers,
            "smem_pruned": smem_pruned,
            "ptx_ms": None,
            "quack_ms": None,
            "ratio": None,
        }
    return {
        "status": "failed",
        "tune_s": tune_s,
        "configs": configs,
        "failed_configs": failed_configs,
        "compile_workers": compile_workers,
        "smem_pruned": smem_pruned,
        "ptx_ms": None,
        "quack_ms": None,
        "ratio": None,
    }


def write_status(path: Path, records):
    columns = [
        "case",
        "status",
        "returncode",
        "tune_s",
        "configs",
        "failed_configs",
        "compile_workers",
        "smem_pruned",
        "ptx_ms",
        "quack_ms",
        "ratio",
    ]
    temp = path.with_suffix(".tmp")
    with temp.open("w") as handle:
        handle.write("\t".join(columns) + "\n")
        for case in sorted(records):
            record = records[case]
            handle.write(
                "\t".join("" if record.get(column) is None else str(record.get(column, ""))
                          for column in columns)
                + "\n"
            )
    temp.replace(path)


def case_name(variant: str, op: str, dtype: str, M: int, N: int) -> str:
    return f"{variant}_{op}_{dtype}_M{M}_N{N}"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Collect a resumable RMSNorm matrix against autotuned QuACK"
    )
    parser.add_argument("--quack-path", type=Path, default=Path("/home/ubuntu/quack"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dtype", action="append", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--operation", action="append", choices=["fwd", "bwd"])
    parser.add_argument("--variant", action="append", choices=["plain", "residual"])
    parser.add_argument("--M", type=int)
    parser.add_argument("--N", type=int)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--pool-size", type=int, default=4)
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--case-timeout", type=int, default=7200)
    parser.add_argument(
        "--quack-compile-workers",
        type=int,
        default=8,
        help="QuACK CPU compile workers for normal cases",
    )
    parser.add_argument(
        "--quack-wide-fwd-compile-workers",
        type=int,
        default=2,
        help="QuACK CPU compile workers for forward N >= 262144",
    )
    parser.add_argument(
        "--quack-wide-bwd-compile-workers",
        type=int,
        default=4,
        help="QuACK CPU compile workers for backward N >= 262144",
    )
    parser.add_argument(
        "--quack-force-retune",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Freshly retune every QuACK case (default); disable to reuse cached winners",
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if (args.M is None) != (args.N is None):
        parser.error("--M and --N must be provided together")
    if not args.quack_path.is_dir():
        parser.error(f"--quack-path is not a directory: {args.quack_path}")
    if min(
        args.quack_compile_workers,
        args.quack_wide_fwd_compile_workers,
        args.quack_wide_bwd_compile_workers,
    ) <= 0:
        parser.error("all QuACK compile-worker counts must be positive")
    return args


def compile_workers_for_case(args, op: str, N: int) -> int:
    if N < 262144:
        return args.quack_compile_workers
    if op == "fwd":
        return args.quack_wide_fwd_compile_workers
    return args.quack_wide_bwd_compile_workers


def main():
    args = parse_args()
    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    quack_revision = command_output(["git", "rev-parse", "HEAD"], cwd=args.quack_path)
    if args.output_dir is None:
        result_kind = "autotuned_baseline" if args.quack_force_retune else "autotuned_cached_audit"
        args.output_dir = (
            PROJECT
            / "benchmark_results"
            / f"{result_kind}_{quack_revision[:7]}_{timestamp}"
        )
    output_dir = args.output_dir.resolve()
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    hashes_at_start = source_hashes()
    metadata = {
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "command": sys.argv,
        "python": sys.version,
        "project": git_metadata(PROJECT),
        "quack": git_metadata(args.quack_path),
        "source_sha256": hashes_at_start,
        "gpu": command_output(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,driver_version,memory.total,compute_cap,power.limit",
                "--format=csv,noheader",
            ]
        ),
        "settings": {
            "iterations": args.iterations,
            "warmup": args.warmup,
            "pool_size": args.pool_size,
            "trials": args.trials,
            "quack_force_retune": args.quack_force_retune,
            "quack_cache_autotuning": True,
            "quack_compile_workers": {
                "default": args.quack_compile_workers,
                "forward_n_ge_262144": args.quack_wide_fwd_compile_workers,
                "backward_n_ge_262144": args.quack_wide_bwd_compile_workers,
            },
            "quack_candidate_failure_guard": True,
            "quack_smem_lower_bound_prune": True,
        },
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    dtypes = args.dtype or ["bf16", "fp16", "fp32"]
    operations = args.operation or ["fwd", "bwd"]
    variants = args.variant or ["plain", "residual"]
    pairs = [(args.M, args.N)] if args.M is not None else MN_PAIRS

    records = {}
    failures = 0
    total = len(dtypes) * len(operations) * len(variants) * len(pairs)
    completed = 0
    for variant in variants:
        for op in operations:
            for dtype in dtypes:
                for M, N in pairs:
                    completed += 1
                    name = case_name(variant, op, dtype, M, N)
                    log_path = logs_dir / f"{name}.log"
                    if args.resume and log_path.exists():
                        prior = classify_log(
                            log_path, 0, force_retune=args.quack_force_retune
                        )
                        if prior["status"] in {"passed", "skipped"}:
                            prior.update(case=name, returncode=0)
                            records[name] = prior
                            write_status(output_dir / "status.tsv", records)
                            print(f"[{completed}/{total}] resume {name}: {prior['status']}", flush=True)
                            continue

                    command = [
                        sys.executable,
                        "-u",
                        str(BENCHMARK),
                        "--dtype",
                        dtype,
                        "--M",
                        str(M),
                        "--N",
                        str(N),
                        "--iterations",
                        str(args.iterations),
                        "--warmup",
                        str(args.warmup),
                        "--pool-size",
                        str(args.pool_size),
                        "--trials",
                        str(args.trials),
                        "--quack-path",
                        str(args.quack_path),
                        "--quack-cache-autotuning",
                    ]
                    if args.quack_force_retune:
                        command.append("--quack-force-retune")
                    if op == "bwd":
                        command.append("--backward")
                    if variant == "residual":
                        command.append("--residual")

                    compile_workers = compile_workers_for_case(args, op, N)
                    env = os.environ.copy()
                    env["PYTHONUNBUFFERED"] = "1"
                    env["QUACK_CACHE_AUTOTUNING"] = "1"
                    if args.quack_force_retune:
                        env["QUACK_FORCE_CACHE_UPDATE"] = "1"
                    else:
                        env.pop("QUACK_FORCE_CACHE_UPDATE", None)
                    env["QUACK_COMPILE_WORKERS"] = str(compile_workers)
                    print(
                        f"[{completed}/{total}] run {name} compile_workers={compile_workers}",
                        flush=True,
                    )
                    returncode = 124
                    with log_path.open("w") as log:
                        try:
                            completed_process = subprocess.run(
                                command,
                                cwd=PROJECT,
                                env=env,
                                stdout=log,
                                stderr=subprocess.STDOUT,
                                timeout=args.case_timeout,
                                check=False,
                            )
                            returncode = completed_process.returncode
                        except subprocess.TimeoutExpired:
                            log.write(f"\nrunner_timeout seconds={args.case_timeout}\n")

                    record = classify_log(
                        log_path,
                        returncode,
                        force_retune=args.quack_force_retune,
                    )
                    record.update(case=name, returncode=returncode)
                    records[name] = record
                    write_status(output_dir / "status.tsv", records)
                    print(
                        f"[{completed}/{total}] done {name}: {record['status']}"
                        + (f" ratio={record['ratio']:.6f}" if record["ratio"] is not None else ""),
                        flush=True,
                    )
                    failures += record["status"] == "failed"

    hashes_at_end = source_hashes()
    metadata["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    metadata["source_unchanged"] = hashes_at_end == hashes_at_start
    metadata["summary"] = {
        "passed": sum(record["status"] == "passed" for record in records.values()),
        "skipped": sum(record["status"] == "skipped" for record in records.values()),
        "failed": sum(record["status"] == "failed" for record in records.values()),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if hashes_at_end != hashes_at_start:
        print("error: benchmark or RMSNorm sources changed during collection", file=sys.stderr)
        return 2
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
