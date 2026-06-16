# RMSNorm for Blackwell

> One of the first four open-source GPU implementations produced by
> [INT21's PTX Kernel Factory](https://int21.ai).

The `rmsnorm` package provides production-oriented RMSNorm kernels for NVIDIA
Blackwell (`sm_100a`), validated on an NVIDIA B200 on June 9, 2026. It supports
forward and backward execution and is implemented directly in CUDA C++ and
inline PTX.

## Highlights

- Faster than QuACK in **all 126 comparable cases** across the default plain
  and fused-residual forward/backward benchmark matrix.
- Passed the complete validated package suite: **66 tests**.
- Supports FP16, BF16, and FP32; residual fusion; autograd; affine weight and
  bias; per-head parameters; and `torch.compile` full-graph capture.
- Uses no CUTLASS, CuTe, or Triton implementation dependency.
- Includes independent PyTorch reference checks and reproducible same-host
  benchmark tooling.

These are operator-level measurements, not claims about full-model speedups.
Application-level gains depend on the model, workload, shapes, and surrounding
software stack. See [B200 Results](#b200-results) for the measured summary and
representative cases.

## About PTX Kernel Factory

[PTX Kernel Factory](https://int21.ai) is INT21's system for generating and
improving low-level NVIDIA GPU software. Human engineers define the operation,
correctness requirements, target hardware, and success metric. The factory
coordinates multiple AI agents to generate candidates, compile them, reject
incorrect results, benchmark valid implementations, and carry useful evidence
into the next round.

This repository is part of the first public release:

| Workload | NVIDIA Hopper | NVIDIA Blackwell |
| --- | --- | --- |
| RMSNorm | [RMSNorm-H100](https://github.com/Int21-AI/RMSNorm-H100) | **This repository** |
| Kimi Delta Attention | [KDA-H100](https://github.com/Int21-AI/KDA-H100) | [KDA-B200](https://github.com/Int21-AI/KDA-B200) |

PTX Kernel Factory is in beta. Learn more and request early access at
[int21.ai](https://int21.ai).

## API Compatibility

PyTorch is used for tensor bindings, autograd integration, and `torch.compile`
custom-op registration. The Python API is compatible with the public RMSNorm
surface in QuACK:

- `rmsnorm`
- `rmsnorm_fwd`
- `rmsnorm_bwd`
- `rmsnorm_ref` and `rmsnorm_bwd_ref` for explicit correctness checks
- `RMSNormPtxFunction`, `RMSNormFunction`, and `QuackRMSNorm`

## Supported Features

- Forward and backward RMSNorm
- `float16`, `bfloat16`, and `float32` inputs
- Optional 1D or per-head 2D weight and bias
- Optional fused residual input and prenorm residual output
- Independent output and residual-output dtypes
- Contiguous and last-dimension-contiguous strided tensors
- Empty batches
- Dynamo full-graph capture through registered custom ops
- Specialized B200 fast paths plus a general CUDA fallback kernel

## Requirements

- NVIDIA B200 / SM100a
- A CUDA toolkit with `nvcc` support for `sm_100a`
- A CUDA-enabled PyTorch installation
- Python 3.10 or newer

Install PyTorch separately with the CUDA build appropriate for the system, then install this
package:

```bash
python -m pip install -e '.[test]'
```

The extension JIT-builds on first use. By default, build artifacts are stored below
`~/.cache/rmsnorm`. Each source checkout gets an isolated cache directory and extension name, so
an older editable install cannot silently supply a stale kernel. Set `RMSNORM_BUILD_DIR` to change
the cache root and `RMSNORM_VERBOSE_BUILD=1` to show build output.

The loader defaults `TORCH_CUDA_ARCH_LIST` to `10.0a` when the variable is not already set.

## Usage

```python
import torch
from rmsnorm import rmsnorm

x = torch.randn(32768, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
weight = torch.ones(4096, device="cuda", dtype=torch.float32, requires_grad=True)

y = rmsnorm(x, weight, eps=1e-6)
y.square().mean().backward()
```

Fused residual/prenorm usage:

```python
y, residual_out = rmsnorm(x, weight, residual=residual, prenorm=True)
```

## Correctness Tests

Run the package-owned suite from this directory:

```bash
MAX_JOBS=8 python -m pytest -q
```

Verified on June 9, 2026:

```text
66 passed in 188.94s
```

This final-source run included rebuilding the changed CUDA extension.

The suite checks forward/backward numerics against an independent PyTorch reference across all
supported dtypes, non-power-of-two and wide rows, per-head affine parameters, fused residual and
bias, prenorm, residual dtype override, empty batches, unsafe-input rejection, Dynamo full-graph
capture, and the CUDA/PTX-only source invariant.

## Fair QuACK Benchmark

`benchmarks/benchmark_rmsnorm.py` resolves the sibling `../quack` checkout directly and compares
the same operation, shapes, dtypes, inputs, tensor pool, allocation behavior, warmup count, and
iteration count for both providers.

The benchmark intentionally adds safeguards against misleading results:

- Every full output is compared between this package and QuACK before timing.
- Sampled rows and affine-gradient columns from **both** providers are independently checked
  against float32 PyTorch formulas, so agreement between two wrong kernels is not accepted.
- Both providers cycle through the same independent random tensor pool.
- Provider timing order alternates by trial, and the reported time is the median across trials.
- The pool index resets before each provider timing.
- Unsupported QuACK cases are reported as skips instead of being silently counted.

Run the complete plain-path matrix:

```bash
for dtype in bf16 fp16 fp32; do
  python benchmarks/benchmark_rmsnorm.py --dtype "$dtype" \
    --iterations 100 --warmup 20 --pool-size 4 --trials 4
  python benchmarks/benchmark_rmsnorm.py --dtype "$dtype" --backward \
    --iterations 100 --warmup 20 --pool-size 4 --trials 4
done
```

Add `--residual` to compare fused residual paths, or pass `--M` and `--N` for one shape.

### B200 Results

Verified June 9, 2026 on an NVIDIA B200 with CUDA 13.2 and PyTorch 2.12.0+cu132. Ratios below
`1.0` mean this package is faster. All measured cases passed the benchmark's full cross-provider
comparison and independent sampled-reference checks.

Summary over every QuACK-supported case in the default shape matrix:

| Variant | Operation | Supported cases | Faster than QuACK |
|---|---|---:|---:|
| Plain | Forward | 33 / 33 | 33 / 33 |
| Plain | Backward | 32 / 32 | 32 / 32 |
| Fused residual | Forward | 29 / 29 | 29 / 29 |
| Fused residual | Backward | 32 / 32 | 32 / 32 |

Representative final-source results:

| Variant | Operation | dtype | M | N | CUDA/PTX ms | QuACK ms | Ratio |
|---|---|---|---:|---:|---:|---:|---:|
| Plain | Forward | fp16 | 32768 | 32768 | 0.729119 | 0.744974 | 0.979 |
| Plain | Forward | fp32 | 32768 | 8192 | 0.309005 | 0.309185 | 0.999 |
| Plain | Backward | fp32 | 32768 | 8192 | 0.472753 | 0.477709 | 0.990 |
| Plain | Backward | fp32 | 16384 | 131072 | 6.523702 | 6.593137 | 0.989 |
| Fused residual | Forward | bf16 | 32768 | 4096 | 0.156862 | 0.157405 | 0.997 |
| Fused residual | Forward | fp16 | 32768 | 65536 | 3.912480 | 3.917041 | 0.999 |
| Fused residual | Backward | fp32 | 32768 | 512 | 0.053357 | 0.061144 | 0.873 |
| Fused residual | Backward | fp32 | 32768 | 16384 | 1.264490 | 1.361375 | 0.929 |
| Fused residual | Backward | fp32 | 32768 | 32768 | 2.634273 | 2.651237 | 0.994 |

The closest plain cases were repeated with 150 iterations, 30 warmups, a four-entry tensor pool,
and eight balanced trials. Four repeated fp16 forward 32K ratios ranged from `0.979` to `0.982`;
four repeated fp32 backward 8K ratios ranged from `0.989` to `0.991`.

Key B200-specific optimizations include warp-shared PTX L2 cache policies, safe peer-broadcast DSM
reductions, asynchronous mbarrier cluster reductions, cp.async residual-backward specializations,
and wide-row register/shared-memory staging. The implementation remains direct CUDA C++ plus
inline PTX and does not depend on CUTLASS, CuTe, or Triton.

QuACK does not support fused fp32 residual forward at `N >= 32768` because its generated kernel
exceeds the B200 shared-memory limit. QuACK also does not support the default plain fp32 backward
case `M=8192, N=262144`. The benchmark reports unsupported cases as skips and excludes them from
supported-case totals.

## License

MIT. See [`LICENSE`](LICENSE).
