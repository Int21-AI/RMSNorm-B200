# Copyright 2026 INT21 AI
# SPDX-License-Identifier: MIT

from pathlib import Path
import re

import pytest
import torch

from rmsnorm import rmsnorm, rmsnorm_bwd, rmsnorm_fwd, rmsnorm_ref


TOLERANCES = {
    torch.float16: 1e-2,
    torch.bfloat16: 1e-1,
    torch.float32: 1e-4,
}


def assert_weight_grad_close(actual, expected, dtype, rows):
    if dtype == torch.float32:
        atol = 5e-6 * rows**0.5
    else:
        atol = 2 * torch.finfo(dtype).eps * expected.abs().max()
    torch.testing.assert_close(actual, expected, atol=atol, rtol=1e-3)


@pytest.mark.parametrize("input_dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("weight_dtype", [None, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "shape", [(1, 192), (199, 760), (17, 4096), (17, 8192), (3, 16384), (3, 32768)]
)
def test_forward_backward_matches_reference(input_dtype, weight_dtype, shape):
    torch.manual_seed(0)
    x = torch.randn(*shape, device="cuda", dtype=input_dtype, requires_grad=True)
    weight = (
        torch.randn(shape[-1], device="cuda", dtype=weight_dtype, requires_grad=True)
        if weight_dtype is not None
        else None
    )
    x_ref = x.detach().clone().requires_grad_()
    weight_ref = weight.detach().clone().requires_grad_() if weight is not None else None

    out = rmsnorm(x, weight)
    out_ref = rmsnorm_ref(x_ref, weight_ref)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    out_ref.backward(grad_out)

    atol = TOLERANCES[input_dtype]
    torch.testing.assert_close(out, out_ref, atol=atol, rtol=1e-3)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=atol, rtol=1e-3)
    if weight is not None:
        assert_weight_grad_close(weight.grad, weight_ref.grad, weight_dtype, shape[0])


@pytest.mark.parametrize("input_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_per_head_bias_residual_and_prenorm(input_dtype):
    torch.manual_seed(1)
    shape = (2, 3, 760)
    x = torch.randn(shape, device="cuda", dtype=input_dtype, requires_grad=True)
    residual = torch.randn_like(x, requires_grad=True)
    weight = torch.randn(shape[-2:], device="cuda", dtype=torch.float32, requires_grad=True)
    bias = torch.randn(shape[-2:], device="cuda", dtype=torch.float32, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    residual_ref = residual.detach().clone().requires_grad_()
    weight_ref = weight.detach().clone().requires_grad_()
    bias_ref = bias.detach().clone().requires_grad_()

    out, residual_out = rmsnorm(x, weight, bias=bias, residual=residual, prenorm=True)
    out_ref, residual_out_ref = rmsnorm_ref(
        x_ref, weight_ref, bias=bias_ref, residual=residual_ref
    )
    grad_out = torch.randn_like(out)
    grad_residual = torch.randn_like(residual_out)
    torch.autograd.backward((out, residual_out), (grad_out, grad_residual))
    torch.autograd.backward((out_ref, residual_out_ref), (grad_out, grad_residual))

    atol = TOLERANCES[input_dtype]
    for actual, expected in (
        (out, out_ref),
        (residual_out, residual_out_ref),
        (x.grad, x_ref.grad),
        (residual.grad, residual_ref.grad),
    ):
        torch.testing.assert_close(actual, expected, atol=atol, rtol=1e-3)
    torch.testing.assert_close(weight.grad, weight_ref.grad, atol=atol, rtol=1e-3)
    torch.testing.assert_close(bias.grad, bias_ref.grad, atol=atol, rtol=1e-3)


def test_residual_dtype_override_is_exact():
    torch.manual_seed(2)
    x = torch.randn(32, 1024, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    weight = torch.randn(1024, device="cuda", dtype=torch.float32)
    _, residual_out, _ = rmsnorm_fwd(
        x, weight, residual=residual, residual_dtype=torch.float32
    )
    torch.testing.assert_close(residual_out, x.float() + residual.float(), atol=0, rtol=0)


def test_noncontiguous_input_and_gradient():
    torch.manual_seed(4)
    x_base = torch.randn(32, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_ref_base = x_base.detach().clone().requires_grad_()
    x = x_base[:, ::2]
    x_ref = x_ref_base[:, ::2]
    weight = torch.randn(1024, device="cuda", dtype=torch.float32, requires_grad=True)
    weight_ref = weight.detach().clone().requires_grad_()
    out = rmsnorm(x, weight)
    out_ref = rmsnorm_ref(x_ref, weight_ref)
    out.sum().backward()
    out_ref.sum().backward()
    torch.testing.assert_close(out, out_ref, atol=1e-1, rtol=1e-3)
    torch.testing.assert_close(x_base.grad, x_ref_base.grad, atol=1e-1, rtol=1e-3)


@pytest.mark.parametrize("weight_dtype", [None, torch.bfloat16])
def test_very_wide_generic_path(weight_dtype):
    torch.manual_seed(5)
    shape = (3, 262144)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = (
        torch.randn(shape[-1], device="cuda", dtype=weight_dtype, requires_grad=True)
        if weight_dtype is not None
        else None
    )
    x_ref = x.detach().clone().requires_grad_()
    weight_ref = weight.detach().clone().requires_grad_() if weight is not None else None
    out = rmsnorm(x, weight)
    out_ref = rmsnorm_ref(x_ref, weight_ref)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    out_ref.backward(grad_out)
    torch.testing.assert_close(out, out_ref, atol=1e-1, rtol=1e-3)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-1, rtol=1e-3)
    if weight is not None:
        assert_weight_grad_close(weight.grad, weight_ref.grad, weight_dtype, shape[0])


def test_mixed_dtype_backward():
    torch.manual_seed(6)
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.float32)
    weight = torch.randn(1024, device="cuda", dtype=torch.float32)
    dout = torch.randn_like(x, dtype=torch.bfloat16)
    _, _, rstd = rmsnorm_fwd(x, weight, store_rstd=True)
    dx, dw, _, _ = rmsnorm_bwd(x, weight, dout, rstd)
    x_hat = x * rstd[:, None]
    wdy = dout.float() * weight
    dx_ref = (wdy - x_hat * (x_hat * wdy).mean(dim=-1, keepdim=True)) * rstd[:, None]
    dw_ref = (dout.float() * x_hat).sum(dim=0)
    torch.testing.assert_close(dx, dx_ref, atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(dw, dw_ref, atol=2e-4, rtol=1e-3)


def test_fp32_residual_backward_16384():
    torch.manual_seed(7)
    shape = (65, 16384)
    x = torch.randn(shape, device="cuda", dtype=torch.float32)
    weight = torch.randn(shape[-1], device="cuda", dtype=torch.float32)
    dout = torch.randn_like(x)
    rstd = torch.rand(shape[0], device="cuda", dtype=torch.float32)
    dresidual_out = torch.randn_like(x)

    dx, dw, _, dresidual = rmsnorm_bwd(
        x,
        weight,
        dout,
        rstd,
        dresidual_out=dresidual_out,
        has_residual=True,
    )

    x_hat = x * rstd[:, None]
    wdy = dout * weight
    dx_ref = (
        wdy - x_hat * (x_hat * wdy).mean(dim=-1, keepdim=True)
    ) * rstd[:, None] + dresidual_out
    dw_ref = (dout * x_hat).sum(dim=0)
    torch.testing.assert_close(dx, dx_ref, atol=1e-4, rtol=1e-3)
    assert_weight_grad_close(dw, dw_ref, torch.float32, shape[0])
    assert dresidual.data_ptr() == dx.data_ptr()


def test_empty_forward_backward():
    x = torch.empty(0, 4096, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(4096, device="cuda", dtype=torch.bfloat16)
    out, residual_out, rstd = rmsnorm_fwd(x, weight, store_rstd=True)
    assert out.shape == x.shape and residual_out.data_ptr() == x.data_ptr()
    assert rstd.shape == (0,)

    dx, dw, db, dresidual = rmsnorm_bwd(
        x, weight, torch.empty_like(x), rstd, has_bias=True
    )
    assert dx.shape == x.shape and torch.count_nonzero(dw) == 0 and torch.count_nonzero(db) == 0
    assert dresidual is None


def test_input_validation_rejects_unsafe_tensors():
    x = torch.randn(8, 256, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(256, device="cuda", dtype=torch.float32)
    with pytest.raises(AssertionError, match="CUDA"):
        rmsnorm(x.cpu(), weight.cpu())
    with pytest.raises(AssertionError, match="weight shape"):
        rmsnorm(x, weight[:-1])
    with pytest.raises(AssertionError, match="residual shape"):
        rmsnorm(x, weight, residual=x[:4])
    with pytest.raises(AssertionError, match="rstd shape"):
        rmsnorm_bwd(x, weight, x, torch.empty(7, device="cuda"))


def test_dynamo_fullgraph_capture():
    torch.manual_seed(3)
    compiled = torch.compile(rmsnorm, backend="eager", fullgraph=True)
    x = torch.randn(8, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(1024, device="cuda", dtype=torch.float32, requires_grad=True)
    compiled(x, weight).sum().backward()
    assert x.grad is not None and weight.grad is not None


def test_kernel_sources_are_cuda_ptx_only():
    root = Path(__file__).parents[1]
    cuda_source = (root / "rmsnorm" / "rmsnorm_cuda.cu").read_text().lower()
    python_source = (root / "rmsnorm" / "rmsnorm.py").read_text().lower()
    pyproject = (root / "pyproject.toml").read_text().lower()
    for forbidden in ("cutlass", "cute", "triton"):
        pattern = rf"\b{re.escape(forbidden)}\b"
        assert re.search(pattern, cuda_source) is None
        assert re.search(pattern, python_source) is None
        assert re.search(pattern, pyproject) is None
    assert "asm volatile" in cuda_source
    assert "rmsnorm_ref(" not in python_source.split("def rmsnorm_fwd(", 1)[1].split(
        "def rmsnorm_ref(", 1
    )[0]
