"""autograd.Functions for the fused CUDA kernels in csrc/.

fused_residual_ln(x, h, weight, bias=None, eps=1e-5, y_dtype=None, impl="auto") -> (x_out, y)
    x_out = x + h;  y = layer_norm(x_out) * weight + bias
    x_out has dtype promote(x, h) (as eager `x + h`); y has `y_dtype`, which defaults to the autocast
    dtype when CUDA autocast is on (the LN output is cast to it by the next matmul anyway) and to
    x_out's dtype otherwise. mean/rstd are saved for backward, together with x_out (an output, so no
    extra memory). Backward returns grad_x = grad_h = grad_x_out + LN_backward(grad_y) in one pass.

fused_bias_gelu(h, bias, impl="auto") -> gelu(h + bias), exact erf GELU.
    Saves h and bias; backward recomputes h + bias and fuses the bias-gradient row reduction.

impl: "auto" (optimized, vectorized when shape/alignment allow), "generic" (optimized structure,
scalar loads), "naive" (deliberately naive baseline kernels, for before/after comparisons).
"""
import torch
from torch.autograd.function import once_differentiable

from . import _C

_IMPL = {"auto": 0, "generic": 1, "naive": 2}


def _impl(impl):
    try:
        return _IMPL[impl]
    except KeyError:
        raise ValueError(f"impl must be one of {list(_IMPL)}, got {impl!r}") from None


def _default_y_dtype(x_dtype):
    if torch.is_autocast_enabled("cuda") and x_dtype != torch.float64:
        return torch.get_autocast_dtype("cuda")
    return x_dtype


class _ResidualLayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, h, weight, bias, eps, y_dtype, impl):
        x_out, y, mean, rstd = _C.residual_ln_fwd(x, h, weight, bias, eps, y_dtype, impl)
        ctx.save_for_backward(x_out, mean, rstd, weight)
        ctx.has_bias = bias is not None
        ctx.h_dtype = h.dtype
        ctx.impl = impl
        return x_out, y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_x_out, grad_y):
        x_out, mean, rstd, weight = ctx.saved_tensors
        if grad_y is None:  # y unused: plain residual add backward
            dx = grad_x_out
            dh = dx.to(ctx.h_dtype) if dx is not None else None
            return dx, dh, None, None, None, None, None
        if grad_x_out is not None:
            grad_x_out = grad_x_out.contiguous()
        dx, dh, dw, db = _C.residual_ln_bwd(grad_y.contiguous(), grad_x_out, x_out, mean, rstd, weight,
                                            ctx.has_bias, ctx.h_dtype, ctx.impl)
        if dh is None:  # same dtype as x: share the gradient, as eager AddBackward does
            dh = dx
        return dx, dh, dw, (db if ctx.has_bias else None), None, None, None


def fused_residual_ln(x, h, weight, bias=None, eps=1e-5, y_dtype=None, impl="auto"):
    out_dtype = torch.promote_types(x.dtype, h.dtype)
    if x.dtype != out_dtype:
        x = x.to(out_dtype)
    if y_dtype is None:
        y_dtype = _default_y_dtype(out_dtype)
    return _ResidualLayerNorm.apply(x.contiguous(), h.contiguous(), weight.contiguous(),
                                    None if bias is None else bias.contiguous(), float(eps), y_dtype,
                                    _impl(impl))


class _BiasGelu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, bias, impl):
        ctx.save_for_backward(h, bias)
        ctx.impl = impl
        return _C.bias_gelu_fwd(h, bias, impl)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y):
        h, bias = ctx.saved_tensors
        dh, db = _C.bias_gelu_bwd(grad_y.contiguous(), h, bias, ctx.impl)
        return dh, db, None


def fused_bias_gelu(h, bias, impl="auto"):
    return _BiasGelu.apply(h.contiguous(), bias.contiguous(), _impl(impl))


# ---- PyTorch references (what the fused ops replace) ------------------------------------------

def residual_ln_reference(x, h, weight, bias=None, eps=1e-5, y_dtype=None):
    x_out = x + h
    y = torch.nn.functional.layer_norm(x_out, (x_out.shape[-1],), weight, bias, eps)
    if y_dtype is not None:
        y = y.to(y_dtype)
    return x_out, y


def bias_gelu_reference(h, bias):
    return torch.nn.functional.gelu(h + bias)
