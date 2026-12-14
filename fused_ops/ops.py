"""PyTorch ops for the fused CUDA kernels in csrc/.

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

Two call paths with the same kernels and the same math:
  * under torch.compile (torch.compiler.is_compiling()): torch.library custom ops (fused_ops::*)
    with fake implementations and registered autograd, so the compiler treats them as opaque
    nodes instead of graph-breaking. Custom ops may not return None or aliased outputs: an
    output that is not needed (dh when h has x's dtype, db without bias) comes back as an empty
    tensor and is replaced in Python.
  * otherwise: a plain torch.autograd.Function calling the extension directly. Measured CPU cost
    per forward call with autograd: ~104 us for the custom-op path vs ~25 us for the Function
    (eager `x + h; layer_norm` ~34 us); with ~13 calls per step forward plus backward, the
    custom-op overhead made the host-bound shakespeare_char config slower than eager.
"""
from typing import Optional

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from . import _C

_IMPL = {"auto": 0, "generic": 1, "naive": 2}
_EMPTY = (0,)


def _impl(impl):
    try:
        return _IMPL[impl]
    except KeyError:
        raise ValueError(f"impl must be one of {list(_IMPL)}, got {impl!r}") from None


def _acc_dtype(dtype):
    return torch.float64 if dtype == torch.float64 else torch.float32


# ------------------------------------------------------------------ residual + LayerNorm
@torch.library.custom_op("fused_ops::residual_ln_fwd", mutates_args=())
def residual_ln_fwd(x: Tensor, h: Tensor, weight: Tensor, bias: Optional[Tensor], eps: float,
                    y_dtype: torch.dtype, impl: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    x_out, y, mean, rstd = _C.residual_ln_fwd(x, h, weight, bias, eps, y_dtype, impl)
    return x_out, y, mean, rstd


@residual_ln_fwd.register_fake
def _(x, h, weight, bias, eps, y_dtype, impl):
    rows = x.numel() // x.shape[-1] if x.shape[-1] else 0
    acc = _acc_dtype(x.dtype)
    return (torch.empty_like(x), x.new_empty(x.shape, dtype=y_dtype),
            x.new_empty((rows,), dtype=acc), x.new_empty((rows,), dtype=acc))


@torch.library.custom_op("fused_ops::residual_ln_bwd", mutates_args=())
def residual_ln_bwd(dy: Tensor, grad_x_out: Optional[Tensor], x_out: Tensor, mean: Tensor, rstd: Tensor,
                    weight: Tensor, has_bias: bool, h_dtype: torch.dtype,
                    impl: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    dx, dh, dw, db = _C.residual_ln_bwd(dy, grad_x_out, x_out, mean, rstd, weight, has_bias, h_dtype, impl)
    empty = x_out.new_empty(_EMPTY)
    return dx, (dh if dh is not None else empty), dw, (db if db is not None else empty.clone())


@residual_ln_bwd.register_fake
def _(dy, grad_x_out, x_out, mean, rstd, weight, has_bias, h_dtype, impl):
    dh = x_out.new_empty(x_out.shape, dtype=h_dtype) if h_dtype != x_out.dtype else x_out.new_empty(_EMPTY)
    db = torch.empty_like(weight) if has_bias else x_out.new_empty(_EMPTY)
    return torch.empty_like(x_out), dh, torch.empty_like(weight), db


def _rln_setup(ctx, inputs, output):
    x, h, weight, bias, eps, y_dtype, impl = inputs
    x_out, y, mean, rstd = output
    ctx.save_for_backward(x_out, mean, rstd, weight)
    ctx.has_bias = bias is not None
    ctx.h_dtype = h.dtype
    ctx.impl = impl
    ctx.mark_non_differentiable(mean, rstd)


def _rln_backward(ctx, grad_x_out, grad_y, _gmean, _grstd):
    x_out, mean, rstd, weight = ctx.saved_tensors
    if grad_y is None:  # y unused: plain residual-add backward
        dh = grad_x_out.to(ctx.h_dtype) if grad_x_out is not None else None
        return grad_x_out, dh, None, None, None, None, None
    dx, dh, dw, db = residual_ln_bwd(grad_y.contiguous(),
                                     None if grad_x_out is None else grad_x_out.contiguous(),
                                     x_out, mean, rstd, weight, ctx.has_bias, ctx.h_dtype, ctx.impl)
    if ctx.h_dtype == x_out.dtype:  # same dtype: share the gradient, as eager AddBackward does
        dh = dx
    return dx, dh, dw, (db if ctx.has_bias else None), None, None, None


residual_ln_fwd.register_autograd(_rln_backward, setup_context=_rln_setup)


class _ResidualLNFunction(torch.autograd.Function):
    """Eager-mode path: same kernels as the custom ops, without the custom-op dispatch overhead."""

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
        if grad_y is None:
            dh = grad_x_out.to(ctx.h_dtype) if grad_x_out is not None else None
            return grad_x_out, dh, None, None, None, None, None
        dx, dh, dw, db = _C.residual_ln_bwd(grad_y.contiguous(),
                                            None if grad_x_out is None else grad_x_out.contiguous(),
                                            x_out, mean, rstd, weight, ctx.has_bias, ctx.h_dtype, ctx.impl)
        if dh is None:
            dh = dx
        return dx, dh, dw, (db if ctx.has_bias else None), None, None, None


def fused_residual_ln(x, h, weight, bias=None, eps=1e-5, y_dtype=None, impl="auto"):
    out_dtype = torch.promote_types(x.dtype, h.dtype)
    if x.dtype != out_dtype:
        x = x.to(out_dtype)
    if y_dtype is None:
        y_dtype = (torch.get_autocast_dtype("cuda")
                   if torch.is_autocast_enabled("cuda") and out_dtype != torch.float64 else out_dtype)
    args = (x.contiguous(), h.contiguous(), weight.contiguous(),
            None if bias is None else bias.contiguous(), float(eps), y_dtype, _impl(impl))
    if torch.compiler.is_compiling():
        x_out, y, _, _ = residual_ln_fwd(*args)
        return x_out, y
    return _ResidualLNFunction.apply(*args)


# ------------------------------------------------------------------ bias + GELU
@torch.library.custom_op("fused_ops::bias_gelu_fwd", mutates_args=())
def bias_gelu_fwd(h: Tensor, bias: Tensor, impl: int) -> Tensor:
    return _C.bias_gelu_fwd(h, bias, impl)


@bias_gelu_fwd.register_fake
def _(h, bias, impl):
    return torch.empty_like(h)


@torch.library.custom_op("fused_ops::bias_gelu_bwd", mutates_args=())
def bias_gelu_bwd(dy: Tensor, h: Tensor, bias: Tensor, impl: int) -> tuple[Tensor, Tensor]:
    dh, db = _C.bias_gelu_bwd(dy, h, bias, impl)
    return dh, db


@bias_gelu_bwd.register_fake
def _(dy, h, bias, impl):
    return torch.empty_like(h), torch.empty_like(bias)


def _bg_setup(ctx, inputs, output):
    h, bias, impl = inputs
    ctx.save_for_backward(h, bias)
    ctx.impl = impl


def _bg_backward(ctx, grad_y):
    h, bias = ctx.saved_tensors
    dh, db = bias_gelu_bwd(grad_y.contiguous(), h, bias, ctx.impl)
    return dh, db, None


bias_gelu_fwd.register_autograd(_bg_backward, setup_context=_bg_setup)


class _BiasGeluFunction(torch.autograd.Function):
    """Eager-mode path: same kernels as the custom ops, without the custom-op dispatch overhead."""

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
    args = (h.contiguous(), bias.contiguous(), _impl(impl))
    if torch.compiler.is_compiling():
        return bias_gelu_fwd(*args)
    return _BiasGeluFunction.apply(*args)


# ---- PyTorch references (what the fused ops replace) ------------------------------------------

def residual_ln_reference(x, h, weight, bias=None, eps=1e-5, y_dtype=None):
    x_out = x + h
    y = torch.nn.functional.layer_norm(x_out, (x_out.shape[-1],), weight, bias, eps)
    if y_dtype is not None:
        y = y.to(y_dtype)
    return x_out, y


def bias_gelu_reference(h, bias):
    return torch.nn.functional.gelu(h + bias)
