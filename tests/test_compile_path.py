"""The torch.compile path (torch.library custom ops) must match the eager path (autograd.Function)."""
import pytest
import torch

from fused_ops import fused_bias_gelu, fused_residual_ln

dev = "cuda"


@pytest.mark.parametrize("bias", [True, False])
def test_residual_ln_compiled_matches_eager(bias):
    g = torch.Generator(device=dev).manual_seed(0)
    x = torch.randn(64, 384, device=dev, generator=g)
    h = torch.randn(64, 384, device=dev, generator=g).to(torch.bfloat16)
    w = torch.randn(384, device=dev, generator=g)
    b = torch.randn(384, device=dev, generator=g) if bias else None
    gy = torch.randn(64, 384, device=dev, generator=g)

    def f(x, h, w, b):
        x_out, y = fused_residual_ln(x, h, w, b, y_dtype=torch.bfloat16)
        return (x_out * 0.5).sum() + (y.float() * gy).sum()

    def run(fn):
        ins = [t.detach().clone().requires_grad_(True) if t is not None else None for t in (x, h, w, b)]
        loss = fn(*ins)
        loss.backward()
        return [loss] + [t.grad for t in ins if t is not None]

    torch._dynamo.reset()
    eager = run(f)
    compiled = run(torch.compile(f, fullgraph=True))  # fullgraph: fails on any graph break
    for a, c in zip(eager, compiled):
        torch.testing.assert_close(c, a, atol=1e-5, rtol=1e-5)


def test_bias_gelu_compiled_matches_eager():
    g = torch.Generator(device=dev).manual_seed(0)
    h = torch.randn(64, 1536, device=dev, generator=g).to(torch.bfloat16)
    b = torch.randn(1536, device=dev, generator=g)

    def f(h, b):
        return (fused_bias_gelu(h, b).float() ** 2).sum()

    def run(fn):
        hi, bi = h.detach().clone().requires_grad_(True), b.detach().clone().requires_grad_(True)
        loss = fn(hi, bi)
        loss.backward()
        return loss, hi.grad, bi.grad

    torch._dynamo.reset()
    for a, c in zip(run(f), run(torch.compile(f, fullgraph=True))):
        torch.testing.assert_close(c, a, atol=1e-5, rtol=1e-5)
