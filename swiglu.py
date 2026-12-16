"""Fused SiLU gate with the BF16 rounding boundaries of the unfused graph."""
import torch
import triton
import triton.language as tl


@triton.jit
def _gate(X, G, Y, N, D: tl.constexpr, BLOCK: tl.constexpr, BACK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    j = i + (i // D) * D
    mask = i < N
    a = tl.load(X + j, mask, 0.).to(tl.float32)
    b = tl.load(X + j + D, mask, 0.).to(tl.float32)
    den = 1. + tl.exp(-a)
    f = tl.div_rn(a, den).to(tl.bfloat16).to(tl.float32)
    if BACK:
        g = tl.load(G + i, mask, 0.).to(tl.float32)
        s = 1. / den
        df = (g * b).to(tl.bfloat16).to(tl.float32)
        tl.store(Y + j, df * s * (1. + a * (1. - s)), mask)
        tl.store(Y + j + D, g * f, mask)
    else:
        tl.store(Y + i, b * f, mask)


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x = x.contiguous()
        ctx.save_for_backward(x)
        y = x.new_empty((*x.shape[:-1], x.size(-1) // 2))
        _gate[(triton.cdiv(y.numel(), 1024),)](x, None, y, y.numel(), y.size(-1), 1024, False, num_warps=8)
        return y

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        dx = torch.empty_like(x)
        _gate[(triton.cdiv(g.numel(), 1024),)](x, g.contiguous(), dx, g.numel(), g.size(-1), 1024, True, num_warps=8)
        return dx


def gated(x, accelerated):
    if accelerated and x.is_cuda and x.dtype == torch.bfloat16 and x.numel() and x.size(-1) % 2 == 0:
        return _Gate.apply(x)
    control, content = x.chunk(2, -1)
    return torch.nn.functional.silu(control) * content
