"""BF16 affine layers with a tiled FP32 bias gradient reduction."""
import torch
import triton
import triton.language as tl


@triton.jit
def _bias(X, Y, N, D: tl.constexpr, R: tl.constexpr, C: tl.constexpr, STRIDED: tl.constexpr):
    part = tl.program_id(0)
    parts = tl.num_programs(0)
    cols = tl.program_id(1) * C + tl.arange(0, C)
    if STRIDED:
        start = part * R
        stop = N
        step = parts * R
    else:
        size = tl.cdiv(N, parts)
        start = part * size
        stop = tl.minimum(start + size, N)
        step = R
    acc = tl.full((R, C), 0., tl.float32)
    for i in range(start, stop, step):
        row = i + tl.arange(0, R)
        mask = (row[:, None] < stop) & (cols[None, :] < D)
        acc += tl.load(X + row[:, None] * D + cols[None, :], mask, 0.).to(tl.float32)
    tl.store(Y + part * D + cols, tl.sum(acc, 0), cols < D)


def bias_grad(g, plan):
    rows, cols, warps, factor, strided = plan
    n, d = g.shape
    sms = torch.cuda.get_device_properties(g.device).multi_processor_count
    parts = min(triton.cdiv(n,rows),sms*factor)
    scratch = g.new_empty((parts,d),dtype=torch.float32)
    _bias[(parts,triton.cdiv(d,cols))](g.contiguous(),scratch,n,d,rows,cols,strided,num_warps=warps)
    return scratch.sum(0)


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias):
        ctx.save_for_backward(x, weight)
        return torch.nn.functional.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        g = grad.reshape(-1, grad.size(-1))
        dx = (g @ weight).reshape_as(x) if ctx.needs_input_grad[0] else None
        dw = g.T @ x.reshape(-1, x.size(-1))
        db = bias_grad(g, (32, 16, 1, 2, True))
        return dx, dw, db.to(g.dtype)


def linear(layer, x, accelerated):
    if accelerated and x.is_cuda and torch.is_autocast_enabled('cuda'):
        return _Linear.apply(x.bfloat16(), layer.weight.bfloat16(), layer.bias.bfloat16())
    return layer(x)
