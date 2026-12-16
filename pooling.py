"""FP32 pooling of contiguous episodes. The backward is an ordinary gather."""
import torch
import triton
import triton.language as tl


@triton.jit
def _partial(X, L, Y, WIDTH: tl.constexpr, GROUPS: tl.constexpr, ROWS: tl.constexpr,
             COLS: tl.constexpr, PARTS: tl.constexpr):
    pid = tl.program_id(0)
    group = pid // PARTS
    col = tl.program_id(1) * COLS + tl.arange(0, COLS)
    ids = tl.arange(0, GROUPS)
    start = tl.sum(tl.load(L + ids, ids < group, 0), 0)
    size = tl.load(L + group)
    acc = tl.full((ROWS, COLS), 0., tl.float32)
    for i in range((pid % PARTS) * ROWS, size, PARTS * ROWS):
        row = i + tl.arange(0, ROWS)
        mask = (row[:, None] < size) & (col[None, :] < WIDTH)
        acc += tl.load(X + (start + row[:, None]) * WIDTH + col[None, :], mask, 0.)
    tl.store(Y + pid * WIDTH + col, tl.sum(acc, 0), col < WIDTH)


def reduce_rows(x, lengths, plan):
    rows, cols, parts, warps = plan
    groups, width = lengths.numel(), x.shape[1]
    y = x.new_empty((groups, parts, width))
    _partial[(groups * parts, triton.cdiv(width, cols))](
        x.contiguous(), lengths.contiguous(), y, width, triton.next_power_of_2(groups),
        rows, cols, parts, num_warps=warps)
    return y.sum(1) if parts > 1 else y[:, 0].clone()


class _EpisodeSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lengths, ids):
        ctx.save_for_backward(ids)
        return reduce_rows(x, lengths, (32, 16, 16, 4))


    @staticmethod
    def backward(ctx, grad):
        return grad.index_select(0, ctx.saved_tensors[0]), None, None


episode_sum = _EpisodeSum.apply


class BroadcastScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scale, lengths, ids):
        ctx.save_for_backward(lengths)
        return scale.index_select(0, ids)

    @staticmethod
    def backward(ctx, grad):
        lengths, = ctx.saved_tensors
        return reduce_rows(grad, lengths, (256, 4, 32, 4)), None, None
