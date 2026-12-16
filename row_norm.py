"""Small-width LayerNorm. Compute row gradients and affine partials together."""
import torch
import triton
import triton.language as tl
import pooling


@triton.jit
def _norm(X, W, B, Y, MEAN, INV, DY, PART, N, EPS: tl.constexpr, D: tl.constexpr,
          COLS: tl.constexpr, ROWS: tl.constexpr, BACK: tl.constexpr, SPLIT: tl.constexpr = False,
          Proj=None, Ids=None, PoolGrad=None):
    pid = tl.program_id(0)
    row = pid * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, COLS)
    mask = (row[:, None] < N) & (col[None, :] < D)
    offsets = row[:, None] * D + col[None, :]
    if SPLIT:
        # Each program lies entirely within one view for aligned buckets.
        size = N // 3
        view = pid * ROWS // size
        source = tl.where(view == 0, X[0], tl.where(view == 1, X[1], X[2]))
        x = tl.load(source + (offsets - view * size * D), mask, 0.).to(tl.float32)
    else:
        x = tl.load(X + offsets, mask, 0.).to(tl.float32)
    w = tl.load(W + col, col < D, 0.).to(tl.float32)
    if BACK:
        mean = tl.load(MEAN + row, row < N, 0.)
        inv = tl.load(INV + row, row < N, 0.)
        z = tl.where(mask, (x - mean[:, None]) * inv[:, None], 0.)
        dy = tl.load(DY + offsets, mask, 0.).to(tl.float32)
        if PoolGrad is not None:
            group = tl.load(Ids + row, row < N, 0)
            dy += tl.load(PoolGrad + group[:, None] * D + col[None, :], mask, 0.)
        g = dy * w[None, :]
        a = tl.sum(g, 1) / D
        b = tl.sum(g * z, 1) / D
        dx = (g - a[:, None] - z * b[:, None]) * inv[:, None]
        tl.store(Y + offsets, dx, mask)
        tl.store(PART + pid * 2 * D + col, tl.sum(dy * z, 0), col < D)
        tl.store(PART + pid * 2 * D + D + col, tl.sum(dy, 0), col < D)
    else:
        bias = tl.load(B + col, col < D, 0.).to(tl.float32)
        mean = tl.sum(x, 1) / D
        delta = tl.where(mask, x - mean[:, None], 0.)
        inv = tl.rsqrt(tl.sum(delta * delta, 1) / D + EPS)
        y = (delta * inv[:, None]) * w[None, :] + bias[None, :]
        tl.store(Y + offsets, y, mask)
        if Proj is not None:
            tl.store(Proj + offsets, y, mask)
        tl.store(MEAN + row, mean, row < N)
        tl.store(INV + row, inv, row < N)


class PooledNorm(torch.autograd.Function):
    """Keep episode sums in FP32 and emit a separate BF16 projection input."""
    @staticmethod
    def forward(ctx, x, w, b, eps, lengths, ids):
        x = x.contiguous()
        n, d = x.shape
        assert ids.shape == (n,) and lengths.ndim == 1 and lengths.numel() > 0
        assert ids.dtype in (torch.int32, torch.int64) and lengths.dtype in (torch.int32, torch.int64)
        assert x.device == ids.device == lengths.device and w.shape == b.shape == (d,)
        mean, inv = w.new_empty(n), w.new_empty(n)
        y, z = w.new_empty(x.shape), torch.empty_like(x, dtype=torch.bfloat16)
        _norm[(triton.cdiv(n, 8),)](x, w, b, y, mean, inv, None, None, n, eps, d,
                                    triton.next_power_of_2(d), 8, False, Proj=z, num_warps=1)
        ctx.save_for_backward(x, w, mean, inv, ids.contiguous())
        return z, pooling.reduce_rows(y, lengths, (32, 16, 16, 4))

    @staticmethod
    def backward(ctx, dz, dp):
        x, w, mean, inv, ids = ctx.saved_tensors
        n, d = x.shape
        blocks = triton.cdiv(n, 16)
        partial = w.new_empty((blocks, 2, d))
        dx = torch.empty_like(x)
        _norm[(blocks,)](x, w, None, dx, mean, inv, dz.contiguous(), partial, n, 0., d,
                         triton.next_power_of_2(d), 16, True, Ids=ids, PoolGrad=dp.contiguous(), num_warps=1)
        dw, db = partial.sum(0).unbind(0)
        return dx, dw, db, None, None, None


class RowNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, eps, forward_plan, backward_plan, for_projection):
        x = x.contiguous()
        d = x.size(-1)
        n = x.numel() // d
        rows, warps = forward_plan
        mean = w.new_empty(n)
        inv = w.new_empty(n)
        y = w.new_empty(x.shape, dtype=torch.bfloat16 if for_projection else w.dtype)
        _norm[(triton.cdiv(n, rows),)](x, w, b, y, mean, inv, None, None, n, eps, d,
                                       triton.next_power_of_2(d), rows, False, num_warps=warps)
        ctx.save_for_backward(x, w, mean, inv)
        ctx.plan = backward_plan
        return y

    @staticmethod
    def backward(ctx, grad):
        x, w, mean, inv = ctx.saved_tensors
        d, n = x.size(-1), mean.numel()
        rows, warps = ctx.plan
        blocks = triton.cdiv(n, rows)
        partial = w.new_empty((blocks, 2, d))
        dx = torch.empty_like(x)
        _norm[(blocks,)](x, w, None, dx, mean, inv, grad.contiguous(), partial, n, 0., d,
                         triton.next_power_of_2(d), rows, True, num_warps=warps)
        dw, db = partial.sum(0).unbind(0)
        return dx, dw, db, None, None, None, None


class _ViewNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x0, x1, x2, w, b, eps):
        n, d = 3 * x0.size(0), x0.size(1)
        mean, inv = w.new_empty(n), w.new_empty(n)
        y = x0.new_empty((3, *x0.shape))
        _norm[(n // 8,)]((x0, x1, x2), w, b, y, mean, inv, None, None, n, eps, d,
                         triton.next_power_of_2(d), 8, False, True, num_warps=2)
        ctx.save_for_backward(x0, x1, x2, w, mean, inv)
        return y

    @staticmethod
    def backward(ctx, grad):
        x0, x1, x2, w, mean, inv = ctx.saved_tensors
        n, d = mean.numel(), x0.size(1)
        partial = w.new_empty((n // 16, 2, d))
        dx = x0.new_empty((3, *x0.shape))
        _norm[(n // 16,)]((x0, x1, x2), w, None, dx, mean, inv, grad.contiguous(), partial, n,
                          0., d, triton.next_power_of_2(d), 16, True, True, num_warps=1)
        dw, db = partial.sum(0).unbind(0)
        return (*dx.unbind(0), dw, db, None)


def normalize_views(layer, views, accelerated):
    if (accelerated and torch.is_autocast_enabled('cuda') and len(views) == 3
            and views[0].size(0) > 0 and views[0].size(0) % 16 == 0
            and all(x.is_cuda and x.is_contiguous() and x.dtype == torch.bfloat16
                    and x.shape == views[0].shape for x in views)):
        return _ViewNorm.apply(*views, layer.weight, layer.bias, layer.eps)
    return normalize(layer, torch.stack(views, dim=0 if accelerated else 1),
                     accelerated, for_projection=True)


def normalize(layer, x, accelerated, *, for_projection=False):
    if not accelerated or not x.is_cuda or not torch.is_autocast_enabled('cuda'):
        return layer(x)
    forward, backward = ((8, 2), (16, 1)) if for_projection else ((8, 1), (16, 1))
    return RowNorm.apply(x, layer.weight, layer.bias, layer.eps, forward, backward, for_projection)
