"""Segmented reductions on contiguous XYZ vectors, without intermediate node-sized buffers."""
import torch
import triton
import triton.language as tl


@triton.jit
def _stats(X, L, P, OUT, GROUPS: tl.constexpr, BLOCK: tl.constexpr, MODE: tl.constexpr):
    i = tl.program_id(0)
    ids = tl.arange(0, GROUPS)
    start = tl.sum(tl.load(L + ids, ids < i, 0), 0)
    n = tl.load(L + i)
    peak = tl.full((BLOCK,), 0., tl.float32)
    bad = tl.full((BLOCK,), 0, tl.int32)
    for off in range(0, n * 3, BLOCK):
        k = off + tl.arange(0, BLOCK)
        x = tl.load(X + 3 * start + k, k < 3 * n, 0.)
        bad = bad | (x != x).to(tl.int32)
        peak = tl.maximum(peak, tl.abs(x))
    scale = tl.max(peak, 0)
    nan = tl.max(bad, 0) != 0
    if MODE == 'finite':
        tl.store(OUT + i, (~nan) & (scale < float('inf')))
    else:
        divisor = tl.where(scale > 0., scale, 1.)
        squares = tl.full((BLOCK,), 0., tl.float32)
        for off in range(0, n * 3, BLOCK):
            k = off + tl.arange(0, BLOCK)
            x = tl.load(X + 3 * start + k, k < 3 * n, 0.)
            scaled = tl.div_rn(x, divisor)
            squares += scaled * scaled
        total = tl.sum(squares, 0)
        if MODE == 'rms':
            free = tl.full((BLOCK,), 0, tl.int32)
            for off in range(0, n, BLOCK):
                k = off + tl.arange(0, BLOCK)
                free += (tl.load(P + start + k, k < n, 1) == 0).to(tl.int32)
            count = tl.maximum(tl.sum(free, 0) * 3, 1).to(tl.float32)
            tiny = 1.1754943508222875e-38
            ms = tl.div_rn(total, count)
            rms = tl.maximum(scale * tl.sqrt(tl.maximum(ms, tiny)), tiny)
            tl.store(OUT + i, tl.where(nan | (total != total), float('nan'), rms))
        else:
            norm = tl.sqrt(total)
            # Match torch.where on non-finite peaks and norms.
            den = tl.where((norm > 0.) & (~nan), norm, 1.)
            div = tl.where(nan, 1., divisor)
            for off in range(0, n * 3, BLOCK):
                k = off + tl.arange(0, BLOCK)
                x = tl.load(X + 3 * start + k, k < 3 * n, 0.)
                tl.store(OUT + 3 * start + k, tl.div_rn(tl.div_rn(x, div), den), k < 3 * n)


def stats(x, lengths, mode, pinned=None, plan=(1024, 8)):
    assert x.ndim == 2 and x.size(1) == 3 and x.dtype == torch.float32
    assert mode in ('rms', 'normalize', 'finite')
    if mode == 'rms':
        assert pinned is not None and pinned.shape == (x.size(0),)
    n = lengths.numel()
    out = x.new_empty(x.shape if mode == 'normalize' else (n,),
                      dtype=torch.bool if mode == 'finite' else x.dtype)
    block, warps = plan
    _stats[(n,)](x.contiguous(), lengths.contiguous(), pinned.contiguous() if pinned is not None else None,
                 out, triton.next_power_of_2(n), block, mode, num_warps=warps)
    return out
