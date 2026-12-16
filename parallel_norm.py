"""Segment-wise FP32 peak, scaled sum of squares and in-place normalization."""
import torch
import triton
import triton.language as tl


@triton.jit
def _reduce_xyz(X, L, Peaks, Sums, Y, GROUPS: tl.constexpr, PARTS: tl.constexpr,
                BLOCK: tl.constexpr, PHASE: tl.constexpr):
    pid = tl.program_id(0)
    group = pid // PARTS
    ids = tl.arange(0, GROUPS)
    start = 3 * tl.sum(tl.load(L + ids, ids < group, 0), 0)
    n = tl.load(L + group) * 3
    if PHASE == 0:
        maxima = tl.full((BLOCK,), 0., tl.float32)
        invalid = tl.full((BLOCK,), 0, tl.int32)
    elif PHASE == 1:
        peaks = tl.load(Peaks + group * PARTS + tl.arange(0, PARTS))
        peak = tl.max(peaks, 0)
        bad = tl.max((peaks != peaks).to(tl.int32), 0)
        divisor = tl.where((peak > 0.) & (bad == 0), peak, 1.)
        squares = tl.full((BLOCK,), 0., tl.float32)
    else:
        norm = tl.sqrt(tl.sum(tl.load(Sums + group * PARTS + tl.arange(0, PARTS)), 0))
        divisor = tl.where(norm > 0., norm, 1.)
    for off in range((pid % PARTS) * BLOCK, n, BLOCK * PARTS):
        k = off + tl.arange(0, BLOCK)
        x = tl.load(X + start + k, k < n, 0.)
        if PHASE == 0:
            maxima = tl.maximum(maxima, tl.abs(x))
            invalid = invalid | (x != x).to(tl.int32)
        else:
            scaled = tl.div_rn(x, divisor)
            tl.store(Y + start + k, scaled, k < n)
            if PHASE == 1:
                squares += scaled * scaled
    if PHASE == 0:
        tl.store(Peaks + pid, tl.where(tl.max(invalid, 0) != 0, float('nan'), tl.max(maxima, 0)))
    elif PHASE == 1:
        tl.store(Sums + pid, tl.sum(squares, 0))


def normalize_xyz(x, lengths, plan=(512, 32, 4)):
    assert x.ndim == 2 and x.size(1) == 3 and x.dtype == torch.float32
    x = x.contiguous()
    lengths = lengths.contiguous()
    block, parts, warps = plan
    grid = (lengths.numel() * parts,)
    peaks, sums = x.new_empty(grid), x.new_empty(grid)
    out = torch.empty_like(x)
    for phase in range(3):
        _reduce_xyz[grid](out if phase == 2 else x, lengths, peaks, sums, out,
                          triton.next_power_of_2(lengths.numel()), parts, block, phase, num_warps=warps)
    return out
