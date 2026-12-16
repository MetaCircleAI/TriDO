"""Mask pinned XYZ gradients and reduce segment RMS without changing lane order."""
import torch
import triton
import triton.language as tl


@triton.jit
def _mask(X, L, Pins, Y, Peaks, Counts, GROUPS: tl.constexpr, PARTS: tl.constexpr,
          BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    group = pid // PARTS
    ids = tl.arange(0, GROUPS)
    start = tl.sum(tl.load(L + ids, ids < group, 0), 0)
    size = 3 * tl.load(L + group)
    peak = tl.full((BLOCK,), 0., tl.float32)
    bad = tl.full((BLOCK,), 0, tl.int32)
    free = tl.full((BLOCK,), 0, tl.int32)
    for off in range((pid % PARTS) * BLOCK, size, PARTS * BLOCK):
        i = off + tl.arange(0, BLOCK)
        active = tl.load(Pins + start + i // 3, i < size, 1) == 0
        free += active.to(tl.int32)
        k = 3 * start + i
        x = tl.load(X + k, active, 0.)
        tl.store(Y + k, x, i < size)
        peak = tl.maximum(peak, tl.abs(x))
        bad |= (x != x).to(tl.int32)
    tl.store(Peaks + pid, tl.where(tl.max(bad, 0) != 0, float('nan'), tl.max(peak, 0)))
    tl.store(Counts + pid, tl.sum(free, 0))


@triton.jit
def _squares(Y, L, Peaks, Squares, GROUPS: tl.constexpr, PARTS: tl.constexpr,
             WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    group = pid // (WIDTH // BLOCK)
    part = group * PARTS + tl.arange(0, PARTS)
    scale = tl.max(tl.load(Peaks + part), 0)
    ids = tl.arange(0, GROUPS)
    start = 3 * tl.sum(tl.load(L + ids, ids < group, 0), 0)
    size = 3 * tl.load(L + group)
    divisor = tl.where(scale > 0., scale, 1.)
    squares = tl.full((BLOCK,), 0., tl.float32)
    for off in range((pid % (WIDTH // BLOCK)) * BLOCK, size, WIDTH):
        i = off + tl.arange(0, BLOCK)
        x = tl.load(Y + start + i, i < size, 0.)
        v = tl.div_rn(x, divisor)
        squares += v * v
    # Odd pitch preserves the scalar load layout of the unaligned segment reduction.
    tl.store(Squares + pid * BLOCK + group + tl.arange(0, BLOCK), squares)


@triton.jit
def _finish(Peaks, Counts, Squares, RMS, PARTS: tl.constexpr, WIDTH: tl.constexpr):
    group = tl.program_id(0)
    part = group * PARTS + tl.arange(0, PARTS)
    peaks = tl.load(Peaks + part)
    scale = tl.max(peaks, 0)
    squares = tl.load(Squares + group * (WIDTH + 1) + tl.arange(0, WIDTH))
    count = tl.maximum(tl.sum(tl.load(Counts + part), 0), 1).to(tl.float32)
    total = tl.sum(squares, 0)
    tiny = 1.1754943508222875e-38
    rms = tl.maximum(scale * tl.sqrt(tl.maximum(tl.div_rn(total, count), tiny)), tiny)
    nan = tl.max((peaks != peaks).to(tl.int32), 0) != 0
    tl.store(RMS + group, tl.where(nan | (total != total), float('nan'), rms))


def masked_rms(x, lengths, pins):
    assert x.ndim == 2 and x.size(1) == 3 and x.dtype == torch.float32
    assert pins.shape == (len(x),) and pins.dtype == torch.bool
    assert lengths.ndim == 1 and lengths.dtype in (torch.int32, torch.int64)
    assert x.device == pins.device == lengths.device and x.is_cuda
    x, lengths = x.contiguous(), lengths.contiguous()
    n = lengths.numel()
    groups = triton.next_power_of_2(n)
    parts, width, block = 32, 4096, 128
    raw = torch.empty_like(x)
    peaks = x.new_empty(n * parts)
    counts = x.new_empty(n * parts, dtype=torch.int32)
    sums = x.new_empty(n * (width + 1))
    rms = x.new_empty(n)
    _mask[(n * parts,)](x, lengths, pins.contiguous(), raw, peaks, counts, groups, parts, 512, num_warps=4)
    _squares[(n * (width // block),)](raw, lengths, peaks, sums, groups, parts, width, block, num_warps=2)
    _finish[(n,)](peaks, counts, sums, rms, parts, width, num_warps=16)
    return raw, rms
