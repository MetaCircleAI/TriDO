"""Construct the three clipped views in one pass over contiguous history rows."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _views(G, H, U, P, IDS, RMS, SCALE, OUT, N, WIDTH: tl.constexpr, ROWS: tl.constexpr,
           COLS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, COLS)
    valid = row < N
    free = tl.load(P + row, valid, 1) == 0
    group = tl.load(IDS + row, valid, 0)
    rms = tl.load(RMS + group, valid, 1.)
    coord = tl.arange(0, 4)
    mask = valid[:, None] & (coord[None, :] < 3)
    g = tl.load(G + 3 * row[:, None] + coord[None, :], mask, 0.)
    base = OUT + row * 3
    tl.store(base[:, None] + coord[None, :], 10. * libdevice.tanh(tl.div_rn(g, rms[:, None]) * 0.1), mask)
    offset = row[:, None] * WIDTH + col[None, :]
    read = free[:, None] & (col[None, :] < WIDTH)
    write = valid[:, None] & (col[None, :] < WIDTH)
    h = tl.load(H + offset, read, 0.)
    u = tl.load(U + offset, read, 0.)
    scale = tl.load(SCALE + 3 * group[:, None] + col[None, :] % 3, write, 1.)
    dh = tl.div_rn(h, rms[:, None])
    du = tl.div_rn(u, scale)
    dest = OUT + N * 3 + offset
    tl.store(dest, 10. * libdevice.tanh(dh * 0.1), write)
    tl.store(dest + N * WIDTH, 10. * libdevice.tanh(du * 0.1), write)


def views(raw, history, pinned, ids, rms, scale, plan=(8, 1)):
    n, width = history.last_gradient.shape
    rows, warps = plan
    # Each stem consumes one contiguous BF16 matrix under training autocast.
    out = raw.new_empty(n * (3 + 2 * width), dtype=torch.bfloat16)
    _views[(triton.cdiv(n, rows),)](raw.contiguous(), history.last_gradient.contiguous(),
        history.last_update.contiguous(), pinned.contiguous(), ids.contiguous(), rms.contiguous(),
        scale.contiguous(), out, n, width, rows, triton.next_power_of_2(width), num_warps=warps)
    return tuple(x.view(n, -1) for x in out.split((3*n, width*n, width*n)))
