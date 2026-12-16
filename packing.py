"""Offset concatenated CSR meshes in place, including the graph padding segment."""
import torch
import triton
import triton.language as tl


@triton.jit
def _offsets(Layout, Rows, Edges, Ids, Lengths, TILE: tl.constexpr):
    i, chunk = tl.program_id(0), tl.program_id(1)
    meta = Layout + 4 * i
    v = tl.load(meta)
    e = tl.load(meta + 1)
    n = tl.load(meta + 2)
    d = tl.load(meta + 3)
    padded = i == tl.num_programs(0) - 1
    if chunk == 0:
        tl.store(Lengths + i, n)
        if padded:
            tl.store(Rows + v + n, e)
    for base in range(chunk * TILE, n, tl.num_programs(1) * TILE):
        j = base + tl.arange(0, TILE)
        if padded:
            offset = tl.full((TILE,), 0, tl.int64)
        else:
            offset = tl.load(Rows + v + j, j < n, 0)
        tl.store(Rows + v + j, e + offset, j < n)
        tl.store(Ids + v + j, i, j < n)
    for base in range(chunk * TILE, d, tl.num_programs(1) * TILE):
        j = base + tl.arange(0, TILE)
        neighbor = tl.load(Edges + e + j, j < d, 0)
        tl.store(Edges + e + j, v + neighbor, j < d)


class GraphPacker:
    def __init__(self, batch_size, device):
        self.host = torch.empty((batch_size + 1, 4), dtype=torch.long, pin_memory=True)
        self.layout = torch.empty_like(self.host, device=device)
        self.meta = self.host.numpy()

    def pack(self, graphs, sizes, rows, edges, ids, lengths, plan=(256, 32, 4)):
        v = e = 0
        for i, (graph, n) in enumerate(zip(graphs, sizes, strict=True)):
            d = graph.neighbors.numel()
            self.meta[i] = v, e, n, d
            v += n
            e += d
        assert v < ids.numel() and e <= edges.numel() and len(graphs) + 1 == len(self.host)
        # The CSR kernel reads row offsets, not the storage capacity. Isolated
        # dummy vertices keep the unused tail out of both graph traversals.
        self.meta[-1] = v, e, ids.numel() - v, 0
        # Training checks validity on the host before this bucket can be reused.
        self.layout.copy_(self.host, non_blocking=True)
        torch.cat([g.row_ptr[:-1] for g in graphs], out=rows[:v])
        torch.cat([g.neighbors for g in graphs], out=edges[:e])
        tile, chunks, warps = plan
        _offsets[(len(self.host), chunks)](self.layout, rows, edges, ids, lengths, tile, num_warps=warps)
