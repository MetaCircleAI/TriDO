"""Known-input checks for optional kernels and independent checkpoint readback."""
import json
import math
from pathlib import Path


def check_ops():
    import torch
    import attention
    import neighborhood
    import pooling
    from row_norm import normalize, PooledNorm
    from swiglu import gated
    from segments import stats
    from masked_rms import masked_rms
    from nedo.nn.network import MeshGraph, NormalizePackedBackward
    rng = torch.Generator(device='cuda').manual_seed(7901)
    result = {}

    def compare(name, x, fast, ref, tolerance):
        x.requires_grad_()
        y, target = fast(x), ref(x)
        g = torch.randn(target.shape, generator=rng, device=x.device, dtype=target.dtype)
        dx, = torch.autograd.grad(y, x, g)
        expected, = torch.autograd.grad(target, x, g)
        for part, a, b in [('output', y, target), ('gradient', dx, expected)]:
            error = float((a.detach().float()-b.detach().float()).norm() / b.detach().float().norm().clamp_min(1e-12))
            if not error <= tolerance:
                raise AssertionError(f'{name} {part}: relative L2 {error} exceeds {tolerance}')
            result[f'{name}_{part}'] = error

    x = torch.randn(521, 3, 240, device='cuda', generator=rng, dtype=torch.bfloat16)
    compare('mix', x, lambda p: attention.fused(p.transpose(0, 1)), attention.reference, 1e-3)
    pair = torch.randn(523, 320, device='cuda', generator=rng, dtype=torch.bfloat16)
    compare('swiglu', pair, lambda v: gated(v, True), lambda v: gated(v, False), 1e-4)
    edges = torch.randint(0, 521, (2, 1543), device='cuda', generator=rng)
    graph = MeshGraph.build(edges, 521)
    x = torch.randn(521, 80, device='cuda', generator=rng)
    compare('csr', x, lambda v: neighborhood.mean(v, graph.row_ptr, graph.neighbors),
            graph.neighbor_mean, 2e-6)
    undirected = MeshGraph.undirected(edges, 521)
    compare('csr_symmetric', x, lambda v: neighborhood.mean(v, undirected.row_ptr, undirected.neighbors, True),
            undirected.neighbor_mean, 2e-6)
    sizes = [1, 32, 0, 257, 231]
    lengths = torch.tensor(sizes, device=x.device)
    ids = torch.arange(len(sizes), device=x.device).repeat_interleave(lengths)
    compare('pool', x, lambda v: pooling.episode_sum(v, lengths, ids),
            lambda v: torch.stack([part.double().sum(0).float() for part in v.split(sizes)]), 2e-6)
    layer = torch.nn.LayerNorm(80, device='cuda')
    z = torch.randn(521, 3, 80, device='cuda', generator=rng, dtype=torch.bfloat16)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        compare('csr_projection', x, lambda v: neighborhood.mean(
            v, undirected.row_ptr, undirected.neighbors, True, for_projection=True),
            lambda v: neighborhood.mean(v, undirected.row_ptr, undirected.neighbors, True).bfloat16(), 0.)
        source = z[:, 0].contiguous().requires_grad_()
        inputs = (source, layer.weight, layer.bias)
        fused = PooledNorm.apply(*inputs, layer.eps, lengths, ids)
        norm = normalize(layer, source, True)
        reference = (norm.bfloat16(), pooling.episode_sum(norm, lengths, ids))
        upstream = tuple(torch.randn(v.shape, device=v.device, dtype=v.dtype, generator=rng) for v in reference)
        for a, b in zip((*fused, *torch.autograd.grad(fused, inputs, upstream)),
                        (*reference, *torch.autograd.grad(reference, inputs, upstream)), strict=True):
            torch.testing.assert_close(a, b, rtol=0., atol=0.)
        result['pooled_norm'] = True
        assert normalize(layer, z, True).dtype == layer(z).dtype
        compare('norm', z, lambda v: normalize(layer, v, True), layer, 1e-3)
        compare('projection_norm', z, lambda v: normalize(layer, v, True, for_projection=True),
                lambda v: normalize(layer, v, True).bfloat16(), 1e-5)
    xyz = torch.randn(521, 3, device='cuda', generator=rng)
    pinned = torch.zeros(521, device='cuda', dtype=torch.bool)
    pinned[0] = True
    xyz[0] = 0
    rms = stats(xyz, lengths, 'rms', pinned, (4096, 16))
    expected = torch.stack([v.square().sum().div(max(1, v.numel())).sqrt() for v in xyz.split(sizes)])
    torch.testing.assert_close(rms, expected.clamp_min(torch.finfo(xyz.dtype).tiny), rtol=2e-6, atol=0)
    xyz[0, 0] = float('nan')
    xyz[-1, 0] = float('inf')
    assert stats(xyz, lengths, 'finite', plan=(1024, 16)).tolist() == [False, True, True, True, False]
    xyz[1, 1] = torch.finfo(xyz.dtype).max
    source = torch.zeros_like(xyz, requires_grad=True)
    def backward(fast):
        value = NormalizePackedBackward.apply(source, lengths, ids, fast)
        return torch.autograd.grad(value, source, xyz)[0]
    torch.testing.assert_close(backward(True), backward(False), equal_nan=True, rtol=1e-5, atol=0)
    result['packed_backward'] = True
    sizes = [1, 0, 4131, 12003, 97, 3]
    lengths = torch.tensor(sizes, device='cuda')
    grad = torch.randn(sum(sizes), 3, device='cuda', generator=rng)
    pins = torch.arange(len(grad), device='cuda') % 17 == 0
    grad[pins] = float('nan')
    grad[-1, 0] = float('inf')
    grad[-5, 1] = float('nan')
    raw, rms = masked_rms(grad, lengths, pins)
    target = grad.masked_fill(pins[:, None], 0.)
    torch.testing.assert_close(raw, target, rtol=0., atol=0., equal_nan=True)
    torch.testing.assert_close(rms, stats(target, lengths, 'rms', pins, (4096, 16)),
                               rtol=0., atol=0., equal_nan=True)
    result['masked_rms'] = True
    return result


def readback(folder):
    import torch
    from exposure import Exposure
    from recovery import ARCHITECTURE
    folder = Path(folder)
    state = torch.load(folder/'checkpoint.pt', map_location='cpu', weights_only=True)
    n = state['step']
    weights, = folder.glob('weights_*.pt')
    assert weights.name == f'weights_{n:06d}.pt' and not list(folder.glob('*.tmp'))
    model = torch.load(weights, map_location='cpu', weights_only=True)['network']
    assert state['architecture'] == ARCHITECTURE and set(model) == set(state['network'])
    assert len(model) == 38 and sum(p.numel() for p in model.values()) == 110006
    assert all(torch.equal(p, state['network'][k]) and torch.isfinite(p).all() for k,p in model.items())
    for name in ('muon', 'adamw'):
        params = state['optimizers'][name]['state']
        assert params and all(torch.isfinite(v).all() for s in params.values() for v in s.values() if torch.is_tensor(v))
    history = [json.loads(line) for line in (folder/'train.jsonl').read_text().splitlines()]
    assert history == state['history'] and history[-1]['step'] == n
    assert all(math.isfinite(row['loss']) for row in history if row['loss'] is not None)
    assert any(row['loss'] is not None for row in history)
    assert len(state['pool']['episodes']) == Exposure.size
    assert state['pool']['exposure']['draws'] == [n*count for _,count in Exposure.groups]
    if n == state['config']['train']['steps']:
        assert all(math.isclose(history[-1][name], 1e-7, abs_tol=1e-12) for name in ('learning_rate','muon_rate'))
    return dict(steps=n, tensors=len(model), draws=history[-1]['exposure']['draws'],
                loss1=history[0]['loss'], loop=history[-1]['seconds'])


if __name__ == '__main__':
    import sys
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    print(json.dumps([readback(d) for d in sys.argv[1:]] if sys.argv[1:] else check_ops()))
