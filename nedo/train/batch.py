from recovery import history_push
from segments import stats
from packing import GraphPacker
from contextlib import contextmanager
from functools import lru_cache, partial
from ..nn.network import HISTORY
from dataclasses import dataclass
import math

import torch
from torch.autograd.function import once_differentiable
import warp as wp

from ..collision.body import BodyShape, allocate_contact_outputs, contact_point, query_components
from ..energy.kernels import EnergyTrajectory, trajectory_energy, trajectory_gradient, trajectory_total_energy
from ..energy.physical import EnergyTerms, set_trajectory_state
from ..nn.network import MeshGraph, forward_packed, packed_node_features
from ..solver.solver import StepResult
from ..state import BodyContact, ContactSnapshot, History
from ..warp_utils import from_torch, warp_stream


wp.set_module_options({"enable_backward": False, "fuse_fp": False})

_TOTAL_ENERGY_BINS = 256
_MAX_STATIC_BUCKETS = 16


@contextmanager
def capture(graph, pool=None):
    # The caller has already ordered the capture stream against the producer.
    graph.capture_begin(pool=pool)
    try:
        yield
    finally:
        graph.capture_end()


@dataclass
class EpisodeCache:
    """Transient per-frame Warp trajectory template and reusable per-step gradient cache."""

    trajectory_ct: object = None
    bins: int = 0
    pair_count: int = 0
    refs: object = None
    grad: torch.Tensor | None = None
    grad_key: tuple[float, float] | None = None
    pending_grad: tuple[tuple[float, float], torch.Tensor] | None = None

    def commit_gradient(self):
        if self.pending_grad is not None:
            self.grad_key, self.grad = self.pending_grad
            self.pending_grad = None

    def clear_gradient(self):
        self.grad = None
        self.grad_key = None
        self.pending_grad = None


@wp.kernel
def _physical_energy_batch(trajectories: wp.array[EnergyTrajectory]):
    row, index = wp.tid()
    t = trajectories[row]
    if index < t.count:
        trajectory_energy(index, t, True)


@wp.kernel
def _physical_gradient_batch(trajectories: wp.array[EnergyTrajectory]):
    row, index = wp.tid()
    t = trajectories[row]
    if index < t.count:
        trajectory_gradient(index, t)


@wp.kernel
def _physical_total_energy_batch(trajectories: wp.array[EnergyTrajectory]):
    row, index = wp.tid()
    t = trajectories[row]
    if index < t.count:
        trajectory_total_energy(index, t)


class _TotalEnergy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, candidate, total, summed_gradient, node_ids):
        ctx.save_for_backward(summed_gradient, node_ids)
        return total

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        summed_gradient, node_ids = ctx.saved_tensors
        return grad_output[node_ids, None] * summed_gradient, None, None, None


class _TrajectoryBatchBuffer:
    """Ring buffer of pinned host + device EnergyTrajectory arrays to avoid per-step alloc/ctypes churn."""

    def __init__(self, slots: int = 4):
        self._slots = slots
        self._cursor = 0
        self._capacity = 0
        self._device = None
        self._ring = []

    def _ensure(self, count: int, device: torch.device):
        if count <= self._capacity and device == self._device:
            return
        self._capacity = max(count, self._capacity * 2, 8)
        self._device = device
        c_type = EnergyTrajectory.ctype
        dev_str = str(device)
        self._ring = []
        for _ in range(self._slots):
            host = wp.empty(self._capacity, dtype=EnergyTrajectory, device="cpu", pinned=device.type == "cuda")
            dev = wp.empty(self._capacity, dtype=EnergyTrajectory, device=dev_str)
            buf = (c_type * self._capacity).from_address(host.ptr)
            self._ring.append((host, dev, buf))

    def upload(self, device: torch.device, ctype_list) -> wp.array:
        n = len(ctype_list)
        self._ensure(n, device)
        host, dev, buf = self._ring[self._cursor]
        self._cursor = (self._cursor + 1) % self._slots
        for i, ct in enumerate(ctype_list):
            buf[i] = ct
        wp.copy(dev, host, count=n)
        return dev


_TRAJECTORY_BUFFER = _TrajectoryBatchBuffer()


def _patch_vec3_1d(arr, ptr: int, n: int):
    arr.data = ptr
    arr.grad = 0
    arr.shape[0] = n
    arr.strides[0] = 12
    arr.ndim = 1


def _patch_f32_2d(arr, ptr: int, rows: int, cols: int):
    arr.data = ptr
    arr.grad = 0
    arr.shape[0] = rows
    arr.shape[1] = cols
    arr.strides[0] = cols * 4
    arr.strides[1] = 4
    arr.ndim = 2


def cache_episode_trajectory(episode):
    """Build and cache the static per-frame EnergyTrajectory ctypes template on an episode."""
    cache = getattr(episode, "_cache", None)
    if cache is None:
        return
    state = episode.state
    inertial = state.inertial.contiguous()
    current = state.positions.contiguous()
    trajectory = episode.solver.energy.build_trajectory(
        state.body_contact, state.collision_snapshot.contacts, 0.0, 0.0)
    trajectory.inertial = from_torch(inertial, dtype=wp.vec3)
    trajectory.current = from_torch(current, dtype=wp.vec3)
    cache.trajectory_ct = trajectory.__ctype__()
    cache.bins = episode.solver.energy.bins
    cache.pair_count = len(trajectory.vertices) + len(trajectory.first_edges)
    cache.refs = (state.body_contact, state.collision_snapshot, inertial, current)
    cache.clear_gradient()


@wp.kernel
def _closest_batch(candidate: wp.array2d[wp.vec3], current: wp.array2d[wp.vec3], next: wp.array2d[wp.vec3],
                   faces: wp.array2d[wp.int32], meshes: wp.array[wp.uint64],
                   points: wp.array2d[wp.vec3], motion: wp.array2d[wp.vec3], ids: wp.array2d[wp.int64],
                   bary: wp.array2d[wp.vec3], normals: wp.array2d[wp.vec3], clearance: wp.array2d[float]):
    row, i = wp.tid()
    p, d, face, weights, n, gap = contact_point(candidate[row, i], current[row], next[row], faces, meshes[row], 1.0e8)
    points[row, i] = p
    motion[row, i] = d
    ids[row, i] = face
    bary[row, i] = weights
    normals[row, i] = n
    clearance[row, i] = gap


@torch.no_grad()
def query_body_batch(queries, candidate, body_next, body_current):
    with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
        ids = [query.refit(body_next[row], update_bounds=False) for row, query in enumerate(queries)]
        meshes = torch.tensor(ids, dtype=torch.int64).to(candidate.device, non_blocking=True)
        tensors, outputs = allocate_contact_outputs(candidate)
        wp.launch(_closest_batch, candidate.shape[:2], inputs=[
            from_torch(candidate, dtype=wp.vec3), from_torch(body_current, dtype=wp.vec3),
            from_torch(body_next, dtype=wp.vec3), from_torch(queries[0].faces),
            from_torch(meshes, dtype=wp.uint64)], outputs=outputs)
        shape_count = len(queries[0].components)
        if shape_count == 1:
            return [BodyContact.single(*(tensor[row] for tensor in tensors)) for row in range(len(candidate))]
        shapes = wp.array([shape for query in queries for shape in query.shapes],
                          dtype=BodyShape, device=str(candidate.device))
        collisions = query_components(candidate, body_next, body_current, shapes, shape_count)
    return [BodyContact(*(tensor[row] for tensor in (*tensors, *collisions))) for row in range(len(candidate))]


def _submit_queries(detectors, positions, radius, capture):
    queries = [detector.get_query(x.float(), radius, detector.config.edge_eps, capture=capture)
               for detector, x in zip(detectors, positions)]
    summaries = torch.stack([query.run(x) for query, x in zip(queries, positions)])
    return queries, summaries


def _collect(detectors, queries, summaries):
    return [detector.collect_pairs(query, counts)
            for detector, query, counts in zip(detectors, queries, summaries.tolist(), strict=True)]


@torch.no_grad()
def detect_batch(detectors, positions, radius, *, capture=False):
    if not detectors:
        return []
    if len(set(detectors)) != len(detectors):
        return [detector.detect(x, radius, capture=False) for detector, x in zip(detectors, positions)]
    return _collect(detectors, *_submit_queries(detectors, positions, radius, capture))


@lru_cache(maxsize=64)
def frame_constants(device, dtype, parameters):
    dt = torch.tensor([t for t, _ in parameters], device=device, dtype=dtype)[:, None, None]
    damp = torch.tensor([math.exp(-r*t) if r else 1. for t, r in parameters],
                        device=device, dtype=dtype)[:, None, None]
    return dt, damp


class BatchedEnergy:
    def __init__(self, episodes, body_stiffness, cloth_stiffness):
        self.episodes = episodes
        self.sizes = [len(e.solver.model.rest) for e in episodes]
        self.bins = max(e.solver.energy.bins for e in episodes)
        self.body_stiffness = float(body_stiffness)
        self.cloth_stiffness = float(cloth_stiffness)
        self.ctypes = []
        self.counts = []
        for episode in episodes:
            cache = getattr(episode, "_cache", None)
            ct = None if cache is None else cache.trajectory_ct
            if ct is None:
                trajectory = episode.solver.energy.build_trajectory(
                    episode.state.body_contact, episode.state.collision_snapshot.contacts,
                    self.body_stiffness, self.cloth_stiffness if episode.cloth_contact else 0.0)
                ct = trajectory.__ctype__()
                bins = episode.solver.energy.bins
                pair_count = len(trajectory.vertices) + len(trajectory.first_edges)
            else:
                bins = cache.bins
                pair_count = cache.pair_count
            cloth_k = self.cloth_stiffness if episode.cloth_contact else 0.0
            count = max(bins, pair_count) if cloth_k else bins
            ct.body_k = self.body_stiffness
            ct.cloth_k = cloth_k
            ct.count = count
            self.ctypes.append(ct)
            self.counts.append(count)
        self.count = max(self.counts)
        self.accelerated = episodes[0].solver.network.accelerated

    def _launch(self, kernel, active, count, device):
        dev_arr = _TRAJECTORY_BUFFER.upload(device, active)
        if not self.accelerated:
            wp.launch(kernel, (len(active), count), inputs=[dev_arr])
            return
        # Extra lanes are masked by each trajectory's count. Warp grid-strides
        # over the full workload when the number of resident blocks is capped.
        # Share the compiled Warp module across both physical passes.
        block = 192
        alignment, waves = (512, 8) if kernel is _physical_gradient_batch else (128, 2)
        extent = ((count + alignment - 1) // alignment) * alignment
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        wp.launch(kernel, (len(active), extent), inputs=[dev_arr],
                  block_dim=block, max_blocks=sms * waves)

    def _patch_io(self, candidate, grad, inertial, current, *, rows=None, values=None):
        cand_ptr = candidate.data_ptr()
        grad_ptr = grad.data_ptr()
        in_ptr = None if inertial is None else inertial.data_ptr()
        cur_ptr = None if current is None else current.data_ptr()
        val_ptr = None if values is None else values.data_ptr()
        val_row_bytes = _TOTAL_ENERGY_BINS * 4
        selected_set = None if rows is None else set(rows)
        active = []
        max_count = 0
        offset = 0
        for row, (ct, size, count) in enumerate(zip(self.ctypes, self.sizes, self.counts)):
            if selected_set is None or row in selected_set:
                byte_off = offset * 12
                _patch_vec3_1d(ct.x, cand_ptr + byte_off, size)
                if in_ptr is not None:
                    _patch_vec3_1d(ct.inertial, in_ptr + byte_off, size)
                if cur_ptr is not None:
                    _patch_vec3_1d(ct.current, cur_ptr + byte_off, size)
                if val_ptr is not None:
                    _patch_f32_2d(ct.values, val_ptr + row * val_row_bytes, 1, _TOTAL_ENERGY_BINS)
                _patch_vec3_1d(ct.summed_gradient, grad_ptr + byte_off, size)
                active.append(ct)
                if count > max_count:
                    max_count = count
            offset += size
        return active, max_count

    @torch.no_grad()
    def gradient(self, candidate, inertial=None, current=None, rows=None, out=None):
        grad = torch.zeros_like(candidate) if out is None else out.zero_()
        active, max_count = self._patch_io(candidate, grad, inertial, current, rows=rows)
        if active:
            with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
                self._launch(_physical_gradient_batch, active, max_count, candidate.device)
        return grad

    @torch.no_grad()
    def total_and_gradient(self, candidate, inertial=None, current=None):
        values = candidate.new_zeros((len(self.sizes), _TOTAL_ENERGY_BINS))
        grad = torch.zeros_like(candidate)
        active, max_count = self._patch_io(candidate, grad, inertial, current, values=values)
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            self._launch(_physical_total_energy_batch, active, max_count, candidate.device)
        return values.sum(-1), grad

    def total_energy(self, candidate, node_ids, inertial=None, current=None):
        total, grad = self.total_and_gradient(candidate, inertial, current)
        return _TotalEnergy.apply(candidate, total, grad, node_ids), grad

    @torch.no_grad()
    def raw(self, candidate, inertial, current):
        values = candidate.new_zeros((len(self.sizes), 8, self.bins))
        gradients = candidate.new_zeros((8, len(candidate), 3))
        trajectories = [
            e.solver.energy.build_trajectory(
                e.state.body_contact, e.state.collision_snapshot.contacts,
                self.body_stiffness, self.cloth_stiffness if e.cloth_contact else 0.0)
            for e in self.episodes]
        offset = 0
        for row, (trajectory, size) in enumerate(zip(trajectories, self.sizes)):
            nodes = slice(offset, offset + size)
            set_trajectory_state(trajectory, candidate[nodes], inertial[nodes], current[nodes],
                                 values[row], gradients[:, nodes])
            offset += size
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            dev_arr = wp.array(trajectories, dtype=EnergyTrajectory, device=str(candidate.device))
            wp.launch(_physical_energy_batch, (len(self.sizes), self.count), inputs=[dev_arr])
        return values.sum(-1), gradients

    def terms(self, candidate, inertial, current, node_ids):
        values, gradients = self.raw(candidate, inertial, current)
        return EnergyTerms.apply(candidate, values, gradients, node_ids)


def join_graphs(graphs):
    neighbors = []
    rows = []
    vertices = 0
    edge_count = 0
    for graph in graphs:
        neighbors.append(graph.neighbors + vertices)
        rows.append(graph.row_ptr[:-1] + edge_count)
        vertices += len(graph.row_ptr) - 1
        edge_count += len(graph.neighbors)
    rows.append(graphs[-1].row_ptr.new_full((1,), edge_count))
    return MeshGraph(torch.cat(neighbors), torch.cat(rows))


def _valid_scales(log_scales: torch.Tensor) -> torch.Tensor:
    scales = log_scales.detach().exp()
    return (torch.isfinite(scales) & (scales >= torch.finfo(scales.dtype).tiny)).all(dim=(1, 2))


def _finite_proposals(proposal: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    return torch.segment_reduce(
        torch.isfinite(proposal).all(-1).float(), "min", lengths=lengths, unsafe=True).bool()


def _grads_finite_tensor(gradients) -> torch.Tensor:
    return torch.stack(torch._foreach_norm(gradients, float("inf"))).isfinite().all()


def _pack_episode_inputs(group, sizes, *, pins_already_set=False):
    states = [e.state for e in group]
    candidate = torch.cat([s.candidate for s in states]).detach()
    all_cached = all(
        (cache := getattr(e, "_cache", None)) is not None and cache.trajectory_ct is not None
        for e in group
    )
    inertial = None if all_cached else torch.cat([s.inertial for s in states]).detach()
    current = None if all_cached else torch.cat([s.positions for s in states]).detach()

    if pins_already_set:
        return states, candidate, inertial, current, None, None

    offset = 0
    pin_indices = []
    pin_targets = []
    for episode, size in zip(group, sizes):
        if episode.solver.has_pins:
            pin_indices.append(episode.solver.pin_indices + offset)
            pin_targets.append(episode.control.pin_targets)
        offset += size
    pins = torch.cat(pin_indices) if pin_indices else None
    targets = torch.cat(pin_targets) if pin_targets else None
    if pins is not None:
        candidate[pins] = targets
    return states, candidate, inertial, current, pins, targets


def _compute_gradients(group, sizes, energy, candidate, inertial, current, *, out=None):
    keys = [(energy.body_stiffness, energy.cloth_stiffness if e.cloth_contact else 0.0) for e in group]
    missing = []
    for row, (episode, key) in enumerate(zip(group, keys)):
        cache = getattr(episode, "_cache", None)
        if cache is None or cache.grad_key != key or cache.grad is None:
            missing.append(row)

    if not missing:
        cached = [e._cache.grad for e in group]
        grad = torch.cat(cached) if out is None else torch.cat(cached, out=out)
    elif len(missing) == len(group):
        grad = energy.gradient(candidate, inertial, current, out=out)
    else:
        grad = energy.gradient(candidate, inertial, current, rows=missing, out=out)
        missing_set = set(missing)
        offset = 0
        for row, (episode, size) in enumerate(zip(group, sizes)):
            if row not in missing_set:
                grad[offset:offset + size].copy_(episode._cache.grad)
            offset += size
    return grad, keys


def _stage_results(selected, group, sizes, proposal, raw_gradients, updates, log_scales, after, packed):
    positions = proposal.split(sizes)
    if packed is not None:
        n = len(proposal)
        gradients = history_push(raw_gradients, packed.last_gradient[:n]).unsqueeze(0).split(sizes, 1)
        changes = history_push(updates, packed.last_update[:n]).unsqueeze(0).split(sizes, 1)
    else:
        gradients = [history_push(g[None], e.state.history.last_gradient)
                     for g, e in zip(raw_gradients.split(sizes), group)]
        changes = [history_push(u[None], e.state.history.last_update)
                   for u, e in zip(updates.split(sizes), group)]
    return [
        (index, StepResult(positions[row], History(gradients[row], changes[row],
                                                   log_scales[row:row + 1]), after[row]))
        for row, index in enumerate(selected)
    ]


def _pending_gradients(group, sizes, keys, proposal_grad):
    for episode, key, grad in zip(group, keys, proposal_grad.split(sizes), strict=True):
        cache = getattr(episode, '_cache', None)
        if cache is not None:
            cache.pending_grad = (key, grad)


def _finalize_results(selected, group, sizes, keys, proposal, raw_gradients, updates,
                      log_scales, after, proposal_grad, packed=None):
    results = _stage_results(selected, group, sizes, proposal, raw_gradients, updates, log_scales, after, packed)
    _pending_gradients(group, sizes, keys, proposal_grad)
    return results


def _backprop_updates(updates, upstream):
    # Differentiate the linearized energy. Its gradient w.r.t. updates is
    # exactly upstream, without symbolic shape checks for a vector seed.
    assert updates.shape == upstream.shape and not upstream.requires_grad
    (updates * upstream).sum().backward()


class _StaticGraphBucket:
    """Bucketed static-shape compiled forward + backward CUDA Graphs for packed LearnedOptimizer."""

    def __init__(self, compiled, static_grads, batch_size: int, n_cap: int, e_cap: int,
                 device: torch.device, capture_stream, accelerated):
        self.batch_size = batch_size
        self.n_cap = n_cap
        self.e_cap = e_cap

        self.gradient = torch.zeros(n_cap, 3, device=device)
        self.last_gradient = torch.zeros(n_cap, 3 * HISTORY, device=device)
        self.last_update = torch.zeros(n_cap, 3 * HISTORY, device=device)
        self.log_scale = torch.zeros(batch_size + 1, 1, 3, device=device)
        self.pinned = torch.ones(n_cap, dtype=torch.bool, device=device)
        self.lengths = torch.ones(batch_size + 1, dtype=torch.int64, device=device)
        self.node_ids = torch.full((n_cap,), batch_size, dtype=torch.int64, device=device)
        self.neighbors = torch.zeros(e_cap, dtype=torch.int64, device=device)
        self.row_ptr = torch.zeros(n_cap + 1, dtype=torch.int64, device=device)
        self.upstream_grad = torch.zeros(n_cap, 3, device=device)
        self._seg_range = torch.arange(batch_size, device=device, dtype=torch.int64)
        self._pad_v = torch.arange(n_cap + 1, device=device, dtype=torch.int64)
        self._pad_e = torch.arange(e_cap, device=device, dtype=torch.int64)
        self._lens_host = torch.empty(batch_size + 1, dtype=torch.int64, pin_memory=True)
        self.packer = GraphPacker(batch_size,device) if accelerated else None

        # Valid non-empty dummy inputs for warmup/capture (sum(lengths) == n_cap, edges evenly distributed).
        self.lengths.fill_(1)
        self.lengths[batch_size] = n_cap - batch_size
        self.node_ids[:batch_size].copy_(self._seg_range)
        self.node_ids[batch_size:].fill_(batch_size)
        self.pinned[:batch_size].fill_(False)
        self.row_ptr.copy_((self._pad_v * e_cap) // n_cap)
        self.neighbors.copy_((self._pad_e * n_cap) // e_cap)

        capture_stream.wait_stream(torch.cuda.current_stream(device))
        override_fn = getattr(torch.autograd.graph, "set_override_stale_capture_stream", None)
        if override_fn is not None:
            override_fn(True)
        warn_fn = getattr(torch.autograd.graph, "set_warn_on_accumulate_grad_stream_mismatch", None)
        if warn_fn is not None:
            warn_fn(False)

        graph_pool = torch.cuda.graph_pool_handle()
        with torch.cuda.stream(capture_stream):
            for _ in range(1 if accelerated else 2):
                torch._foreach_zero_(static_grads)
                u, ls, rg = compiled(self.gradient, self.last_gradient, self.last_update, self.log_scale,
                                     self.pinned, self.lengths, self.node_ids, self.neighbors, self.row_ptr)
                _backprop_updates(u, self.upstream_grad)
            del u, ls, rg

            self.fwd_graph = torch.cuda.CUDAGraph()
            self.bwd_graph = torch.cuda.CUDAGraph()
            with capture(self.fwd_graph, graph_pool):
                self.updates, self.next_log_scale, self.raw_gradient = compiled(
                    self.gradient, self.last_gradient, self.last_update, self.log_scale,
                    self.pinned, self.lengths, self.node_ids, self.neighbors, self.row_ptr)
            with capture(self.bwd_graph, graph_pool):
                torch._foreach_zero_(static_grads)
                _backprop_updates(self.updates, self.upstream_grad)
                self.grad_ok = _grads_finite_tensor(static_grads)
            torch._foreach_zero_(static_grads)
        torch.cuda.current_stream(device).wait_stream(capture_stream)

    def pack_inputs(self, states, group, sizes, graphs, n_verts: int) -> torch.Tensor:
        batch_size = self.batch_size
        torch.cat([s.history.last_gradient[0] for s in states], out=self.last_gradient[:n_verts])
        torch.cat([s.history.last_update[0] for s in states], out=self.last_update[:n_verts])
        torch.cat([s.history.log_scale for s in states], out=self.log_scale[:batch_size])
        torch.cat([e.solver.model.pinned for e in group], out=self.pinned[:n_verts])
        if n_verts < self.n_cap:
            self.pinned[n_verts:].fill_(True)

        if self.packer is not None:
            self.packer.pack(graphs, sizes, self.row_ptr, self.neighbors, self.node_ids, self.lengths)
            return self.lengths[:batch_size]
        for row, size in enumerate(sizes):
            self._lens_host[row] = size
        self._lens_host[batch_size] = self.n_cap - n_verts
        self.lengths.copy_(self._lens_host, non_blocking=True)
        lengths = self.lengths[:batch_size]
        self.node_ids[:n_verts].copy_(torch.repeat_interleave(self._seg_range, lengths, output_size=n_verts))
        if n_verts < self.n_cap:
            self.node_ids[n_verts:].fill_(batch_size)

        v_off = 0
        e_off = 0
        for graph in graphs:
            nv = len(graph.row_ptr) - 1
            ne = len(graph.neighbors)
            torch.add(graph.neighbors, v_off, out=self.neighbors[e_off:e_off + ne])
            torch.add(graph.row_ptr[:-1], e_off, out=self.row_ptr[v_off:v_off + nv])
            v_off += nv
            e_off += ne
        n_pad = self.n_cap - v_off
        e_pad = self.e_cap - e_off
        if e_pad > 0:
            # Spread padded edges evenly across dummy vertices to avoid single-vertex hotspot/contention.
            self.neighbors[e_off:].copy_(v_off + (self._pad_e[:e_pad] * n_pad) // e_pad)
            self.row_ptr[v_off:].copy_(e_off + (self._pad_v[:n_pad + 1] * e_pad) // n_pad)
        else:
            self.row_ptr[v_off:].fill_(e_off)
        return lengths

    def backward(self, proposal_grad: torch.Tensor, n_verts: int, *, has_pins: bool):
        self.upstream_grad[:n_verts].copy_(proposal_grad)
        if has_pins:
            self.upstream_grad[:n_verts].masked_fill_(self.pinned[:n_verts, None], 0.0)
        if n_verts < self.n_cap:
            self.upstream_grad[n_verts:].zero_()
        self.bwd_graph.replay()


class TrainingBatch:
    def __init__(self, network):
        self.network = network
        self.parameters = tuple(p for p in network.parameters() if p.requires_grad)
        # The unbucketed path handles irregular batches, including rejected episodes.
        self.features = packed_node_features
        # Irregular subsets must recompute clean gradients. Avoid compiling fresh
        # kernels for every rare alignment or segment count on the recovery path.
        self.forward = partial(network.forward_packed, reference=True)
        self._compiled_combined = None
        self._buckets = {}
        self._capture_stream = None
        self._backward_stream = None
        self._prefetched = None
        self.checked = None
        self._static_grads = None

    def _ensure_static_grads(self):
        if self._static_grads is None:
            grads = []
            for p in self.parameters:
                if p.requires_grad:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    grads.append(p.grad)
            self._static_grads = grads
        else:
            for p, grad in zip(self.parameters, self._static_grads):
                if p.grad is not grad:
                    p.grad = grad
        return self._static_grads

    def _get_bucket(self, batch_size: int, n_verts: int, n_edges: int, device: torch.device,
                    symmetric=False, *, existing_only=False):
        if device.type != "cuda" or not self.network.training:
            return None
        # Ensure n_cap > n_verts strictly (>= 64 dummy vertices) and tie e_cap to 8 * n_cap.
        n_cap = max(4096, ((n_verts + 64 + 4095) // 4096) * 4096)
        e_cap = max(8 * n_cap, ((n_edges + 32767) // 32768) * 32768)
        key = (batch_size, n_cap, e_cap, symmetric)
        bucket = self._buckets.get(key)
        if existing_only or bucket is not None or len(self._buckets) >= _MAX_STATIC_BUCKETS:
            return bucket
        if self._capture_stream is None:
            self._capture_stream = torch.cuda.Stream(device=device)
        if self._compiled_combined is None:
            network = self.network

            def _combined(gradient, last_gradient, last_update, log_scale, pinned, lengths, node_ids,
                          neighbors, row_ptr, symmetric=False):
                history = History(last_gradient, last_update, log_scale)
                features, raw_grad = packed_node_features(
                    gradient=gradient, history=history, pinned=pinned, lengths=lengths, node_ids=node_ids,
                    accelerated=network.accelerated and network.training)
                updates, next_log_scale = forward_packed(
                    network, features, MeshGraph(neighbors, row_ptr, symmetric), log_scale, lengths, node_ids)
                return updates, next_log_scale, raw_grad

            self._compiled_combined = (_combined if network.accelerated else
                                       torch.compile(_combined, fullgraph=True, dynamic=True))
        forward = partial(self._compiled_combined, symmetric=True) if symmetric else self._compiled_combined
        bucket = _StaticGraphBucket(
            forward, self._ensure_static_grads(), batch_size, n_cap, e_cap,
            device, self._capture_stream, self.network.accelerated)
        self._buckets[key] = bucket
        return bucket

    def _prefetch(self, episodes, slots, completed, current, device):
        group = [episodes[i] for i in slots]
        sizes = [len(e.state.positions) for e in group]
        graphs = [e.solver.graph for e in group]
        n = sum(sizes)
        bucket = self._get_bucket(len(slots), n, sum(len(g.neighbors) for g in graphs), device,
                                  all(g.symmetric for g in graphs), existing_only=True)
        # Never write inputs still read by the active backward graph.
        if bucket is None or bucket is current:
            return None
        changes = dict(completed)
        states = [changes.get(i, e.state) for i, e in zip(slots, group)]
        lengths = bucket.pack_inputs(states, group, sizes, graphs, n)
        return slots, bucket, group, lengths

    def _dynamic_iterate_and_backward(self, episodes, selected, *, body_stiffness, cloth_stiffness,
                                      static_grads=None):
        if static_grads is not None:
            torch._foreach_zero_(static_grads)
        else:
            self.network.zero_grad(set_to_none=True)
        completed = self.iterate(episodes, selected,
                                 body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness)
        losses = torch.stack([r.energy for _, r in completed]) if completed else None
        if losses is not None:
            losses.sum().backward()
        grads = static_grads if static_grads is not None else [
            p.grad for p in self.network.parameters() if p.grad is not None
        ]
        finite = not grads or bool(_grads_finite_tensor(grads))
        return completed, (losses.detach() if losses is not None else None), finite

    def iterate_and_backward(self, episodes, selected, *, body_stiffness, cloth_stiffness,
                             preview_frames=None, exposure=None):
        """Overlap independent frame preparation with the network backward."""
        self.checked = None
        self.observation = None
        cached, self._prefetched = self._prefetched, None
        if not selected:
            return [], None, True

        group = [episodes[i] for i in selected]
        sizes = [len(e.state.positions) for e in group]
        n_verts = sum(sizes)
        graphs = [e.solver.graph for e in group]
        n_edges = sum(len(g.neighbors) for g in graphs)
        device = group[0].state.positions.device

        symmetric = self.network.accelerated and all(g.symmetric for g in graphs)
        bucket = self._get_bucket(len(selected), n_verts, n_edges, device, symmetric)
        if bucket is None:
            return self._dynamic_iterate_and_backward(
                episodes, selected, body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness)

        static_grads = self._ensure_static_grads()
        # prepare_batch installs targets at frame start; accepted proposals
        # preserve them until the frame ends. Never add a learned offset there.
        fast = self.network.accelerated
        states, candidate, inertial, current, pins, targets = _pack_episode_inputs(
            group, sizes, pins_already_set=fast)
        has_pins = any(e.solver.has_pins for e in group)
        energy = BatchedEnergy(group, body_stiffness, cloth_stiffness)
        _, keys = _compute_gradients(group, sizes, energy, candidate, inertial, current,
                                     out=bucket.gradient[:n_verts])
        if (cached is not None and cached[0] == selected and cached[1] is bucket
                and all(a is b for a, b in zip(cached[2], group))):
            lengths = cached[3]
        else:
            lengths = bucket.pack_inputs(states, group, sizes, graphs, n_verts)

        bucket.fwd_graph.replay()
        updates_slice = bucket.updates[:n_verts].detach()
        log_scales_slice = bucket.next_log_scale[:len(selected)].detach()
        proposal = candidate + updates_slice
        if fast and has_pins:
            proposal = torch.where(bucket.pinned[:n_verts, None], candidate, proposal)
        elif pins is not None:
            proposal[pins] = targets
        after, proposal_grad = energy.total_and_gradient(proposal, inertial, current)
        preview = preview_frames is not None and any(
            e.state.iteration + 1 == e.solver.config.iterations for e in group)
        if fast:
            if self._backward_stream is None:
                self._backward_stream = torch.cuda.Stream(device=device)
            main = torch.cuda.current_stream(device)
            self._backward_stream.wait_stream(main)
            with torch.cuda.stream(self._backward_stream):
                bucket.backward(proposal_grad, n_verts, has_pins=has_pins)
        else:
            bucket.backward(proposal_grad, n_verts, has_pins=has_pins)

        prefetched = None
        try:
            finite = (stats(proposal, lengths, 'finite', plan=(1024, 16)) if fast
                      else _finite_proposals(proposal, lengths))
            episode_ok = torch.isfinite(after) & finite & _valid_scales(log_scales_slice)
            # Only build detached results here. Defer mutation of episode caches
            # until the validity check, including the finite-subset fallback.
            updates_out = (proposal - candidate) if has_pins else updates_slice
            completed = _stage_results(
                selected, group, sizes, proposal, bucket.raw_gradient[:n_verts], updates_out,
                log_scales_slice.clone(), after, bucket if fast else None)
            if exposure is not None:
                staged = exposure.stage(group, completed, proposal_grad.split(sizes))
            if preview:
                flags, prepared = preview_frames(selected, proposal.split(sizes), episode_ok)
            elif fast and exposure is not None and preview_frames is not None:
                prefetched = self._prefetch(episodes, exposure.peek(), completed, bucket, device)
        finally:
            if fast:
                main.wait_stream(self._backward_stream)
        if preview:
            checks = flags + [bool(bucket.grad_ok)]
            if all(checks):
                self.checked = prepared
        else:
            checks = torch.cat((episode_ok, bucket.grad_ok.reshape(1))).tolist()
            if preview_frames is not None and all(checks):
                self.checked = {}, {}, {}
        if not all(checks[:-1]):
            # Rare NaN fallback: re-run only the finite subset cleanly without poisoning grads.
            valid_selected = [idx for idx, ok in zip(selected, checks[:-1]) if ok]
            return self._dynamic_iterate_and_backward(
                episodes, valid_selected, body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness,
                static_grads=static_grads)

        if checks[-1]:
            self._prefetched = prefetched
            _pending_gradients(group, sizes, keys, proposal_grad)
            if exposure is not None:
                self.observation = staged
        return completed, after.detach(), bool(checks[-1])

    def iterate(self, episodes, selected, *, body_stiffness, cloth_stiffness):
        if not selected:
            return []

        group = [episodes[i] for i in selected]
        sizes = [len(e.state.positions) for e in group]
        states, candidate, inertial, current, pins, targets = _pack_episode_inputs(group, sizes)
        pinned = torch.cat([e.solver.model.pinned for e in group])

        energy = BatchedEnergy(group, body_stiffness, cloth_stiffness)
        gradient, keys = _compute_gradients(group, sizes, energy, candidate, inertial, current)
        graph = join_graphs([e.solver.graph for e in group])
        lengths = torch.tensor(sizes).to(candidate.device, non_blocking=True)
        node_ids = torch.repeat_interleave(
            torch.arange(len(sizes), device=candidate.device), lengths, output_size=len(candidate))
        history = History(torch.cat([s.history.last_gradient[0] for s in states]),
                          torch.cat([s.history.last_update[0] for s in states]),
                          torch.cat([s.history.log_scale for s in states]))

        features, raw_gradient = self.features(
            gradient=gradient, history=history, pinned=pinned,
            lengths=lengths, node_ids=node_ids)
        updates, log_scales = self.forward(features, graph, history.log_scale, lengths, node_ids)
        proposal = candidate + updates
        if pins is not None:
            proposal[pins] = targets

        after, proposal_grad = energy.total_energy(proposal, node_ids, inertial, current)
        episode_ok = torch.isfinite(after) & _finite_proposals(proposal, lengths) & _valid_scales(log_scales)
        flags = episode_ok.cpu().tolist()
        if not all(flags):
            # Re-run only the finite subset as a clean batch; zeroing weights does not isolate NaN grads.
            valid_selected = [index for index, ok in zip(selected, flags) if ok]
            return self.iterate(episodes, valid_selected,
                                body_stiffness=body_stiffness, cloth_stiffness=cloth_stiffness)

        return _finalize_results(
            selected, group, sizes, keys, proposal, raw_gradient, proposal - candidate,
            log_scales, after, proposal_grad)


@torch.no_grad()
def prepare_batch(episodes):
    groups = {}
    for episode in episodes:
        query = episode.solver.body_query
        topology = query.topology if query is not None else None
        groups.setdefault((episode.sequence.garment, episode.solver.has_pins, topology,
                           len(episode.control.body_next)), []).append(episode)
    for group in groups.values():
        solver = group[0].solver
        positions = torch.stack([e.state.positions for e in group])
        velocity = torch.stack([e.state.velocity for e in group])
        params = tuple((e.solver.model.config.dt, e.solver.model.config.damping_rate) for e in group)
        timesteps, damping = frame_constants(positions.device, positions.dtype, params)
        inertial = positions + timesteps * damping * velocity
        mode = solver.config.initialization
        if mode != 'inertial':
            gravity_step = positions.new_tensor([
                e.solver.model.config.gravity * (e.solver.model.config.dt ** 2) for e in group
            ])[:, None]
        if mode == "inertial" or not bool((gravity_step != 0).any()):
            target = inertial
        elif mode == "gravity":
            target = inertial.clone()
            target[..., 1] -= gravity_step
        else:
            prev_vel = torch.stack([
                e.state.velocity if e.state.previous_velocity is None else e.state.previous_velocity
                for e in group
            ])
            dy = torch.minimum(((prev_vel[..., 1] - velocity[..., 1]) * timesteps[..., 0]).clamp_min(0.0), gravity_step)
            target = inertial.clone()
            target[..., 1] -= dy
        if solver.has_pins:
            pin_targets = torch.stack([e.control.pin_targets for e in group])
            inertial[:, solver.pin_indices] = pin_targets
            if target is not inertial:
                target[:, solver.pin_indices] = pin_targets

        reference = target.clone()
        detectors = [e.solver.detector for e in group]
        deferred = solver.network.accelerated and reference.is_cuda and len(set(detectors)) == len(group)
        if deferred:
            queries, counts = _submit_queries(detectors, reference, solver.config.query_radius, True)
            host = torch.empty_like(counts, device='cpu', pin_memory=True)
            host.copy_(counts, non_blocking=True)
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(reference.device))
        if solver.body_query is None:
            contacts = [None] * len(group)
        else:
            contacts = query_body_batch([e.solver.body_query for e in group], positions,
                                        torch.stack([e.control.body_next for e in group]),
                                        torch.stack([e.control.body_current for e in group]))
        if deferred:
            ready.synchronize()
            pairs = _collect(detectors, queries, host)
        else:
            pairs = detect_batch(detectors, reference, solver.config.query_radius)
        for row, episode in enumerate(group):
            state = episode.state
            state.body_contact = contacts[row]
            state.inertial = inertial[row]
            state.candidate = target[row]
            state.collision_snapshot = ContactSnapshot(reference[row], pairs[row])
            state.iteration = 0
            if state.history is None:
                state.history = solver.network.initial_history(state.positions[None])
            cache_episode_trajectory(episode)
