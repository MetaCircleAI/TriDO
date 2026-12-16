from collections import Counter
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
import hashlib
import math

import torch

from ..model import Material, ModelBuilder
from ..collision.body import BodyContactQuery, BodyTopology, _components
from ..solver.solver import Solver
from ..state import Control, History, State
from .batch import EpisodeCache, cache_episode_trajectory, prepare_batch, frame_constants, capture
from .dataset import GarmentDataset, Sequence
from .static_cache import cached


def horizons(config, step: int) -> list[int]:
    if config.horizon_unlock_steps == 0:
        return config.horizons
    count = min(1 + step // config.horizon_unlock_steps, len(config.horizons))
    return config.horizons[max(0, count - config.horizon_max_active):count]


def control_at(sequence: Sequence, frame: int, device) -> Control:
    pins = sequence.pins_at(frame + 1)
    return Control(sequence.body_at(frame).to(device), sequence.body_at(frame + 1).to(device),
                   None if pins is None else pins.to(device))


def cpu_fields(instance, *, omit=()):
    result = {}
    for item in fields(instance):
        if item.name in omit:
            continue
        value = getattr(instance, item.name)
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()
        elif is_dataclass(value):
            value = cpu_fields(value)
        result[item.name] = value
    return result


@dataclass
class Episode:
    sequence: Sequence
    solver: Solver
    state: State
    control: Control
    cloth_contact: bool
    _cache: EpisodeCache = field(default_factory=EpisodeCache, repr=False)

    def checkpoint(self):
        return {
            "sequence": cpu_fields(self.sequence),
            "state": cpu_fields(self.state, omit=("body_contact", "collision_snapshot")),
            "material": asdict(self.solver.model.material),
            "cloth_contact": self.cloth_contact,
            "iterations": self.solver.config.iterations,
        }


def _edge_status(model, positions, ratio, limit):
    fraction = (model.edge_ratios(positions) > ratio).float().mean(-1)
    return torch.where(fraction > limit, 2, (fraction > 0).long())


class EdgeChecks:
    """Reuse immutable mesh topology, never a previous frame's status."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.entries = {}

    def __call__(self, model, positions, ratio, limit):
        main = torch.cuda.current_stream(positions.device)
        key = (model.edges, model.rest_edge_length, positions.shape, positions.dtype, main, ratio, limit)
        if key not in self.entries:
            if len(self.entries) >= self.capacity:
                return _edge_status(model, positions, ratio, limit)
            static = positions.contiguous().clone()
            side = torch.cuda.Stream(device=positions.device)
            side.wait_stream(main)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(side):
                _edge_status(model, static, ratio, limit)
                with capture(graph):
                    result = _edge_status(model, static, ratio, limit)
            main.wait_stream(side)
            self.entries[key] = graph, static, result
        graph, static, result = self.entries[key]
        static.copy_(positions)
        graph.replay()
        return result.clone()


class IdleDetectors:
    """Keep recent inactive detectors, evicting excess copies before unique meshes."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.entries = []

    def exchange(self, key, returned=None):
        if returned is not None:
            self.entries.append(returned)
        for i in range(len(self.entries) - 1, -1, -1):
            if self.entries[i][0] == key:
                return self.entries.pop(i)[1]
        if len(self.entries) > self.capacity:
            counts = Counter(k for k, _ in self.entries)
            victim = max(counts, key=counts.get)
            self.entries.pop(next(i for i, (k, _) in enumerate(self.entries) if k == victim))
        return None


class EpisodePool:
    def __init__(self, config, network, device, generator, *, saved=None, step=0, static=None):
        self.config = config
        self.network = network
        self.device = device
        self.generator = generator
        self.static = static
        if config.data.sequence_root:
            from .clips import ClipDataset
            frames = 1 + math.ceil(max(config.train.horizons) / min(config.train.dt_subdivisions))
            self.dataset = ClipDataset(config.data.sequence_root, device, max_frames=frames)
        else:
            self.dataset = GarmentDataset(config.data, device=device, static=static, accelerated=network.accelerated)
        self._edge_checks = EdgeChecks(len(self.dataset.names))
        from exposure import Exposure
        self.exposure = Exposure(config.seed, saved)
        self.episodes = []
        self.resets = 0
        self._builder_cache = {}
        self._body_topologies = {}
        self._graph_cache = {}
        self._pin_cache = {}
        self._detector_pool = IdleDetectors(2 * config.train.pool_size)
        self._pending = []
        if saved is None:
            for _ in range(config.train.pool_size):
                self.episodes.append(self.new_episode(step))
        else:
            self.resets = saved["resets"]
            self.dataset.queue = list(saved["motion_queue"])
            for record in saved["episodes"]:
                sequence = Sequence(**record["sequence"])
                state = {name: value.to(device) if isinstance(value, torch.Tensor) else value
                         for name, value in record["state"].items()}
                if state["history"] is not None:
                    state["history"] = History(**{k: v.to(device) for k, v in state["history"].items()})
                self.episodes.append(self.build_episode(sequence, Material(**record["material"]),
                                                        record["cloth_contact"], State(**state),
                                                        iterations=record["iterations"]))

        self.prepare_pending()

    def prepare_pending(self):
        prepare_batch(self._pending)
        self._pending.clear()

    def _body_topology(self, faces):
        # Dataset face tensors are immutable and shared across sequences.
        # Check actual triangle order once per new tensor, including resume.
        if faces not in self._body_topologies:
            triangles = faces.to(device='cpu', dtype=torch.int32).contiguous()
            digest = hashlib.sha256(triangles.numpy().tobytes()).hexdigest()
            topology = next((t for key,t in self._body_topologies.values() if key == digest), None)
            if topology is None:
                parts = cached(self.static, 'body-' + digest, lambda: _components(triangles))
                topology = BodyTopology(faces.to(self.device), [p.to(self.device) for p in parts])
            self._body_topologies[faces] = digest, topology
        return self._body_topologies[faces][1]

    def build_episode(self, sequence, material, cloth_contact, state=None, *, iterations=None, replacing=None):
        key = (sequence.garment, sequence.pin_frames is not None)
        builder = self._builder_cache.get(key)
        if builder is None:
            builder = ModelBuilder(sequence.rest.to(self.device), sequence.faces.to(self.device),
                                   pinned=sequence.pin_mask.to(self.device))
            if self.static is not None:
                idx = self.dataset.names.index(sequence.garment)
                def build():
                    builder.build(filter_rings=self.config.solver.filter_rings)
                    return builder._geometry, builder._filters
                builder._geometry, builder._filters = cached(
                    self.static, f'mesh-{idx}-{int(key[1])}', build, device=self.device)
            self._builder_cache[key] = builder
        model = builder.build(material, replace(self.config.physics, dt=sequence.dt),
                              filter_rings=self.config.solver.filter_rings)
        if iterations is None:
            solver_config = self.config.solver
        else:
            solver_config = replace(self.config.solver, iterations=iterations)

        topology = self._body_topology(sequence.body_faces) if len(sequence.body_faces) else None
        body_query = None
        returned = None
        if replacing is not None:
            old_key = (replacing.sequence.garment, replacing.sequence.pin_frames is not None)
            returned = old_key, replacing.solver.detector
            old_bq = replacing.solver.body_query
            if old_bq is not None and old_bq.topology is topology:
                old_bq.reset_mesh()
                body_query = old_bq
        if body_query is None and topology is not None:
            body_query = BodyContactQuery(topology)
        detector = self._detector_pool.exchange(key, returned)
        cached_graph = self._graph_cache.get(key)
        cached_pins = self._pin_cache.get(key)
        solver = Solver(model, self.network, sequence.body_faces.to(self.device),
                        config=solver_config, body_query=body_query,
                        detector=detector, graph=cached_graph, pin_indices=cached_pins)
        if cached_graph is None:
            self._graph_cache[key] = solver.graph
        if cached_pins is None:
            self._pin_cache[key] = solver.pin_indices
        if state is None:
            positions = sequence.initial_positions.to(self.device)
            velocity = sequence.initial_velocities
            state = State(positions, torch.zeros_like(positions) if velocity is None else velocity.to(self.device))
        control = control_at(sequence, state.frame, self.device)
        episode = Episode(sequence, solver, state, control, cloth_contact)
        if state.candidate is None:
            self._pending.append(episode)
        else:
            state.body_contact = (solver.body_query.query(state.positions, control.body_next, control.body_current)
                                  if solver.body_query is not None else None)
            state.collision_snapshot = solver.detect(state.inertial)
            cache_episode_trajectory(episode)
        return episode

    def new_episode(self, step, replacing=None):
        config = self.config.train
        available = horizons(config, step)
        counts = {h: sum(e.sequence.num_steps == h for e in self.episodes if e is not replacing)
                  for h in available}
        available = [h for h in available if counts[h] < config.horizon_caps.get(h, config.pool_size)]
        if not available:
            raise ValueError("no unlocked episode horizon has room for another slot")
        horizon = available[int(torch.randint(len(available), (), generator=self.generator))]
        subdivisions = config.dt_subdivisions
        slot = len(self.episodes) if replacing is None else next(i for i,e in enumerate(self.episodes) if e is replacing)
        replay = self.exposure.choose(slot)
        sequence = self.dataset.sample(self.generator, replay=replay, steps=horizon,
            factor=subdivisions[int(torch.randint(len(subdivisions), (), generator=self.generator))])

        values = {}
        for name, (low, high) in config.material_ranges.items():
            fraction = float(torch.rand((), generator=self.generator))
            if name == "edge_ke":
                values[name] = math.exp(math.log(low) + fraction * math.log(high / low))
            else:
                values[name] = low + fraction * (high - low)
        contact = float(torch.rand((), generator=self.generator)) < config.cloth_contact_prob
        iterations = self.config.solver.iterations
        if config.iteration_budgets is not None:
            budgets = config.iteration_budgets
            iterations = budgets[int(torch.randint(len(budgets), (), generator=self.generator))]
        if replay is not None:
            values, iterations = replay['materials'], replay['iterations']
        self.exposure.remember(self.dataset.descriptor, values, iterations)
        return self.build_episode(sequence, replace(self.config.material, **values), contact,
                                  iterations=iterations, replacing=replacing)

    def reset(self, index, step):
        self.episodes[index] = self.new_episode(step, self.episodes[index])
        self.resets += 1

    @torch.no_grad()
    def frame_checks(self, selected, proposed):
        """Read-only: no episode or replay mutations before gradient validation."""
        groups = {}
        for index, position in zip(selected, proposed, strict=True):
            episode = self.episodes[index]
            if episode.state.iteration + 1 == episode.solver.config.iterations:
                groups.setdefault(episode.sequence.garment, []).append((index, position))

        velocities = {}
        checks = []
        checked_indices = []
        for items in groups.values():
            indices, points = zip(*items)
            model = self.episodes[indices[0]].solver.model
            ratio = self.config.train.max_edge_ratio
            limit = self.config.train.max_bad_edge_fraction
            if self.network.accelerated and len(indices) == 1 and points[0].is_cuda:
                positions = points[0].unsqueeze(0)
                previous = self.episodes[indices[0]].state.positions.unsqueeze(0)
                checks.append(self._edge_checks(model, positions, ratio, limit))
            else:
                positions = torch.stack(points)
                previous = torch.stack([self.episodes[i].state.positions for i in indices])
                stretched_edges = model.edge_ratios(positions) > ratio
                failed = stretched_edges.float().mean(-1) > limit
                stretched = stretched_edges.any(-1)
                checks.append(failed.long()*2 + (stretched & ~failed).long())
            checked_indices.extend(indices)
            params = tuple((self.episodes[i].solver.model.config.dt,
                            self.episodes[i].solver.model.config.damping_rate) for i in indices)
            dt, _ = frame_constants(positions.device, positions.dtype, params)
            velocity = (positions - previous) / dt
            velocities.update(zip(indices, velocity))
        return checked_indices, checks, velocities

    @torch.no_grad()
    def preview_frames(self, selected, proposed, episode_ok):
        indices, status, velocities = self.frame_checks(selected, proposed)
        values = torch.cat([episode_ok.long(), *status]).tolist()
        flags = list(map(bool, values[:len(selected)]))
        if not all(flags):
            return flags, None
        bad = dict(zip(indices, values[len(selected):], strict=True))
        prepared = {}
        for index, position in zip(selected, proposed, strict=True):
            if index not in bad or bad[index] == 2:
                continue
            episode = self.episodes[index]
            if episode.state.frame + 1 >= episode.sequence.num_steps:
                continue
            state = replace(episode.state, candidate=position.detach())
            episode.solver.finish(state, velocity=velocities[index])
            control = control_at(episode.sequence, state.frame, self.device)
            prepared[index] = replace(episode, state=state, control=control, _cache=EpisodeCache())
        # Refit solver scratch only after validating the whole batch. A rejected
        # gradient resets all selected episodes, so these queries are never reused.
        prepare_batch(prepared.values())
        return flags, (bad, velocities, prepared)

    @torch.no_grad()
    def accept_many(self, completed, step, checked=None):
        if checked is None:
            prepared = {}
            indices, checks, velocities = self.frame_checks(
                [i for i,_ in completed], [result.positions for _,result in completed])
            bad = dict(zip(indices, torch.cat(checks).tolist())) if checks else {}
        else:
            bad, velocities, prepared = checked
        ready = []
        for index, result in completed:
            episode = self.episodes[index]
            episode.solver.accept(episode.state, result)
            if episode.state.iteration == episode.solver.config.iterations:
                episode._cache.clear_gradient()
                ready.append(index)
            else:
                episode._cache.commit_gradient()

        for index in ready:
            episode = self.episodes[index]
            state = episode.state
            if bad[index] == 1:
                self.exposure.record(index, .95)
            if bad[index] == 2:
                self.exposure.record(index, 1., True)
                self.reset(index, step)
                continue
            if index in prepared:
                next_episode = prepared[index]
                next_episode.state.history = state.history
                self.episodes[index] = next_episode
                continue
            episode.solver.finish(state, velocity=velocities[index])
            if state.frame == episode.sequence.num_steps:
                self.reset(index, step)
            else:
                episode.control = control_at(episode.sequence, state.frame, self.device)
                self._pending.append(episode)

    def checkpoint(self):
        return {
            "exposure": self.exposure.checkpoint(),
            "resets": self.resets,
            "motion_queue": list(self.dataset.queue),
            "episodes": [episode.checkpoint() for episode in self.episodes],
        }
