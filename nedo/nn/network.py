import attention
from affine import linear as project
import neighborhood
import pooling
from swiglu import gated
from masked_rms import masked_rms
from row_norm import normalize, normalize_views, PooledNorm
from features import views as clipped_views
from parallel_norm import normalize_xyz
from recovery import history_push
HISTORY = 10
from dataclasses import dataclass
import math

import torch
from torch import nn

from ..state import History

MIN_LOG_SCALE = -20.0

def gate(rms):
    # The 5k model uses unit gain on updates. The SwiGLU block is unchanged.
    return torch.ones_like(rms)


def soft_clip(value: torch.Tensor) -> torch.Tensor:
    return 10.0 * torch.tanh(value / 10.0)


def free_rms(value: torch.Tensor, pinned: torch.Tensor) -> torch.Tensor:
    peak = value.abs().amax(dim=(1, 2), keepdim=True)
    scaled = value / torch.where(peak > 0, peak, torch.ones_like(peak))
    count = ((~pinned).sum() * value.shape[-1]).clamp_min(1)
    mean_square = scaled.square().sum(dim=(1, 2), keepdim=True) / count
    tiny = torch.finfo(value.dtype).tiny
    return (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)


def feature_channels(raw_gradient, history, mask, gradient_rms, update_scale):
    return torch.cat((
        soft_clip(raw_gradient / gradient_rms),
        soft_clip(history.last_gradient.masked_fill(mask, 0) / gradient_rms),
        soft_clip(history.last_update.masked_fill(mask, 0) / update_scale.repeat(*([1] * (update_scale.ndim - 1)), HISTORY)),
    ), dim=-1)


def node_features(
    *, gradient: torch.Tensor, history: History, pinned: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = pinned[None, :, None]
    raw_gradient = gradient.detach().masked_fill(mask, 0)
    gradient_rms = free_rms(raw_gradient, pinned)
    tiny = torch.finfo(history.last_update.dtype).tiny
    update_scale = history.log_scale.exp().clamp_min(tiny)
    return (feature_channels(raw_gradient, history, mask, gradient_rms, update_scale), gate(gradient_rms)), raw_gradient


def packed_node_features(*, gradient, history, pinned, lengths, node_ids, accelerated=False):
    if accelerated and gradient.is_cuda:
        raw_gradient, rms = masked_rms(gradient.detach(), lengths, pinned)
        scale = history.log_scale.exp().clamp_min(torch.finfo(raw_gradient.dtype).tiny).squeeze(1)
        channels = clipped_views(raw_gradient, history, pinned, node_ids, rms, scale)
        return (channels, gate(rms)[node_ids, None]), raw_gradient
    mask = pinned[:, None]
    raw_gradient = gradient.detach().masked_fill(mask, 0)
    tiny = torch.finfo(raw_gradient.dtype).tiny
    peak = torch.segment_reduce(raw_gradient.abs().amax(-1), "max", lengths=lengths, unsafe=True)
    scaled = raw_gradient / torch.where(peak > 0, peak, 1.0)[node_ids, None]
    free_count = torch.segment_reduce((~pinned).to(raw_gradient.dtype), "sum", lengths=lengths, unsafe=True)
    count = (free_count * 3).clamp_min(1)
    mean_square = torch.segment_reduce(scaled.square().sum(-1), "sum", lengths=lengths, unsafe=True) / count
    rms = (peak * mean_square.clamp_min(tiny).sqrt()).clamp_min(tiny)
    gradient_rms = rms[node_ids, None]
    update_scale = history.log_scale.exp().clamp_min(tiny).squeeze(1)[node_ids]
    return (feature_channels(raw_gradient, history, mask, gradient_rms, update_scale), gate(rms)[node_ids, None]), raw_gradient


@dataclass(frozen=True)
class MeshGraph:
    neighbors: torch.Tensor
    row_ptr: torch.Tensor
    symmetric: bool = False

    @classmethod
    def undirected(cls, edges, vertices):
        loops = torch.arange(vertices, device=edges.device).expand(2, -1)
        graph = cls.build(torch.cat((edges, edges.flip(0), loops), dim=1), vertices)
        return cls(graph.neighbors, graph.row_ptr, True)

    @classmethod
    def build(cls, edges: torch.Tensor, vertices: int) -> "MeshGraph":
        sources, destinations = edges
        neighbors = sources[destinations.argsort(stable=True)]
        counts = torch.bincount(destinations, minlength=vertices)
        row_ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        return cls(neighbors, row_ptr)

    def neighbor_mean(self, values):
        mean = torch.nn.functional.embedding_bag(
            self.neighbors, values.flatten(1).float(), self.row_ptr,
            mode="mean", include_last_offset=True)
        return mean.to(values.dtype).reshape_as(values)


class NormalizeBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value: torch.Tensor) -> torch.Tensor:
        return value

    @staticmethod
    def backward(ctx, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        dims = tuple(range(1, gradient.ndim))
        peak = gradient.abs().amax(dim=dims, keepdim=True)
        scaled = gradient / torch.where(peak > 0, peak, torch.ones_like(peak))
        norm = scaled.square().sum(dim=dims, keepdim=True).sqrt()
        return (scaled / torch.where(norm > 0, norm, torch.ones_like(norm)),)


class NormalizePackedBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, lengths, node_ids, accelerated):
        ctx.fast = accelerated and value.is_cuda and value.dtype == torch.float32
        ctx.save_for_backward(lengths, node_ids)
        return value

    @staticmethod
    def backward(ctx, gradient):
        lengths, node_ids = ctx.saved_tensors
        if ctx.fast:
            return normalize_xyz(gradient, lengths), None, None, None
        peak = torch.segment_reduce(gradient.abs().amax(-1), "max", lengths=lengths, unsafe=True)
        scaled = gradient / torch.where(peak > 0, peak, 1.0)[node_ids, None]
        norm = torch.segment_reduce(scaled.square().sum(-1), "sum", lengths=lengths, unsafe=True).sqrt()
        return scaled / torch.where(norm > 0, norm, 1.0)[node_ids, None], None, None, None


class Stem(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(channels, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, x, accelerated=False):
        first, activation, second = self.net
        return project(second, activation(project(first, x, accelerated)), accelerated)


class ViewFusion(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)

    def forward(self, views, accelerated):
        features = normalize_views(self.norm, views, accelerated)
        projections = project(self.qkv, features, accelerated)
        mix = attention.fused if accelerated else attention.reference
        return views[0] + project(self.output, mix(projections), accelerated)


class FusionUnit(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fusion = ViewFusion(width)

    def forward(self, views, accelerated):
        return self.fusion(views, accelerated)


class MeanUnit(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.net = nn.Linear(width, width)

    def forward(self, x, graph, accelerated):
        normalized = normalize(self.norm, x, accelerated)
        mean = (neighborhood.mean(normalized, graph.row_ptr, graph.neighbors, graph.symmetric, for_projection=True)
                if accelerated and normalized.shape[0] == graph.row_ptr.shape[0] - 1
                else graph.neighbor_mean(normalized))
        return x + project(self.net, mean, accelerated)


class GatedMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, 4 * width)
        self.net = nn.Linear(2 * width, width)

    def forward(self, x, accelerated=False):
        pair = project(self.up, normalize(self.norm, x, accelerated, for_projection=True), accelerated)
        return x + project(self.net, gated(pair, accelerated), accelerated)


class LearnedOptimizer(nn.Module):
    """Graph neural optimizer predicting per-vertex updates and adaptive log step scales."""

    def __init__(self, width: int = 80, depth: int = 1, initial_scale: float = 1e-4, accelerated=False):
        super().__init__()
        if (width, depth) != (80, 1):
            raise ValueError('This TriDO checkpoint family uses width 80 and depth 1')
        self.accelerated = accelerated
        self.width = width
        self.depth = depth
        self.initial_scale = initial_scale
        # Reproduce the original k=3 initialization before extending both histories.
        self.units = nn.ModuleList([Stem(3, width), Stem(9, width), Stem(9, width),
                                    FusionUnit(width), MeanUnit(width), GatedMLP(width)])
        self.output_norm = nn.LayerNorm(width)
        self.direction_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        self.scale_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        nn.init.zeros_(self.direction_head[-1].weight)
        nn.init.zeros_(self.direction_head[-1].bias)
        nn.init.zeros_(self.scale_head[-1].weight)
        nn.init.constant_(self.scale_head[-1].bias, math.log(3.0))
        self.units[1] = Stem(3 * HISTORY, width)
        self.units[2] = Stem(3 * HISTORY, width)

    def forward(
        self, *, gradient: torch.Tensor, history: History,
        pinned: torch.Tensor, graph: MeshGraph,
    ) -> tuple[torch.Tensor, History]:
        batch, vertices, _ = gradient.shape
        (features, factor), raw_gradient = node_features(gradient=gradient, history=history, pinned=pinned)
        hidden, direction = self.encode(features.flatten(0, 1), graph)
        hidden = hidden.reshape(batch, vertices, *hidden.shape[1:])
        direction = NormalizeBackward.apply(direction.reshape(batch, vertices, 3))
        controller = self.scale_controller(hidden.mean(dim=1, keepdim=True))
        log_scale = (history.log_scale + NormalizeBackward.apply(controller).to(history.log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        update = log_scale.exp() * direction * factor
        return update, History(history_push(raw_gradient, history.last_gradient),
                               history_push(update, history.last_update), log_scale)

    def forward_packed(self, features, graph, previous_log_scale, lengths, node_ids, *, reference=False):
        features, factor = features
        fast = self.accelerated and lengths.is_cuda and not reference
        fused = self.training and fast and self.output_norm.weight.dtype == torch.float32
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.training, cache_enabled=False):
            hidden, direction = self.encode(features, graph, pool=(lengths, node_ids) if fused else None,
                                            reference=reference)
        hidden, direction = hidden.float(), direction.float()
        direction = NormalizePackedBackward.apply(direction, lengths, node_ids, fast)
        if fused:
            pooled = hidden
        elif fast:
            pooled = pooling.episode_sum(hidden, lengths, node_ids)
        else:
            pooled = hidden.new_zeros(lengths.shape[0], hidden.shape[1]).index_add(0, node_ids, hidden)
        pooled = pooled / lengths.clamp_min(1)[:, None]
        controller = NormalizeBackward.apply(self.scale_controller(pooled[:, None]))
        log_scale = (previous_log_scale + controller.to(previous_log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        scales = log_scale.exp().squeeze(1)
        expanded = (pooling.BroadcastScale.apply(scales, lengths, node_ids)
                    if fast else scales[node_ids])
        return expanded * direction * factor, log_scale

    def encode(self, features, graph: MeshGraph, *, pool=None, reference=False) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(features, tuple):
            channels = features
            if not torch.is_autocast_enabled('cuda'):
                channels = tuple(x.to(self.output_norm.weight.dtype) for x in channels)
        else:
            channels = features.to(self.output_norm.weight.dtype).split((3, 3 * HISTORY, 3 * HISTORY), -1)
        fast = self.accelerated and not reference and channels[0].is_cuda
        views = [self.units[i](x, fast) for i, x in enumerate(channels)]
        hidden = self.units[3](views, fast)
        hidden = self.units[5](self.units[4](hidden, graph, fast), fast)
        if pool is None:
            normalized = output = normalize(self.output_norm, hidden, fast)
        else:
            layer = self.output_norm
            normalized, output = PooledNorm.apply(hidden, layer.weight, layer.bias, layer.eps, *pool)
        if fast and self.training:
            # Pad only the GEMM output axis, not the model or optimizer states.
            linear, activation, head = self.direction_head
            h = activation(project(linear, normalized, fast))
            pad = (-head.out_features) % 8
            weight = nn.functional.pad(head.weight, (0, 0, 0, pad))
            bias = nn.functional.pad(head.bias, (0, pad))
            y = nn.functional.linear(h, weight, bias)[:, :head.out_features]
            return output, torch.tanh(y)
        return output, torch.tanh(self.direction_head(normalized))

    def initial_history(self, positions):
        history = History.zeros(positions, self.initial_scale)
        history.last_gradient = history.last_gradient.repeat(1, 1, HISTORY)
        history.last_update = history.last_update.repeat(1, 1, HISTORY)
        return history

    def scale_controller(self, features):
        return 2.0 * torch.tanh(self.scale_head(features) / 2.0) - 1.0


def forward_packed(network: LearnedOptimizer, features, graph, previous_log_scale, lengths, node_ids):
    return network.forward_packed(features, graph, previous_log_scale, lengths, node_ids)

