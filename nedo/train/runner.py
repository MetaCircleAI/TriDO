import os
import random
import numpy as np
from recovery import extra_state, restore, queue_checkpoint, flush_checkpoints
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import torch

from ..config import inference_weights, load_checkpoint, resolve_device, save_checkpoint
from ..nn.network import LearnedOptimizer
from .batch import TrainingBatch, capture
from .pool import EpisodePool
from . import muon


def learning_rate(config, step: int) -> float:
    nodes = config.lr_schedule
    for left, right in zip(nodes, nodes[1:]):
        if step <= right["step"]:
            span = right["step"] - left["step"]
            fraction = 1.0 if span <= 0 else max(0.0, (step - left["step"]) / span)
            if right["interpolation"] == "cosine":
                fraction = 0.5 * (1 - math.cos(math.pi * fraction))
            return left["rate"] + fraction * (right["rate"] - left["rate"])
    return nodes[-1]["rate"]


def contact_scale(config, step: int) -> float:
    duration = config.train.contact_ramp_steps
    fraction = min(max(step, 0) / duration, 1.0) if duration else 1.0
    return config.train.contact_scale_start + fraction * (1 - config.train.contact_scale_start)


def build_optimizers(network, config, *, functional=False):
    rate = learning_rate(config, 0)
    matrix = []
    other = []
    output_ids = {id(p) for head in (network.direction_head, network.scale_head)
                  for p in head[-1].parameters()}
    for parameter in network.parameters():
        if config.optimizer == "muon" and parameter.ndim == 2 and id(parameter) not in output_ids:
            matrix.append(parameter)
        else:
            other.append(parameter)
    adam = dict(lr=rate, weight_decay=config.weight_decay, betas=(0.9, 0.999), eps=1e-8,
                amsgrad=False, maximize=False, foreach=None, differentiable=False, fused=True, capturable=True)
    mu = dict(lr=rate, weight_decay=config.weight_decay, adjust_lr_fn='match_rms_adamw',
              momentum=0.95, nesterov=True, ns_coefficients=(3.4445, -4.775, 2.0315), eps=1e-7, ns_steps=5)
    if functional:
        from .functional import FusedAdamW, Group
        optimizers = {'adamw': FusedAdamW(other, decoupled_weight_decay=True, **adam)}
        if matrix:
            optimizers['muon'] = Group(matrix, **mu)
        return optimizers
    optimizers = {"adamw": torch.optim.AdamW(other, **adam)}
    if matrix:
        optimizers["muon"] = torch.optim.Muon(matrix, **mu)
    return optimizers


class GraphedOptimizers:
    """Capture AdamW and Muon together after lazy optimizer initialization."""

    def __init__(self, optimizers, network, device, batch_size: int):
        self.optimizers = optimizers
        self.network = network
        self.device = device
        self.batch_size = batch_size
        self._graph = None
        self._stream = None
        self._captured_grads = None
        self._warmup_calls = 0

        if "muon" in optimizers:
            optimizer = optimizers["muon"]
            for group in optimizer.param_groups:
                group["lr"] = torch.tensor(float(group["lr"]), device=device)
                # Use the same state layout on the first and subsequent compiled steps.
                for p in group['params']:
                    if not optimizer.state[p]:
                        optimizer.state[p]['momentum_buffer'] = torch.zeros_like(p)
            if network.accelerated:
                self.matrix_step = muon.ParallelStep(optimizer, device)
            else:
                optimizer.step = torch.compile(optimizer.step, mode="default", fullgraph=True)
        if device.type == "cuda" and "adamw" in optimizers:
            for group in optimizers["adamw"].param_groups:
                group["capturable"] = True
                group["lr"] = torch.tensor(float(group["lr"]), device=device)

    def set_lr(self, rate: float):
        for optimizer in self.optimizers.values():
            for group in optimizer.param_groups:
                if isinstance(group["lr"], torch.Tensor):
                    group["lr"].fill_(rate)
                else:
                    group["lr"] = rate

    def _update(self):
        for name, optimizer in self.optimizers.items():
            if name == 'muon' and self.network.accelerated:
                self.matrix_step()
            else:
                optimizer.step()

    def step(self, gradients, divisor: int):
        if self.device.type != "cuda" or divisor != self.batch_size or not gradients:
            if gradients:
                torch._foreach_div_(gradients, divisor)
            self._update()
            return

        if self._graph is not None and len(gradients) == len(self._captured_grads) and all(
            a is b for a, b in zip(gradients, self._captured_grads)
        ):
            self._graph.replay()
            return

        if self._warmup_calls < 2:
            # Initialize lazy optimizer states before capture.
            torch._foreach_div_(gradients, divisor)
            self._update()
            self._warmup_calls += 1
            return

        # Capture the real step (stream capture records without executing) then replay once.
        self._captured_grads = list(gradients)
        self._stream = torch.cuda.Stream(device=self.device)
        self._stream.wait_stream(torch.cuda.current_stream(self.device))
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(self._stream), capture(self._graph):
            torch._foreach_div_(self._captured_grads, self.batch_size)
            self._update()
        torch.cuda.current_stream(self.device).wait_stream(self._stream)
        self._graph.replay()


def train(config, output, *, artifacts, resume=None, steps=None, accelerated=False, static=None):
    if config.solver.dat:
        raise ValueError("DAT is only supported for inference")
    if not 1 <= config.train.batch_size <= config.train.pool_size:
        raise ValueError(f"batch_size ({config.train.batch_size}) must lie in [1, pool_size={config.train.pool_size}]")

    device = resolve_device()
    total_steps = config.train.steps if steps is None else steps
    if type(total_steps) is not int or total_steps < 1:
        raise ValueError("training steps must be a positive integer")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    network = LearnedOptimizer(**asdict(config.network), accelerated=accelerated).to(device).train()
    optimizers = build_optimizers(network, config.train, functional=accelerated and resume is None)

    start = 0
    saved = None
    if resume is not None:
        checkpoint = load_checkpoint(resume)
        network.load_state_dict(checkpoint["network"])
        for name, optimizer in optimizers.items():
            optimizer.load_state_dict(checkpoint["optimizers"][name])
        start = checkpoint["step"]
        saved = checkpoint["pool"]
        generator.set_state(checkpoint["sampler_rng"])
    if start >= total_steps:
        raise ValueError(f"requested total steps ({total_steps}) must exceed checkpoint step ({start})")

    optim = GraphedOptimizers(optimizers, network, device, config.train.batch_size)
    peak = config.train.lr_schedule[0]['rate']
    floor = config.train.lr_schedule[-1]['rate']

    pool = EpisodePool(config, network, device, generator, saved=saved, step=start, static=static)
    batch = TrainingBatch(network)
    parameters = tuple(network.parameters())
    if resume is not None:
        restore(checkpoint, config, artifacts)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if resume is not None:
        history_path = output / 'train.jsonl'
        history_path.write_text(''.join(json.dumps(row) + '\n' for row in checkpoint['history']))
    started = time.monotonic()
    start_event = {
        "event": "start",
        "device": str(device),
        "sequences": len(pool.dataset),
        "parameters": sum(p.numel() for p in network.parameters()),
        "step": start,
    }
    print(json.dumps(start_event), flush=True)

    for step in range(start + 1, total_steps + 1):
        log_step = step == 1 or step % config.train.log_every == 0 or step == total_steps
        scale = contact_scale(config, step)
        rate = learning_rate(config.train, step)
        optim.set_lr(rate)
        mu_rate = floor + (config.train.muon_peak - floor) * (rate - floor) / (peak - floor)
        for group in optimizers['muon'].param_groups:
            group['lr'].fill_(mu_rate)

        selected = pool.exposure.batch()
        completed, losses, finite = batch.iterate_and_backward(
            pool.episodes, selected,
            preview_frames=pool.preview_frames if accelerated else None,
            exposure=pool.exposure if accelerated else None,
            body_stiffness=config.physics.body_contact_stiffness * scale,
            cloth_stiffness=config.physics.cloth_contact_stiffness * scale)
        if finite and batch.observation is not None:
            pool.exposure.commit(batch.observation)
        elif finite:
            pool.exposure.observe(pool, completed)
        accepted = {index for index, _ in completed}
        for index in selected:
            if not finite or index not in accepted:
                pool.exposure.record(index, 1., True)
        for index in selected:
            if index not in accepted:
                pool.reset(index, step)

        gradients = [p.grad for p in parameters if p.grad is not None]
        if completed and finite:
            # Average after backward because NormalizeBackward cancels loss scaling.
            # Rejected samples contribute zero to this mean.
            optim.step(gradients, len(selected))
            pool.accept_many(completed, step, batch.checked)
        elif not finite:
            for index, _ in completed:
                pool.reset(index, step)
        pool.prepare_pending()

        if log_step:
            values = losses.detach().tolist() if losses is not None else []
            record = {
                "step": step,
                "loss": sum(values) / len(values) if values else None,
                "accepted": len(completed) if finite else 0,
                "learning_rate": rate,
                "muon_rate": mu_rate,
                "contact_scale": scale,
                "resets": pool.resets,
                "exposure": {k:pool.exposure.memory[k] for k in ('entries','draws','rejected')},
                "seconds": time.monotonic() - started,
            }
            line = json.dumps(record)
            print(line, flush=True)
            with (output / "train.jsonl").open("a") as handle:
                handle.write(line + "\n")

        if step % config.train.save_every == 0 or step == total_steps or (output / "PAUSE").exists():
            payload = {
                "config": config.to_dict(),
                "step": step,
                "network": network.state_dict(),
                "optimizers": {name: optimizer.state_dict() for name, optimizer in optimizers.items()},
                "pool": pool.checkpoint(),
                "sampler_rng": generator.get_state(),
                **extra_state(config, output, step, artifacts),
            }
            queue_checkpoint(output, payload)
            if (output / "PAUSE").exists():
                flush_checkpoints()
                return output / "checkpoint.pt"
    flush_checkpoints()
    return output / "checkpoint.pt"
