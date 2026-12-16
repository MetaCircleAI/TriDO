"""Cloth clips in metres and seconds, independent of the generating rig."""
from dataclasses import replace
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from .dataset import Sequence


def _xyz(raw, name, rank):
    a = raw[name]
    if a.ndim != rank or a.shape[-1] != 3 or not a.size or a.dtype.kind not in 'fiu':
        raise ValueError(f'{name}: expected nonempty numeric XYZ array of rank {rank}')
    a = np.ascontiguousarray(a, dtype=np.float32)
    if not np.isfinite(a).all():
        raise ValueError(f'{name}: nonfinite coordinates')
    return torch.from_numpy(a)


def _faces(raw, name, vertices):
    a = raw[name]
    if (a.ndim != 2 or a.shape[1] != 3 or not len(a) or a.dtype.kind not in 'iu'
            or a.min() < 0 or a.max() >= vertices or np.any(a == np.roll(a, 1, axis=1))):
        raise ValueError(f'{name}: expected zero-based triangles with three distinct valid indices')
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.int64))


def load_clip(path):
    with np.load(path, allow_pickle=False) as raw:
        fps = raw['fps']
        if fps.ndim or fps.dtype.kind not in 'fiu' or not math.isfinite(float(fps)) or fps <= 0:
            raise ValueError('fps must be a positive finite scalar')
        rest = _xyz(raw, 'rest', 2)
        faces = _faces(raw, 'faces', len(rest))
        initial = _xyz(raw, 'initial_positions', 2) if 'initial_positions' in raw else rest
        if initial.shape != rest.shape:
            raise ValueError('initial_positions must have the same shape as rest')
        velocity = _xyz(raw, 'initial_velocities', 2) if 'initial_velocities' in raw else None
        if velocity is not None and velocity.shape != rest.shape:
            raise ValueError('initial_velocities must have the same shape as rest')
        if ('body_frames' in raw) != ('body_faces' in raw):
            raise ValueError('body_frames and body_faces must be provided together')
        if ('pin_mask' in raw) != ('pin_frames' in raw):
            raise ValueError('pin_mask and pin_frames must be provided together')
        body = _xyz(raw, 'body_frames', 3) if 'body_frames' in raw else None
        pins = _xyz(raw, 'pin_frames', 3) if 'pin_frames' in raw else None
        lengths = {len(x) for x in (body, pins) if x is not None}
        if 'frame_count' in raw:
            count = raw['frame_count']
            if count.ndim or count.dtype.kind not in 'iu':
                raise ValueError('frame_count must be an integer scalar')
            lengths.add(int(count))
        if len(lengths) != 1 or min(lengths) < 2:
            raise ValueError('provide at least two frames; all timelines must agree')
        if body is None:
            body = rest.new_empty((lengths.pop(), 0, 3))
            body_faces = faces.new_empty((0, 3))
        else:
            body_faces = _faces(raw, 'body_faces', body.size(1))
        mask = torch.zeros(len(rest), dtype=torch.bool)
        if pins is not None:
            a = raw['pin_mask']
            if a.shape != (len(rest),) or a.dtype.kind != 'b' or a.sum() != pins.size(1):
                raise ValueError('pin_mask must be boolean [V] with one true per pin')
            mask = torch.from_numpy(np.ascontiguousarray(a))
            if not torch.allclose(initial[mask], pins[0], atol=1e-6, rtol=0):
                raise ValueError('first pin targets must match initial_positions in vertex order')
        return Sequence(rest, faces, initial, body, body_faces, mask, pins, 1 / float(fps), path.stem, velocity)


def _sample_frames(frames, steps, factor, device):
    if frames is None:
        return None
    x = frames[:math.ceil(steps / factor)+1].to(device)
    if factor == 1:
        return x
    if not x.numel():
        return x.new_empty((steps+1, 0, 3))
    t = torch.arange(steps+1, device=device)
    left = t // factor
    right = (left + 1).clamp_max(len(x)-1)
    return torch.lerp(x[left], x[right], ((t % factor).float()/factor)[:, None, None])


def _mesh_key(clip):
    fingerprint = hashlib.sha256()
    for value in (clip.rest, clip.faces, clip.pin_mask):
        fingerprint.update(str(tuple(value.shape)).encode())
        fingerprint.update(memoryview(value.numpy()).cast('B'))
    return fingerprint.digest()


class ClipDataset:
    def __init__(self, root, device, *, max_frames=None):
        if max_frames is not None and max_frames < 2:
            raise ValueError('At least two frames are required')
        self.max_frames = max_frames
        self.device = device
        self.clips = []
        self.clip_names = []
        meshes = {}
        bodies = {}
        for path in sorted(Path(root).glob('*.npz')):
            try:
                clip = load_clip(path)
            except (KeyError, ValueError) as exc:
                raise ValueError(f'{path.name}: {exc}') from exc
            # Clone prefixes: a slice alone owns the whole decompressed array.
            if max_frames is not None and len(clip.body_frames) > max_frames:
                clip = replace(clip, body_frames=clip.body_frames[:max_frames].clone(),
                               pin_frames=None if clip.pin_frames is None else clip.pin_frames[:max_frames].clone())
            if len(clip.body_faces):
                key = hashlib.sha256(memoryview(clip.body_faces.numpy()).cast('B')).digest()
                clip = replace(clip, body_faces=bodies.setdefault(key, clip.body_faces))
            # Mesh and detector caches may be shared; exposure and motion IDs
            # must still identify the individual clip, including during replay.
            mesh = meshes.setdefault(_mesh_key(clip), clip)
            self.clip_names.append(clip.garment)
            self.clips.append(replace(clip, garment=mesh.garment, rest=mesh.rest,
                                      faces=mesh.faces, pin_mask=mesh.pin_mask,
                                      initial_positions=mesh.rest if clip.initial_positions is clip.rest
                                      else clip.initial_positions))
        if not self.clips:
            raise ValueError('No NPZ sequences found')
        self.names = [clip.garment for clip in meshes.values()]
        self.queue = []

    def __len__(self):
        return len(self.clips)

    def sample(self, generator, *, steps, factor, replay=None):
        if self.max_frames is not None and steps > (self.max_frames - 1) * factor:
            raise ValueError('Requested horizon exceeds the configured clip cache')
        if replay is None:
            if not self.queue:
                self.queue = torch.randperm(len(self), generator=generator).tolist()
            idx = self.queue.pop()
        else:
            idx = replay['motion']
        clip = self.clips[idx]
        self.descriptor = dict(name=self.clip_names[idx], motion=idx)
        # Without interior initial states only the first frame is a valid start.
        steps = min(steps, clip.num_steps*factor)
        return Sequence(clip.rest, clip.faces, clip.initial_positions,
                        _sample_frames(clip.body_frames, steps, factor, self.device),
                        clip.body_faces, clip.pin_mask,
                        _sample_frames(clip.pin_frames, steps, factor, self.device),
                        clip.dt/factor, clip.garment, clip.initial_velocities)
