from functools import lru_cache
from pathlib import Path
import pickle

import numpy as np
import torch

from ..collision.body import BodyContactQuery
from ..config import resolve_device


_SMPL_FILES = {
    "female": "basicmodel_f_lbs_10_207_0_v1.1.0.pkl",
    "male": "basicmodel_m_lbs_10_207_0_v1.1.0.pkl",
    "neutral": "basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl",
}


class _ChumpyArray:
    def __setstate__(self, state):
        self.__dict__.update(state)


class _ModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("chumpy.ch", "Ch"):
            return _ChumpyArray
        if (module, name) == ("scipy.sparse.csc", "csc_matrix"):
            from scipy.sparse import csc_matrix
            return csc_matrix
        return super().find_class(module, name)


def resolve_smpl_file(smpl_root: Path, gender: str = "female") -> Path:
    """Locate the SMPL .pkl file inside an unpacked SMPL directory (or accept a direct .pkl path)."""
    path = Path(smpl_root).resolve()
    if path.suffix == ".zip":
        raise ValueError(f"smpl_root must be an unpacked directory (not a .zip archive): {path}")
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"SMPL directory not found: {path}")
    filename = _SMPL_FILES[gender]
    for candidate in (path / filename, path / "smpl" / "models" / filename, path / "models" / filename):
        if candidate.is_file():
            return candidate
    matches = sorted(path.rglob(filename))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not find '{filename}' under SMPL directory: {path}")


@lru_cache(maxsize=4)
def _model(path: Path, gender="female") -> dict[str, torch.Tensor]:
    model_file = resolve_smpl_file(path, gender)
    with model_file.open("rb") as handle:
        raw = _ModelUnpickler(handle, encoding="latin1").load()
    shape = raw["shapedirs"]
    if isinstance(shape, _ChumpyArray):
        shape = shape.x
    parents = torch.tensor(np.asarray(raw["kintree_table"])[0].astype(np.int64))
    parents[0] = -1
    return {
        "v_template": torch.tensor(np.asarray(raw["v_template"]), dtype=torch.float32),
        "shapedirs": torch.tensor(np.asarray(shape)[:, :, :10], dtype=torch.float32),
        "posedirs": torch.tensor(np.asarray(raw["posedirs"]).reshape(-1, 207).T.copy(), dtype=torch.float32),
        "J_regressor": torch.tensor(raw["J_regressor"].toarray(), dtype=torch.float32),
        "parents": parents,
        "lbs_weights": torch.tensor(np.asarray(raw["weights"]), dtype=torch.float32),
        "faces": torch.tensor(np.asarray(raw["f"]).astype(np.int64)),
    }


@lru_cache(maxsize=8)
def _model_on_device(path: Path, gender: str, device_str: str, static=None) -> dict[str, torch.Tensor]:
    from .static_cache import cached
    if gender not in _SMPL_FILES:
        raise ValueError('Unknown SMPL gender')
    model = cached(static, 'smpl-' + gender, lambda: _model(path, gender))
    device = torch.device(device_str)
    if device.type == "cpu":
        return model
    # SMPL uses the parent indices in a Python loop, not for GPU arithmetic.
    return {key: value if key == 'parents' else value.to(device) for key, value in model.items()}


@torch.no_grad()
def body_vertices(model_path: Path, pose: np.ndarray, shape: np.ndarray,
                  translation: np.ndarray, *, gender="female", device=None, static=None) -> tuple[torch.Tensor, torch.Tensor]:
    from smplx.lbs import lbs
    dev = torch.device("cpu") if device is None else torch.device(device)
    model = _model_on_device(model_path.resolve(), gender, str(dev), static)
    arguments = {key: value for key, value in model.items() if key != "faces"}
    vertices, _ = lbs(torch.as_tensor(shape, dtype=torch.float32, device=dev),
                      torch.as_tensor(pose, dtype=torch.float32, device=dev), **arguments)
    return vertices + torch.as_tensor(translation, dtype=torch.float32, device=dev)[:, None], model["faces"]


@torch.no_grad()
def garment_vertices(model_path, garment, pose, betas, indices=None, *, gender="female", device=None, static=None):
    from smplx.lbs import batch_rigid_transform, batch_rodrigues, blend_shapes, vertices2joints

    dev = torch.device("cpu") if device is None else torch.device(device)
    model = _model_on_device(Path(model_path).resolve(), gender, str(dev), static)
    pose = torch.as_tensor(pose, dtype=torch.float32, device=dev)
    betas = torch.as_tensor(betas, dtype=torch.float32, device=dev)
    joints = vertices2joints(model["J_regressor"], model["v_template"] + blend_shapes(betas, model["shapedirs"]))
    rotations = batch_rodrigues(pose.reshape(-1, 3)).reshape(len(pose), 24, 3, 3)
    _, transforms = batch_rigid_transform(rotations, joints, model["parents"], dtype=pose.dtype)
    return _garment(garment, pose, betas, indices, rotations, transforms)


def _garment(garment, pose, betas, indices, rotations, transforms):
    from smplx.lbs import blend_shapes
    dev = pose.device
    v = garment["v"].to(dev)
    shape = garment["shapedirs"].to(dev)
    pose_basis = garment["posedirs"].to(dev)
    weights = garment["lbs_weights"].to(dev)
    if indices is not None:
        indices = indices.to(dev)
        v = v[indices]
        shape = shape[indices]
        weights = weights[indices]
        pose_basis = pose_basis.reshape(207, -1, 3)[:, indices].flatten(1)
    shaped = v + blend_shapes(betas, shape)
    offsets = (rotations[:, 1:] - torch.eye(3, dtype=pose.dtype, device=dev)).reshape(len(pose), 207) @ pose_basis
    posed = shaped + offsets.reshape(len(pose), -1, 3)
    transform = (weights @ transforms.reshape(len(pose), 24, 16)).reshape(len(pose), -1, 4, 4)
    homogeneous = torch.cat((posed, torch.ones_like(posed[..., :1])), -1)
    return (transform @ homogeneous[..., None])[..., :3, 0]


def _skeleton(model, pose, betas, parents, parent_ids):
    from smplx.lbs import batch_rodrigues, blend_shapes, vertices2joints, transform_mat
    rest = model['v_template'] + blend_shapes(betas, model['shapedirs'])
    joints = vertices2joints(model['J_regressor'], rest)
    rotations = batch_rodrigues(pose.reshape(-1, 3)).reshape(len(pose), -1, 3, 3)
    offsets = joints.clone()
    offsets[:, 1:] -= joints.index_select(1, parent_ids)
    local = transform_mat(rotations.flatten(0, 1), offsets.reshape(-1, 3, 1))
    local = local.reshape(len(pose), -1, 4, 4)
    world = [local[:, 0]]
    for joint, parent in enumerate(parents, 1):
        world.append(world[parent] @ local[:, joint])
    world = torch.stack(world, dim=1)
    pad = torch.nn.functional.pad
    shift = world @ pad(joints, (0, 1)).unsqueeze(-1)
    return rest, rotations, world - pad(shift, (3, 0))


class SkeletonReplay:
    """Per-dataset, bounded graph cache. Output buffers live until the next replay."""

    def __init__(self, limit=16):
        self.entries = {}
        self.limit = limit

    def __call__(self, model, pose, betas):
        stream = torch.cuda.current_stream(pose.device)
        key = (model['v_template'], pose.shape, pose.dtype, betas.shape, betas.dtype, stream)
        if key not in self.entries:
            parent_ids = model['parents'][1:]
            parents = parent_ids.tolist()
            ids = parent_ids.to(pose.device)
            if len(self.entries) >= self.limit:
                return _skeleton(model, pose, betas, parents, ids)
            p, b = pose.contiguous().clone(), betas.contiguous().clone()
            side = torch.cuda.Stream(device=pose.device)
            side.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(side):
                _skeleton(model, p, b, parents, ids)
                graph.capture_begin()
                try:
                    output = _skeleton(model, p, b, parents, ids)
                finally:
                    graph.capture_end()
            stream.wait_stream(side)
            # Retain all allocations referenced by the captured operations.
            self.entries[key] = (graph, p, b, output, model, ids)
        graph, p, b, output, _, _ = self.entries[key]
        p.copy_(pose)
        b.copy_(betas)
        graph.replay()
        return output


@torch.no_grad()
def skin_sequence(path, gender, garment, pose, betas, translation, indices, static, skeleton):
    """Share the body skeleton with clothing at the same poses and body shape."""
    model = _model_on_device(Path(path).resolve(), gender, str(pose.device), static)
    frames = len(pose)
    rest, rotations, transforms = skeleton(model, pose, betas)
    delta = rotations[:, 1:] - torch.eye(3, dtype=pose.dtype, device=pose.device)
    posed = rest + (delta.flatten(1) @ model['posedirs']).reshape_as(rest)
    weights = model['lbs_weights'].expand(frames, -1, -1)
    skin = (weights @ transforms.flatten(2)).reshape(frames, -1, 4, 4)
    points = torch.nn.functional.pad(posed, (0, 1), value=1.)
    body = (skin @ points.unsqueeze(-1))[..., :3, 0] + translation[:, None]
    # A single-frame joint regression can round differently from a batched one.
    _, first_rot, first_transform = skeleton(model, pose[:1], betas[:1])
    initial = _garment(garment, pose[:1], betas[:1], None, first_rot, first_transform)[0] + translation[0]
    pins = None
    if indices is not None:
        pins = _garment(garment, pose, betas, indices, rotations, transforms) + translation[:, None]
        pins[0] = initial[indices]
    return body, model['faces'], initial, pins


def _body_translation(source, target):
    from scipy.spatial import cKDTree
    shift = (target.amin(0) + target.amax(0) - source.amin(0) - source.amax(0)) / 2
    tree = cKDTree(target.numpy())
    for _ in range(30):
        _, indices = tree.query((source + shift).numpy())
        delta = (target[indices] - source - shift).median(0).values
        shift += delta
        if delta.norm() < 1e-7:
            break
    return shift


def smpl_weights(weights):
    result = weights.new_zeros((len(weights), 24))
    result[:, :22] = weights[:, :22]
    result[:, 15] += weights[:, 22:25].sum(1)
    result[:, 22] = weights[:, 25:40].sum(1)
    result[:, 23] = weights[:, 40:55].sum(1)
    return result / result.sum(1, keepdim=True)


@torch.no_grad()
def transfer_smplx(raw, canonical_root, model_path, clearance):
    import trimesh
    model = _model(Path(model_path).resolve(), raw["gender"])
    source = trimesh.load(Path(canonical_root) / f"smplx_{raw['gender']}.obj", process=False)
    source_body = torch.tensor(np.asarray(source.vertices), dtype=torch.float32)
    source_faces = torch.tensor(np.asarray(source.faces), dtype=torch.long)
    target_body = model["v_template"]
    shift = _body_translation(source_body, target_body)
    template = torch.tensor(np.asarray(raw["lbs"]["v"]), dtype=torch.float32) + shift
    device = resolve_device()
    source_query = BodyContactQuery(source_faces.to(device))
    target_query = BodyContactQuery(model["faces"].to(device))
    old = source_query.query(template.to(device), (source_body + shift).to(device))
    target = target_query.query(template.to(device), target_body.to(device))
    fitted = (target.points + old.clearance.clamp_min(clearance)[:, None] * target.outward_normals).cpu()
    contact = target_query.query(fitted.to(device), target_body.to(device))
    indices = model["faces"][contact.face_ids.cpu()]
    barycentric = contact.barycentric.cpu()[..., None, None]
    shape = (model["shapedirs"][indices] * barycentric).sum(1)
    body_pose = model["posedirs"].reshape(207, -1, 3).permute(1, 2, 0)
    pose = (body_pose[indices] * barycentric).sum(1).permute(2, 0, 1).reshape(207, -1)
    weights = smpl_weights(torch.tensor(np.asarray(raw["lbs"]["lbs_weights"]), dtype=torch.float32))
    rest = torch.tensor(np.asarray(raw["rest_pos"]), dtype=torch.float32) + shift + fitted - template
    return {
        **raw,
        "rest_pos": rest,
        "model_type": "smpl",
        "lbs": {"v": fitted, "shapedirs": shape, "posedirs": pose, "lbs_weights": weights},
    }
