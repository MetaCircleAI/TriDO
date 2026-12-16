"""Full RNG and identity receipts for the official training checkpoint."""
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

_WRITER = ThreadPoolExecutor(max_workers=1)
_PENDING = None
ARCHITECTURE = "trido-5k"


def cpu_snapshot(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {key: cpu_snapshot(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(cpu_snapshot(item) for item in value)
    if isinstance(value, list):
        return [cpu_snapshot(item) for item in value]
    return value


def flush_checkpoints():
    global _PENDING
    if _PENDING is not None:
        _PENDING.result()
        _PENDING = None


def queue_checkpoint(output, payload):
    global _PENDING
    from nedo.config import inference_weights, save_checkpoint
    # Bound shared I/O to one writer and freeze every tensor before the next update.
    flush_checkpoints()
    frozen = cpu_snapshot(payload)

    def write_pair():
        save_checkpoint(output / "checkpoint.pt", frozen)
        save_checkpoint(output / f"weights_{frozen['step']:06d}.pt", inference_weights(frozen))

    _PENDING = _WRITER.submit(write_pair)


def identity(config, artifacts):
    fields = {"config": config.to_dict(), "architecture": ARCHITECTURE,
              "artifacts": artifacts}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def extra_state(config, output, step, artifacts):
    np_state = np.random.get_state()
    return {
        "identity": identity(config, artifacts),
        "artifacts": artifacts,
        "architecture": ARCHITECTURE,
        "rng": {"python": random.getstate(), "numpy_kind": np_state[0],
                "numpy_keys": torch.from_numpy(np_state[1].astype(np.int64)),
                "numpy_rest": np_state[2:], "torch_cpu": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state_all()},
        "history": [json.loads(line) for line in (output / "train.jsonl").read_text().splitlines()],
        "selection": {"policy": "final_step_only", "step": step},
    }


def restore(checkpoint, config, artifacts):
    if checkpoint.get("identity") != identity(config, artifacts):
        raise ValueError("Resume code/config/data/architecture identity mismatch")
    state = checkpoint["rng"]
    random.setstate(state["python"])
    np.random.set_state((state["numpy_kind"], state["numpy_keys"].numpy().astype(np.uint32),
                         *state["numpy_rest"]))
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state_all(state["torch_cuda"])


def history_push(new, old):
    return torch.cat((new.detach(), old[..., :-3].detach()), dim=-1)
