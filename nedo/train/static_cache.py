"""Read-through cache for immutable datasets and rest geometry only."""
from pathlib import Path
from tempfile import NamedTemporaryFile
import pickle
import torch


def cached(folder, name, build, *, device='cpu'):
    if folder is None:
        return build()
    path = Path(folder) / (name + '.pt')
    if path.is_file():
        try:
            return torch.load(path, weights_only=True, mmap=True, map_location=device)
        except (RuntimeError, EOFError, pickle.UnpicklingError, OSError):
            pass
    value = build()
    with NamedTemporaryFile(dir=folder, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            torch.save(value, handle)
            handle.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return value
