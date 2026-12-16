"""Score a completed TriDO rollout against a matched numerical trajectory."""
import argparse
import json
from pathlib import Path

import numpy as np


def score(rollout, reference):
    with np.load(rollout, allow_pickle=False) as pred, np.load(reference, allow_pickle=False) as ref:
        meta = json.loads(str(pred["metadata_json"]))
        x, y = ref["positions"], pred["positions"]
        steps, times = pred["saved_steps"], pred["times"]
        if (x.shape != y.shape or x.ndim != 3 or x.shape[-1] != 3
                or len(x) < 2 or not x.shape[1] or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError("Expected matching finite positions [frames, vertices, 3]")
        if (steps.shape != (len(x),) or times.shape != steps.shape or steps[0] != 0
                or not np.all(np.diff(steps) > 0) or not np.all(np.diff(times) > 0)
                or not np.isfinite(times).all() or meta["status"] != "complete"
                or steps[-1] != meta["steps"] or meta["steps"] != meta["total_steps"]):
            raise ValueError("Expected a complete rollout with increasing steps and times")
        np.testing.assert_array_equal(steps, ref["steps"])
        np.testing.assert_allclose(times, ref["times"], rtol=0, atol=1e-7)
        np.testing.assert_allclose(x[0], y[0], rtol=0, atol=2e-6)
        # Exclude the shared initial frame. The three coordinates form one distance.
        mse = [np.square(a.astype(np.float64) - b).sum(axis=1).mean()
               for a, b in zip(x[1:], y[1:])]
        return {"frames": len(mse), "trajectory_rmse_mm": float(1000 * np.sqrt(np.mean(mse)))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollout", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.rollout, args.reference), allow_nan=False))
