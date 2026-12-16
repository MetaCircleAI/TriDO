import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluate import score


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.pred = Path(tmp.name) / "rollout.npz"
        self.ref = Path(tmp.name) / "reference.npz"
        positions = np.zeros((3, 2, 3))
        np.savez(self.ref, positions=positions, steps=[0, 2, 4], times=[0, .1, .2])
        positions[1, 0] = [.003, .004, 0]
        self.payload = dict(positions=positions, saved_steps=[0, 2, 4], times=[0, .1, .2],
                            metadata_json=json.dumps(dict(status="complete", steps=4, total_steps=4)))

    def test_world_distance(self):
        np.savez(self.pred, **self.payload)
        self.assertAlmostEqual(score(self.pred, self.ref)["trajectory_rmse_mm"], 2.5)

    def test_reject_mismatched_or_failed(self):
        for change in [dict(times=[0, .1, .21]), dict(saved_steps=[0, 3, 4]),
                       dict(metadata_json='{"status":"failed"}'),
                       dict(positions=np.full((3, 2, 3), np.nan))]:
            with self.subTest(keys=list(change)):
                np.savez(self.pred, **{**self.payload, **change})
                with self.assertRaises((ValueError, AssertionError)):
                    score(self.pred, self.ref)
