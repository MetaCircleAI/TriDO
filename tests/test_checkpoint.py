import hashlib
from pathlib import Path
import unittest

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]


class PaperCheckpointTest(unittest.TestCase):
    def test_weights_and_recipe(self):
        weights = ROOT / "checkpoints/trido-5k.pt"
        self.assertEqual(hashlib.sha256(weights.read_bytes()).hexdigest(),
                         "2e855b2e9852a5e6303a57edcc06531365aaf2dddca7e8f80c034f306e98cb7c")
        data = torch.load(weights, weights_only=True, map_location="cpu")
        self.assertEqual(set(data), {"config", "network"})
        cfg = yaml.safe_load((ROOT / "train.yaml").read_text())
        self.assertEqual(data["config"], {"network": cfg["network"]})
        self.assertEqual(sum(t.numel() for t in data["network"].values()), 110006)
        self.assertTrue(all(t.isfinite().all() for t in data["network"].values()))
        train = cfg["train"]
        self.assertEqual((train["steps"], train["save_every"], train["lr_schedule"][-1]["step"]),
                         (5000, 5000, 5000))
        self.assertEqual((cfg["seed"], train["muon_peak"], train["lr_schedule"][0]["rate"]),
                         (317, .012, .001))
