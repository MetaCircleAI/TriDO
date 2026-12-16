"""Load an exported TriDO network and exercise two updates on one cloth graph."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nedo.collision.topology import mesh_topology
from nedo.nn.network import LearnedOptimizer, MeshGraph
from nedo.train.clips import load_clip


def load_network(path, device):
    weights = torch.load(path, map_location='cpu', weights_only=True)
    model = LearnedOptimizer(**weights['config']['network'])
    model.load_state_dict(weights['network'], strict=True)
    return model.to(device).eval()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('clip', type=Path)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    args = parser.parse_args()
    model = load_network(args.weights, args.device)
    clip = load_clip(args.clip)
    x = clip.initial_positions.to(args.device)[None]
    pinned = clip.pin_mask.to(args.device)
    edges, _, _ = mesh_topology(clip.faces)
    graph = MeshGraph.undirected(edges.T.to(args.device), x.shape[1])
    history = model.initial_history(x)
    for step in range(2):
        # Synthetic input to demonstrate the network API, not a physical rollout.
        gradient = x * (step+1) * 1e-5
        update, history = model(gradient=gradient, history=history, pinned=pinned, graph=graph)
        if update.shape != x.shape or not torch.isfinite(update).all():
            raise RuntimeError('Unexpected or nonfinite update')
        print(f'iteration={step+1} shape={tuple(update.shape)} norm={update.norm().item():.7g}')


if __name__ == '__main__':
    main()
