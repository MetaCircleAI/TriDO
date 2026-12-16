"""Inspect external cloth inputs with the training loader, without a CUDA launch."""
import argparse
import json
from pathlib import Path
import sys

from zipfile import BadZipFile
from nedo.train.clips import load_clip, _mesh_key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    files = sorted(args.directory.glob('*.npz'))
    if not files:
        parser.error('No NPZ sequences found')
    meshes = set()
    failed = 0
    for path in files:
        try:
            clip = load_clip(path)
            meshes.add(_mesh_key(clip))
            print(json.dumps(dict(file=path.name, vertices=len(clip.rest), frames=len(clip.body_frames),
                                  fps=1/clip.dt, collider_vertices=clip.body_frames.size(1),
                                  pins=int(clip.pin_mask.sum()), velocity=clip.initial_velocities is not None)))
            del clip
        except (ValueError, KeyError, OSError, EOFError, BadZipFile) as exc:
            failed += 1
            print(f'{path.name}: {exc}', file=sys.stderr)
    print(json.dumps(dict(files=len(files), meshes=len(meshes), invalid=failed)))
    return int(bool(failed))


if __name__ == '__main__':
    sys.exit(main())
