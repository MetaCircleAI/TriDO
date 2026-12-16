# Reproducing TriDO 5k

## Environment

The paper run used Linux x86-64, Python 3.12.8, PyTorch 2.12.1+cu126,
Triton 3.7.1, Warp 1.18.0+cu12 and one NVIDIA A100-SXM4 40 GB. Use a
compatible NVIDIA driver, native BF16 support and a C++ compiler. Install
the matching CUDA wheels for PyTorch and Warp before running
`python -m pip install -r requirements.txt`. Use a fresh environment.

## Check the installation

These commands need the software above but do not launch a GPU workload:

```bash
python -m unittest discover -s tests -v
python tools/example_clips.py example_clips
python check_sequences.py example_clips
python tools/use_weights.py checkpoints/trido-5k.pt example_clips/cloth30.npz
```

The last command runs two network updates on synthetic gradients. It is not a
physical rollout. To run the kernel checks and a short GPU training test:

```bash
python validate.py
python train.py --sequences example_clips --backend fast --steps 20 --output runs/smoke
python validate.py runs/smoke
```

Use a new output directory for each run. `--steps` truncates the 5,000-step
schedule without rescaling it. Synthetic clips are for testing, not timing.

## Training data

Follow [NeDO's data instructions](https://github.com/zhojyu/nedo#training-data)
to obtain HOOD, ContourCraft, VTO-Dataset and SMPL under their respective
terms. Only use trusted sources: preparation reads pickle files. Place the
unpacked inputs next to the repository:

```text
workspace/
  TriDO/
  datasets/
    SMPL_python_v.1.1.0/
    hood_data/
    ccraft_data/
    vto-dataset/
```

Run from `TriDO/`. Skip preparation if the NeDO garment and motion caches
already exist. The recipe uses 15 garments and 56 motion sequences.

```bash
python prepare_data.py --data ../datasets
python train.py --data ../datasets --backend fast --output runs/trido-5k
python validate.py runs/trido-5k
```

The trainer starts from seed 317, with a batch of eight: five ordinary
samples, two difficult replays and one rejected replay when available.
Muon and AdamW peak at 0.012 and 0.001. Contact reaches full strength at
step 100, and longer rollout horizons unlock every 150 steps. Use the final
`runs/trido-5k/weights_005000.pt` for inference.

`--backend fast` requires the optimized backend. Regular batches use packed
BF16 encoding, FP32 reductions, fused kernels and CUDA graph replay. Recovery
can use the eager encoder. `--backend auto` permits fallback after failed
numerical checks. `--backend reference` still needs CUDA for physics.

Check `backend` in `run.json` and `seconds` at step 5,000 in `train.jsonl`.
`validate.py RUN` checks the saved model, optimizer states, replay counts and
learning rates. It does not measure trajectory quality. Keep compiler caches
private, and use `--cache DIR` for a fresh cache if data or hardware changes.

## Evaluation

The beam example in the [README](README.md#try-the-checkpoint) runs 240
physical steps with 15 solver iterations per step. The supplied reference
comes from a separate numerical solve. `evaluate.py` checks completion, the
initial state, saved step indices and physical times. It compares corresponding
vertices in world coordinates, excluding frame zero. For each scene, the
reported error is the square root of the mean squared Euclidean distance over
vertices and frames, converted from metres to millimetres.

To use a different reference, provide an NPZ with `positions` of shape
`[frames, vertices, 3]` in metres, integer `steps` and `times` in seconds.
Vertex order must match.

For the garment example, unpack the example archive linked in
[NeDO's examples](https://github.com/zhojyu/nedo#examples) as `../nedo-examples/`.

```bash
python infer.py --config examples/configs/kick.yaml \
  --weights checkpoints/trido-5k.pt --output runs/kick
```

`rollout.npz` contains vertex positions, mesh connectivity, the collider
trajectory and the sampling times. The GIF shows all 122 saved frames of the
5k Kick rollout at 25 fps. A fixed-scale camera follows a smoothed hip path,
with a short dissolve between the last and first poses for looping. These
display choices do not affect the simulation or trajectory scoring.
