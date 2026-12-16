# TriDO: Learning Neural Deformable Optimizers in Seconds

**Bangzhe Huang** · **Ziming Liu**<br>
MetaCircle AI · Fudan University · Tsinghua University

**5,000 training steps in 32.12 seconds on one NVIDIA A100.** TriDO learns how
to update the vertices of a deformable mesh inside a physics solver. It trains
from scratch without reference trajectories.

<p align="center">
  <img src="assets/kick.gif" width="420" alt="A simulated layered skirt responding to a high kick">
  <br>
  <em>Kick, simulated with the released 5k weights. <a href="assets/kick.png">Selected frames</a></em>
</p>

[Pretrained model](checkpoints/trido-5k.pt) · [Training recipe](train.yaml) ·
[Reproduction guide](REPRODUCE.md) · [Citation](#citation)

## What the optimizer sees

The current gradient tells a vertex which way to move. Past gradients and
updates tell it how the mesh responded to earlier steps. TriDO encodes these
three signals separately, combines them with attention at each vertex, then
shares one feature vector with its mesh neighbors. The network has **110,006
parameters** and uses ten past solver iterations.

## Try the checkpoint

Use Linux, Python 3.12 and a CUDA GPU. Install a CUDA build of PyTorch 2.12.1
with matching Triton and a CUDA 12 build of Warp 1.18.0, then run these commands
from the repository root. The layered beam needs no external dataset.

```bash
python -m pip install -r requirements.txt
python infer.py --config examples/configs/beam-mass-ratio.yaml \
  --weights checkpoints/trido-5k.pt --output runs/beam
python evaluate.py runs/beam/rollout.npz examples/beam-mass-ratio-reference.npz
```

The paper run scored **0.2041 mm** on this example. This is a numerical
comparison, not a bitwise regression target. For a CPU network check, see
[Reproduction](REPRODUCE.md#check-the-installation).

## Train from scratch

Prepare the [garment data](REPRODUCE.md#training-data), then run:

```bash
python train.py --data ../datasets --backend fast --output runs/trido-5k
python validate.py runs/trido-5k
```

The timed training loop took **32.12 s** in the paper run on an A100-SXM4
40 GB. This excludes setup and final checkpoint writing. The training
process took **55.74 s** including those costs. Compilation, hardware and
cache state affect elapsed time. The result combines the architecture,
the short training schedule and the optimized implementation.

The 5k model completed all 14 trajectory benchmarks in the paper, with a
mean trajectory RMSE of **61.18 mm**. The short schedule was developed using
some of these scenes. This release includes the 5k model, scene configs
and one numerical reference, not the complete benchmark data.

## Code guide

| Component | Source |
| --- | --- |
| Three views, attention, neighbor aggregation and update heads | [Network](nedo/nn/network.py) |
| Fused Triton kernels | [Attention](attention.py), [neighborhood](neighborhood.py), [normalization](row_norm.py), [SwiGLU](swiglu.py) |
| Packed batches and CUDA graphs | [Batch](nedo/train/batch.py), [training loop](nedo/train/runner.py) |
| Simulation and scoring | [Inference](infer.py), [trajectory error](evaluate.py) |

## Citation

```bibtex
@misc{huang2026trido,
  title  = {{TriDO}: Learning Neural Deformable Optimizers in Seconds},
  author = {Huang, Bangzhe and Liu, Ziming},
  year   = {2026},
  url    = {https://github.com/MetaCircleAI/TriDO}
}
```

TriDO builds on [Neural Deformable Optimizer](https://github.com/zhojyu/nedo)
by Zhou et al. Please acknowledge NeDO when using the simulation framework.
See [LICENSE](LICENSE) and [third-party notices](NOTICE).
