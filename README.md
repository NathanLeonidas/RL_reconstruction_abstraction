# How Much Should a World Model Reconstruct?

**Reconstruction Weight versus Task-Irrelevant Observations in DreamerV3**

Research project for **INF8250AE — Reinforcement Learning**, Polytechnique Montréal (Fall 2026).

**Authors:** Antoine Deckers, Romain Haessler, Nathan Lewy, and Lucas Silva.

## About the project

World models allow reinforcement learning agents to simulate future trajectories using learned representations of their environments. However, reconstructing observations may require the model to learn task-irrelevant information, potentially affecting its performance and sample efficiency.

This project investigates **how observation reconstruction influences DreamerV3's learning performance when observations contain irrelevant information**.

## Quickstart

To get started from inside a **Google Colab notebook** (runtime `2026.07`,
Python 3.12: `dm_control`/`labmaze` do not build on Python 3.13), run:

```
!git clone https://github.com/NathanLeonidas/RL_reconstruction_abstraction.git
%cd /content/RL_reconstruction_abstraction
!grep -v -E '^(ale_py|autorom)' requirements.txt > requirements_colab.txt
!pip install -U -r requirements_colab.txt
!pip install dm_control
!apt-get install -y -qq libosmesa6 libgl1-mesa-glx
```

## Approach

We will modify DreamerV3's prediction loss by introducing a weight $w$ on its observation reconstruction term. We will then compare different values of $w$ while adding varying numbers of **random, predictable, or constant distractors** to the agent's observations.

Our primary environment will be **Cartpole Swingup** from the [DeepMind Control Suite](https://github.com/google-deepmind/dm_control), with additional environments considered if resources allow. We plan to train lightweight DreamerV3 models from scratch and evaluate performance and sample efficiency across multiple random seeds.

## Distractors

| Parameter | Flag | Default |
|---|---|---|
| Distractor type | `--distractors.type` | `none` (`random`, `predictable`, `constant`) |
| Number of distractors `k` | `--distractors.k` | `0` |
| Sinusoid periods (predictable) | `--distractors.period_min/max` | `10` / `100` steps |
| Where they appear | `--distractors.target` | `vector` (`image`) |
| Patch side in pixels (image) | `--distractors.patch` | `8` |
| Brightness change per unit (image) | `--distractors.amplitude` | `50.0` |

With `target: vector`, the distractors are a separate observation key, so
their reconstruction loss is logged on its own as `train/loss/distractors`.

With `target: image` (needs an image config, e.g. `--configs dmc_vision`), the
same k values are drawn on the image as k square patches at fixed random
places: patch i gets brighter or darker by `amplitude * value_i`. The patches
are added to the image rather than covering it, so the cart and the pole stay
visible and the task is unchanged. They are part of `train/loss/image`.
With the default `patch: 8`, a 64x64 image has 64 cells, so `k` goes from 1
to 64 (64 = the whole image).

```
python dreamerv3/main.py --configs dmc_vision --task dmc_cartpole_swingup \
    --distractors.type random --distractors.k 16 --distractors.target image ...
```

The distractors are seeded by `--seed`. See
[embodied/envs/distractors.py](embodied/envs/distractors.py) for the exact
definitions and seeding.

## Running experiments

Two scripts wrap `dreamerv3/main.py`, so that everyone runs with exactly the
same settings. Run them from the repository root.

### Installation

- **Colab (GPU, for the real runs):** follow the [Quickstart](#quickstart).
- **Mac (CPU, to try things):** Python 3.11 or 3.12 (`dm_control` and
  `jax==0.4.33` do not install on newer versions), without the CUDA packages:

  ```
  uv venv --python 3.11 ~/venvs/dreamerv3
  grep -v -E '^(ale_py|autorom|jax\[cuda12\]|nvidia-cuda-nvcc)' requirements.txt > requirements_mac.txt
  uv pip install --python ~/venvs/dreamerv3/bin/python -r requirements_mac.txt jax==0.4.33 jaxlib==0.4.33 dm_control pytest
  source ~/venvs/dreamerv3/bin/activate
  ```

### One run: `scripts/run_experiment.py`

Every run uses the same fixed setting: images (`dmc_vision`), distractors
drawn on the image, 100K steps, `train_ratio` 64, batches of 4 x 32 (see
`SETTINGS` in the script). Only w, the distractors and the seed change.

```
python scripts/run_experiment.py --w 0.5 --distractors random --k 16 --seed 0
```

On Colab, run the same line with `!` in front, from the repository folder.

| Option | Meaning | Default |
|---|---|---|
| `--w` | reconstruction weight (`agent.loss_scales.rec`) | `1.0` |
| `--distractors` | `none`, `random`, `predictable`, `constant` | `none` |
| `--k` | number of distractor patches (1 to 64) | `0` without distractors, `16` otherwise |
| `--seed` | random seed | `0` |
| `--steps` | fewer steps for a quick test only (not a result) | `100000` |
| `--outdir` | folder for the run folders (on Colab, put it in Google Drive) | `runs/` |
| `--dry-run` | print the DreamerV3 command without running it | |

The script picks the MuJoCo rendering backend (`glfw` on macOS, `osmesa` on
Linux) and the device (CPU on macOS, GPU elsewhere). It uses DreamerV3's
`train` script, because `train_eval` logs evaluation episodes under the same
name as training episodes. Running the same command again resumes the run
from its last checkpoint.

Each run gets its own folder, named after its settings, e.g.
`runs/w0.5_random_k16_s0/` (a quick test gets a suffix, e.g. `_steps1000`).
Besides DreamerV3's own files (`config.yaml`, `metrics.jsonl`,
`scores.jsonl`, `ckpt/`, and the videos in `scope/`), it contains:

- `scores.csv`: `step, score` of every finished episode;
- `losses.csv`: every loss term during training (`image`, `rew`, `con`,
  `dyn`, `rep`, ...);
- `summary.json`: the settings, the final score (mean of the last 5
  episodes) and the duration.

## Tests

Unit tests of the distractor wrappers and of the run script (need only
`numpy`, `elements`, `pytest`):

```
python -m pytest tests/ -q
```

## References

- [DreamerV3 paper](https://arxiv.org/abs/2301.04104) and [official implementation](https://github.com/danijar/dreamerv3)
- [TD-MPC](https://proceedings.mlr.press/v162/hansen22a.html)
- [Policy-Shaped Prediction](https://arxiv.org/abs/2412.05766)

*Status: research project in development.*
