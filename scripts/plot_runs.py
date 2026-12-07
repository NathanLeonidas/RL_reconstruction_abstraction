"""Plots the results of one or more DreamerV3 runs on a single figure.

Four panels, one line per run:
  1. episode score (line: mean of each evaluation, dots: training episodes);
  2. image reconstruction loss (train/loss/image, before the w weight);
  3. dynamics loss (train/loss/dyn, the KL: how much information the latent
     takes from the image);
  4. reward prediction loss (train/loss/rew).

It only reads `metrics.jsonl`, which DreamerV3 writes in every run folder
(the notebooks' runs on Google Drive included). Needs numpy and matplotlib.

Examples (from the repository root):
  # Colab, after mounting Drive: Lucas's two seed-0 runs
  !python scripts/plot_runs.py \
      /content/drive/MyDrive/INF8250AE_research_project/runs/vision_random_k16_w*_s0 \
      --out random_k16_s0.png

  # Mac, runs downloaded into a local folder
  python scripts/plot_runs.py runs/vision_* --out all_runs.png

Run names follow the notebooks' convention, e.g. vision_random_k16_w10.0_s0:
the colour shows w, the line style shows the seed (solid s0, dashed s1, ...).
"""

import argparse
import json
import pathlib
import re
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')  # Write a PNG, no window needed (works on Colab too).
import matplotlib.pyplot as plt
import numpy as np

# One fixed colour per w value, so that a given w keeps its colour in every
# figure, whatever runs are plotted (colour follows the value, not the order).
W_COLORS = {0.0: '#7a5af5', 0.1: '#00b894', 1.0: '#257de0', 10.0: '#f47230'}
OTHER_COLOR = '#6b6b6b'  # Any other w value.
SEED_STYLES = ['-', '--', ':', '-.']
TEXT, TEXT2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'

LOSSES = [
    ('train/loss/image', 'Image reconstruction loss (before the w weight)', True),
    ('train/loss/dyn', 'Dynamics loss (KL): information the latent keeps', False),
    ('train/loss/rew', 'Reward prediction loss', False),
]


def parse_name(name):
  """'vision_random_k16_w10.0_s0' -> (w=10.0, seed=0). None if not found."""
  w = re.search(r'_w([\d.]+)', name)
  seed = re.search(r'_s(\d+)', name)
  return (float(w.group(1)) if w else None,
          int(seed.group(1)) if seed else 0)


def read_metrics(run_dir):
  """Reads metrics.jsonl. If a run was resumed from a checkpoint, some steps
  appear twice: we keep the last value written for each (step, key)."""
  path = pathlib.Path(run_dir) / 'metrics.jsonl'
  values = defaultdict(dict)  # key -> {step: value}
  for line in path.read_text().splitlines():
    line = line.strip()
    if not line.endswith('}'):  # Last line may be half-written during a run.
      continue
    row = json.loads(line)
    for key, value in row.items():
      if key != 'step' and isinstance(value, (int, float)):
        values[key][row['step']] = value
  return {key: sorted(points.items()) for key, points in values.items()}


def split_scores(points):
  """Separates training and evaluation episodes.

  With `--script train_eval` and 4 envs, both are logged as `episode/score`.
  An evaluation runs the 4 eval envs at once, so its 4 episodes are logged at
  4 consecutive steps (e.g. 4001, 4002, 4003, 4004). Training episodes are
  isolated steps. Returns (training points, [(step, mean of one evaluation)]).
  """
  steps = [s for s, _ in points]
  in_group = [s > 0 and any(t != s and abs(t - s) <= 3 for t in steps)
              for s in steps]
  train = [p for p, g in zip(points, in_group) if not g]
  evals = defaultdict(list)
  for (step, score), g in zip(points, in_group):
    if g:
      evals[(step - 1) // 4 * 4].append(score)  # The 4 episodes of one eval.
  return train, sorted((s, float(np.mean(v))) for s, v in evals.items())


def style_axis(ax, title, ylabel, max_step):
  ax.set_title(title, loc='left', fontsize=11)
  ax.set_xlabel('environment steps')
  ax.set_ylabel(ylabel)
  ax.grid(color=GRID, lw=0.8)
  ax.set_axisbelow(True)
  for side in ('top', 'right'):
    ax.spines[side].set_visible(False)
  ax.set_xlim(0, max_step * 1.04)
  ax.xaxis.set_major_formatter(lambda x, _: f'{x / 1000:.0f}K')


def main():
  parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  parser.add_argument('runs', nargs='+', help='run folders (globs work)')
  parser.add_argument('--out', default='runs.png', help='output PNG file')
  parser.add_argument('--title', default=None, help='figure title')
  parser.add_argument('--last', type=int, default=15000,
                      help='summary: mean eval score over the last N steps')
  args = parser.parse_args()

  runs = []
  for run_dir in sorted(args.runs):
    run_dir = pathlib.Path(run_dir)
    if not (run_dir / 'metrics.jsonl').exists():
      print(f'Skipped (no metrics.jsonl): {run_dir}')
      continue
    w, seed = parse_name(run_dir.name)
    runs.append(dict(name=run_dir.name, w=w, seed=seed,
                     metrics=read_metrics(run_dir)))
  if not runs:
    raise SystemExit('No run folder with a metrics.jsonl was found.')

  plt.rcParams.update({
      'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': TEXT2,
      'xtick.color': TEXT2, 'ytick.color': TEXT2, 'axes.titlecolor': TEXT})
  fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
  title = args.title or ', '.join(sorted({re.sub(r'_w[\d.]+|_s\d+', '', r['name'])
                                          for r in runs}))
  fig.suptitle(title, color=TEXT, fontsize=12, x=0.02, ha='left')
  max_step = max(s for r in runs for k in r['metrics'] for s, _ in r['metrics'][k])

  print(f'{"run":40s} {"last step":>9s} {"final eval score":>17s}')
  handles = []
  for run in runs:
    color = W_COLORS.get(run['w'], OTHER_COLOR)
    style = SEED_STYLES[run['seed'] % len(SEED_STYLES)]
    label = f'w={run["w"]:g} s{run["seed"]}' if run['w'] is not None else run['name']
    m = run['metrics']

    # Panel 1: scores.
    ax = axes[0, 0]
    train, evals = split_scores(m.get('episode/score', []))
    if train:
      ax.scatter(*zip(*train), s=12, color=color, alpha=0.3, lw=0)
    if evals:
      xs, ys = zip(*evals)
      ax.plot(xs, ys, color=color, ls=style, lw=2, marker='o', ms=5,
              markeredgecolor='white', markeredgewidth=1.2)
      ax.annotate(label, (xs[-1], ys[-1]), xytext=(6, 0), va='center',
                  textcoords='offset points', color=TEXT, fontsize=9,
                  fontweight='bold')
      last_step = max(s for k in m for s, _ in m[k])
      final = [v for s, v in evals if s >= last_step - args.last]
      print(f'{run["name"]:40s} {last_step:9d} {np.mean(final):17.0f}')

    # Panels 2-4: losses.
    for ax, (key, _, _) in zip([axes[0, 1], axes[1, 0], axes[1, 1]], LOSSES):
      if m.get(key):
        ax.plot(*zip(*m[key]), color=color, ls=style, lw=2)
    handles.append(plt.Line2D([], [], color=color, ls=style, lw=2, label=label))

  style_axis(axes[0, 0], 'Episode score (line: mean of each evaluation, '
             'dots: training episodes)', 'score (max ~1000)', max_step)
  axes[0, 0].set_ylim(bottom=0)
  for ax, (_, loss_title, log) in zip([axes[0, 1], axes[1, 0], axes[1, 1]], LOSSES):
    style_axis(ax, loss_title, 'loss', max_step)
    if log:
      ax.set_yscale('log')

  fig.legend(handles=handles, loc='upper right', ncol=min(len(handles), 4),
             frameon=False, labelcolor=TEXT)
  fig.tight_layout(rect=(0, 0, 1, 0.95))
  fig.savefig(args.out, dpi=150, facecolor='white')
  print(f'Figure saved: {args.out}  (final eval score = mean of the '
        f'evaluations in the last {args.last} steps)')


if __name__ == '__main__':
  main()
