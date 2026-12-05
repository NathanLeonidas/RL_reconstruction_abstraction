"""Run ONE DreamerV3 experiment on Cartpole Swingup from images, with simple options.

Why this file exists
--------------------
DreamerV3 is started with dreamerv3/main.py and a long list of flags
(config, task, w, distractors, seed, training budget, rendering, logdir...).
Typing them by hand for every run is slow and easy to get wrong, and every
team member must use exactly the same settings for the results to be
comparable. This script is a thin wrapper around dreamerv3/main.py:

  - you give it only what our experiments change (w, distractors, k, seed);
  - everything else is ONE fixed setting (SETTINGS below), the same for every
    run, so that the learning curves (sample efficiency) can be compared;
  - it builds the full DreamerV3 command, with the right device and
    rendering for your machine (Mac or Colab), and runs it;
  - when the run ends, it writes small, easy-to-read files for the analysis
    (scores.csv, losses.csv, summary.json).

As asked by our supervisor, the agent sees images (`dmc_vision`) and the
distractors are drawn on the image (`--distractors.target image`, see
embodied/envs/distractors.py). It does not change DreamerV3 itself.

Usage (from the repository root, or with `!` in a Colab cell)
-------------------------------------------------------------
  # A real run
  python scripts/run_experiment.py --w 0.5 --distractors random --k 16 --seed 3

  # A short test that everything works (NOT a result: too few steps)
  python scripts/run_experiment.py --distractors random --steps 1000

  # Show the DreamerV3 command without running it
  python scripts/run_experiment.py --w 0.1 --dry-run

  # From Python or a notebook cell, the output is shown in the cell:
  run_experiment.main(['--w', '0.5', '--distractors', 'random'])

Running the same command again resumes the run from its last checkpoint.

What you get, in runs/<run name>/ (e.g. runs/w0.5_random_k16_s3/)
-----------------------------------------------------------------
  config.yaml, metrics.jsonl, scores.jsonl, ckpt/   written by DreamerV3
  scope/         videos: real images, reconstructions, imagined rollouts
  scores.csv     one row per finished episode: step, score
  losses.csv     the loss terms during training: image reconstruction,
                 reward, continue, KL (dyn, rep)...
  summary.json   the settings, the final score and the run duration
"""

import argparse
import csv
import json
import os
import pathlib
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[1] # get to the repository root
TASK = 'dmc_cartpole_swingup'

# The ONE setting used by every run: only w, the distractors and the seed
# change between runs, so that the curves are comparable. These values are the
# ones of the team notebook (local_runs/collab.ipynb). Everything else is the
# official DreamerV3 `dmc_vision` config (dreamerv3/configs.yaml).
#   steps        number of environment steps (the x-axis of our curves)
#   train_ratio  replayed steps trained on per environment step. This is what
#                makes DreamerV3 slow.
#   envs         environments that collect data in parallel
#   batch_size, batch_length   training batch: 4 sequences of 32 steps
#   log_every    seconds between two writes of the training metrics (losses)
#   patch        side (pixels) of a distractor patch: a 64x64 image has
#                (64 / 8)^2 = 64 cells, so k goes from 1 to 64
SETTINGS = dict(
    steps=100_000, train_ratio=64, envs=1, batch_size=4, batch_length=32,
    log_every=10, patch=8)

DISTRACTOR_TYPES = ('none', 'random', 'predictable', 'constant')


def parse_args(argv=None):
  """
  Read the different settings to try from the command line.
  choices define the allowed values for each argument. 
  default defines the default value if the argument is not provided.
  :return: the parsed arguments as a Namespace object. -> args.w ; args.distractors ; args.k ; args.seed ; args.steps ; args.device ; args.outdir ; args.dry_run
  """
  parser = argparse.ArgumentParser(
      description='Run one DreamerV3 experiment on Cartpole Swingup.')
  parser.add_argument('--w', type=float, default=1.0,
                      help='reconstruction weight (1 = standard DreamerV3)')
  parser.add_argument('--distractors', choices=DISTRACTOR_TYPES,
                      default='none', help='type of distractors')
  parser.add_argument('--k', type=int, default=None,
                      help='number of distractor patches, 1 to 64 '
                           '(0 if --distractors none, 16 by default otherwise)')
  parser.add_argument('--seed', type=int, default=0)
  parser.add_argument('--steps', type=int, default=SETTINGS['steps'],
                      help='number of steps; change it only for quick tests')
  parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'),
                      default='auto',
                      help='auto = cpu on macOS, cuda (GPU) elsewhere')
  parser.add_argument('--outdir', default=str(REPO / 'runs'),
                      help='folder that will contain the run folder')
  parser.add_argument('--dry-run', action='store_true',
                      help='print the DreamerV3 command and stop')
  args = parser.parse_args(argv)

  # k defaults to 0 without distractors, and must be > 0 with them.
  if args.k is None:
    args.k = 0 if args.distractors == 'none' else 16
  if (args.distractors == 'none') != (args.k == 0):
    parser.error('use --k 0 with --distractors none, and --k > 0 otherwise')
  cells = (64 // SETTINGS['patch']) ** 2  # patches that fit in a 64x64 image
  if args.k > cells:
    parser.error(f'--k {args.k}: at most {cells} patches fit in the image')
  return args


def run_name(args):
  """Folder name of a run, e.g. w0.5_random_k16_s3.
  Built from the arguments, so that the same settings always produce the same
  folder name. A test with fewer steps gets a suffix (e.g. _steps1000):
  otherwise it would share the folder of the real run, which would then resume
  the test checkpoint instead of starting from scratch.
  """
  name = f'w{args.w:g}_{args.distractors}_k{args.k}_s{args.seed}'
  if args.steps != SETTINGS['steps']:
    name += f'_steps{args.steps}'
  return name


def build_command(args, logdir):
  """The full dreamerv3/main.py command for these settings, as a list."""
  device = args.device
  if device == 'auto':
    device = 'cpu' if sys.platform == 'darwin' else 'cuda' #darwin for macoS

  command = [
      sys.executable, '-u',  # Python interpreter; -u = print lines immediately
      str(REPO / 'dreamerv3' / 'main.py'),  # DreamerV3 main.py
      '--configs', 'dmc_vision',      # official config, image observations
      '--task', TASK,
      '--script', 'train',            # see the note below
      '--agent.loss_scales.rec', str(args.w),
      '--distractors.type', args.distractors,
      '--distractors.k', str(args.k),
      '--distractors.target', 'image',     # drawn on the image
      '--distractors.patch', str(SETTINGS['patch']),
      '--seed', str(args.seed),
      '--run.steps', str(args.steps),
      '--run.train_ratio', str(SETTINGS['train_ratio']),
      '--run.envs', str(SETTINGS['envs']),
      '--batch_size', str(SETTINGS['batch_size']),
      '--batch_length', str(SETTINGS['batch_length']),
      '--run.log_every', str(SETTINGS['log_every']),
      '--jax.compute_dtype', 'float32',  # as in the team notebook
      '--logger.outputs', 'jsonl', 'scope',  # metrics + videos
      '--logdir', str(logdir),
  ]
  # Note: we use the `train` script rather than `train_eval` because
  # `train_eval` logs evaluation episodes under the same name as training
  # episodes (`episode/score`), so the two cannot be told apart afterwards.
  if device == 'cpu':
    command += ['--jax.platform', 'cpu', '--jax.prealloc', 'False']
  return command


def rendering_env():
  """Environment variables for MuJoCo rendering (DreamerV3 renders frames
  even when the agent only sees the state). Macs use glfw, Linux machines
  without a screen (Colab) use osmesa."""
  env = dict(os.environ)
  if sys.platform == 'darwin':
    env.setdefault('MUJOCO_GL', 'glfw')
  else:
    env.setdefault('MUJOCO_GL', 'osmesa')
    env.setdefault('PYOPENGL_PLATFORM', 'osmesa')
  return env


def read_jsonl(path):
  """Lines of a .jsonl file as dicts. A line cut in the middle (run stopped
  while writing) is skipped."""
  rows = []
  if path.exists():
    for line in path.read_text().splitlines():
      try:
        rows.append(json.loads(line)) #json.loads() parses a JSON string and returns a Python object (dict here).
      except json.JSONDecodeError:
        pass
  return rows


def export_results(logdir, args, duration_min, returncode):
  """Write scores.csv, losses.csv and summary.json in the run folder."""
  # Episode scores: one row per finished episode.
  scores = [(row['step'], row['episode/score'])
            for row in read_jsonl(logdir / 'scores.jsonl')
            if 'episode/score' in row]
  with (logdir / 'scores.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['step', 'score'])
    writer.writerows(scores)

  # Loss terms. metrics.jsonl has one line per logging moment, with dozens of
  # metrics (speed, memory, losses...). Example of one line:
  #   {"step": 840, "fps/train": 1091.9,
  #    "train/loss/position": 3.02, "train/loss/distractors": 13.9, ...}
  # We keep only the losses (names starting with 'train/loss/'), without
  # that prefix. The line above becomes:
  #   {"step": 840, "position": 3.02, "distractors": 13.9, ...}
  prefix = 'train/loss/'
  losses = []  # one dict per logging moment
  for row in read_jsonl(logdir / 'metrics.jsonl'):
    terms = {}
    for key, value in row.items():
      if key.startswith(prefix):
        short_name = key[len(prefix):]  # 'train/loss/position' -> 'position'
        terms[short_name] = value
    if terms:  # some lines contain no loss at all (e.g. only episode scores)
      losses.append({'step': row['step'], **terms})  # ** copies all of terms

  # Columns of the CSV file: 'step' first, then every loss name that appears
  # in at least one line, in alphabetical order. A set keeps each name once.
  names = set()
  for row in losses:
    names.update(row.keys())  # add the names of this line to the set
  names.discard('step')       # 'step' is added separately, as first column
  columns = ['step'] + sorted(names)
  # e.g. ['step', 'con', 'distractors', 'dyn', 'position', 'rep', 'rew', ...]

  # Write the file: a header line with the column names, then one line per
  # logging moment. DictWriter matches each value to its column by name.
  with (logdir / 'losses.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, columns)
    writer.writeheader()
    writer.writerows(losses)

  # Summary. The final score is the mean of the last 5 episodes, which is
  # less noisy than the very last one.
  last = [score for _, score in scores[-5:]]
  summary = dict(
      run=run_name(args), task=TASK, w=args.w,
      distractors=args.distractors, k=args.k, seed=args.seed,
      steps=scores[-1][0] if scores else 0,
      episodes=len(scores),
      final_score=sum(last) / len(last) if last else None,
      duration_min=round(duration_min, 1),
      finished=returncode == 0)
  (logdir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
  return summary


def stream(command):
  """Runs the command and prints its output line by line.

  We print each line from Python instead of letting DreamerV3 write to the
  terminal directly: in Jupyter or Colab, the output of a subprocess that
  writes directly to the terminal does not appear in the cell, while Python
  prints do. Returns the exit code (0 = success).
  """
  process = subprocess.Popen(
      command, env=rendering_env(), cwd=REPO, text=True, bufsize=1,
      stdout=subprocess.PIPE, stderr=subprocess.STDOUT)  # errors too
  try:
    for line in process.stdout:
      print(line, end='', flush=True)
  except KeyboardInterrupt:  # stop button of the notebook, or Ctrl+C
    process.terminate()      # the last checkpoint lets the run resume
  return process.wait()


def main(argv=None):
  args = parse_args(argv)
  logdir = pathlib.Path(args.outdir).resolve() / run_name(args)
  command = build_command(args, logdir)
  print('Run folder:', logdir)
  print('Command:', ' '.join(command))
  if args.dry_run:
    return 0

  start = time.time()
  returncode = stream(command)  # Non-zero if the DreamerV3 run crashes.
  summary = export_results(logdir, args, (time.time() - start) / 60,
                           returncode)
  print(json.dumps(summary, indent=2))
  if returncode != 0:
    print(f'DreamerV3 stopped with an error (code {returncode}). '
          'Run the same command again to resume.')
  return returncode


if __name__ == '__main__':
  sys.exit(main())
