"""Unit tests for PixelDistractors (embodied/envs/distractors.py).

Run from the repository root (needs only numpy, elements and pytest):
  python -m pytest tests/test_pixel_distractors.py -q
"""

import importlib.util
import pathlib

import elements
import numpy as np
import pytest

# Load the module by path: importing the embodied package would pull in JAX.
_PATH = pathlib.Path(__file__).parents[1] / 'embodied/envs/distractors.py'
_spec = importlib.util.spec_from_file_location('distractors', _PATH)
distractors = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(distractors)

LENGTH = 50  # Episode length of the fake env.
GREY = 128   # Every pixel of the fake image, so that shifts are easy to read.


class FakeImageEnv:
  """Minimal embodied-style env whose observation is a uniform grey image."""

  obs_space = {
      'reward': elements.Space(np.float32),
      'is_first': elements.Space(bool),
      'is_last': elements.Space(bool),
      'is_terminal': elements.Space(bool),
      'image': elements.Space(np.uint8, (64, 64, 3)),
  }
  act_space = {
      'reset': elements.Space(bool),
      'action': elements.Space(np.float32, (1,), -1, 1),
  }

  def __init__(self):
    self.t = -1

  def step(self, action):
    self.t = 0 if action['reset'] or self.t >= LENGTH - 1 else self.t + 1
    return {
        'reward': np.float32(self.t), 'is_first': self.t == 0,
        'is_last': self.t == LENGTH - 1, 'is_terminal': False,
        'image': np.full((64, 64, 3), GREY, np.uint8),
    }


def rollout(env, steps):
  acts = [{'reset': i == 0, 'action': np.zeros(1, np.float32)}
          for i in range(steps)]
  return [env.step(a) for a in acts]


def images(kind, steps=100, k=8, seed=0, index=0, **kw):
  env = distractors.PixelDistractors(FakeImageEnv(), kind, k, seed, index, **kw)
  return env, np.stack([o['image'] for o in rollout(env, steps)])


@pytest.mark.parametrize('kind', distractors.KINDS)
def test_same_observation_space_and_image_format(kind):
  env, imgs = images(kind)
  assert env.obs_space == FakeImageEnv.obs_space  # No new key.
  assert imgs.dtype == np.uint8 and imgs.shape[1:] == (64, 64, 3)


@pytest.mark.parametrize('kind', distractors.KINDS)
def test_patches_show_the_vector_distractor_values(kind):
  # Small amplitude: no clipping, so the shift is exactly amplitude * value.
  amplitude = 5.0
  env, imgs = images(kind, k=10, seed=4, index=2, amplitude=amplitude)
  vector = distractors.Distractors(FakeImageEnv(), kind, 10, seed=4, index=2)
  values = np.stack([o['distractors'] for o in rollout(vector, len(imgs))])
  shift = imgs.astype(np.float32) - GREY
  for i in range(10):
    inside = env.owner == i
    assert inside.sum() == 8 * 8  # One full 8x8 cell per patch.
    patch = shift[:, inside, :]   # (steps, 64 pixels, 3 channels)
    assert np.all(patch == patch[:, :1, :1])  # Uniform on pixels and RGB.
    np.testing.assert_allclose(patch[:, 0, 0], amplitude * values[:, i],
                               atol=0.5)  # 0.5: rounding to integer pixels.
  assert np.all(shift[:, env.owner == 10, :] == 0)  # Outside: untouched.


def test_patch_positions_depend_only_on_the_seed():
  a = images('random', k=12, seed=1, index=0)[0].cells
  b = images('random', k=12, seed=1, index=3)[0].cells
  c = images('random', k=12, seed=2, index=0)[0].cells
  np.testing.assert_array_equal(a, b)
  assert not np.array_equal(a, c)
  assert len(set(a)) == 12  # Distinct cells, no overlap.


def test_full_grid_and_clipping():
  # patch 8 on 64x64: 64 cells, so k = 64 covers the whole image. With a large
  # amplitude, most pixels go past 0 or 255 and must be clipped.
  env, imgs = images('random', k=64, amplitude=1000.0)
  assert np.all(env.owner < 64)
  vector = distractors.Distractors(FakeImageEnv(), 'random', 64, seed=0)
  values = np.stack([o['distractors'] for o in rollout(vector, len(imgs))])
  expected = np.clip(np.round(GREY + 1000.0 * values), 0, 255)  # (steps, k)
  np.testing.assert_array_equal(imgs[:, :, :, 0], expected[:, env.owner])


def test_random_patches_change_every_step_constant_ones_do_not():
  rand = images('random')[1]
  const = images('constant')[1]
  assert not np.any(np.all(rand[1:] == rand[:-1], axis=(1, 2, 3)))
  assert np.all(const == const[0])


@pytest.mark.parametrize('kwargs', [
    dict(k=65),             # 65 patches > 64 cells of 8x8.
    dict(patch=7),          # 7 does not divide 64.
    dict(patch=0),
    dict(amplitude=0.0),
    dict(key='position'),   # No such image key.
    dict(kind='noise'),     # Checked by the parent class.
])
def test_invalid_arguments(kwargs):
  args = dict(kind='random', k=3, seed=0) | kwargs
  with pytest.raises(ValueError):
    distractors.PixelDistractors(FakeImageEnv(), **args)
