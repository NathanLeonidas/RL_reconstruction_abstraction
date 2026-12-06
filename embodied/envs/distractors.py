"""Task-irrelevant observation dimensions ("distractors").

Appends a vector n_t of k extra dimensions to every observation, under its own
key (default 'distractors'), so that x_t = [s_t ; n_t]. The distractors are
independent of the state, the actions and the reward: the task and the optimal
return are unchanged.

Types:
  random       n_t ~ N(0, 1), redrawn at every step.
  predictable  n_t^i = sqrt(2) * sin(omega_i * t + phi_i). The angular
               frequencies omega_i are drawn once per run (periods log-uniform
               in [period_min, period_max] steps); the phases phi_i are redrawn
               at the start of every episode; t is the step index within the
               episode. The sqrt(2) amplitude gives unit variance, like random.
  constant     Values drawn once per run from N(0, 1), fixed afterwards.

Seeding: the run-level quantities (omega for predictable, the values for
constant) depend only on `seed`, so every environment instance of a run (train
and eval) sees the same ones. The per-step randomness (random noise, episode
phases) also depends on `index`, so parallel environments get different
streams. Note that embodied creates train and eval envs with the same indices
0..n-1, so train env i and eval env i share that stream; this is harmless since
the distractors are independent of everything else.

Two ways of showing the same k values to the agent:
  Distractors        a separate vector key (proprio or vision configs);
  PixelDistractors   k square patches drawn on the image itself (vision
                     configs). See that class for the details.

This module deliberately imports only numpy and elements (not embodied, which
pulls in JAX), so it can be unit-tested without a GPU or dm_control.
"""

import functools

import elements
import numpy as np

KINDS = ('random', 'predictable', 'constant')

# Fixed salt so the distractor RNG streams never coincide with other users of
# the run seed.
_SALT = 0xD157


class Distractors:

  def __init__(
      self, env, kind, k, seed, index=0, key='distractors',
      period_min=10.0, period_max=100.0):
    if kind not in KINDS:
      raise ValueError(f'Unknown distractor type {kind!r}, expected {KINDS}.')
    if int(k) != k or k < 1:
      raise ValueError(f'Number of distractors must be a positive int: {k}')
    if key in env.obs_space:
      raise ValueError(f'Observation key {key!r} already exists.')
    if not 0 < period_min <= period_max:
      raise ValueError((period_min, period_max))
    self.env = env
    self.kind = kind
    self.k = int(k)
    self.key = key
    run_rng = np.random.default_rng([int(seed), _SALT])
    periods = np.exp(run_rng.uniform(
        np.log(period_min), np.log(period_max), self.k))
    self.omega = 2 * np.pi / periods
    self.constant = run_rng.standard_normal(self.k)
    self._rng = np.random.default_rng([int(seed), _SALT, int(index) + 1])
    self._t = 0
    self._phi = np.zeros(self.k)

  def __getattr__(self, name):
    if name.startswith('__'):
      raise AttributeError(name)
    return getattr(self.env, name)

  @functools.cached_property
  def obs_space(self):
    return {
        **self.env.obs_space,
        self.key: elements.Space(np.float32, (self.k,)),
    }

  @property
  def act_space(self):
    return self.env.act_space

  def step(self, action):
    obs = self.env.step(action)
    return {**obs, self.key: self._next_values(obs)}

  def _next_values(self, obs):
    """Advances the episode clock and returns the k values of this step.
    Shared with PixelDistractors, which shows the same values as patches."""
    if obs['is_first']:
      self._t = 0
      self._phi = self._rng.uniform(0, 2 * np.pi, self.k)
    else:
      self._t += 1
    return self._sample()

  def _sample(self):
    if self.kind == 'random':
      value = self._rng.standard_normal(self.k)
    elif self.kind == 'predictable':
      value = np.sqrt(2) * np.sin(self.omega * self._t + self._phi)
    else:
      value = self.constant
    return value.astype(np.float32)

  def close(self):
    return self.env.close()


class PixelDistractors(Distractors):
  """Shows the k distractor values as k patches drawn on the image.

  The vector version above gives the agent the k values as extra numbers. With
  image observations (`--configs dmc_vision`), we want the distractors to be
  in the pixels themselves, like a flickering light or a TV in the background.

  How the image is built
  ----------------------
  1. The image is cut into a grid of square cells of `patch` x `patch` pixels
     (64x64 image, patch 8 -> a grid of 8x8 = 64 cells).
  2. Once per run (from `seed` only), k distinct cells are drawn at random.
     They stay at the same place for the whole run and in every environment.
  3. At every step, we compute the same k values n_t as the vector version
     (random, predictable or constant; same seed -> same values), and patch i
     is made brighter or darker by `amplitude * n_t^i` on all three colour
     channels, then clipped to the valid pixel range [0, 255]:

       image[patch i] = clip(image[patch i] + amplitude * n_t^i, 0, 255)

  Why add instead of covering?
  ----------------------------
  An opaque square could hide the pole or the cart, which would change the
  task (the agent could no longer see the state). Adding a brightness shift
  keeps what is underneath visible, so the task and the optimal return stay
  the same, as with the vector distractors. Only clipping (very dark or very
  bright pixels) loses a little information.

  The image key and its shape are unchanged, so DreamerV3 sees an image of the
  same size; there is no new observation key. The patches are therefore part
  of the image reconstruction loss (`train/loss/image`): there is no separate
  distractor loss as with the vector version.

  Typical values: with amplitude 50 and n ~ N(0, 1), a patch moves by about
  +-50 grey levels (+-2 standard deviations: +-100) on a background of ~80.
  """

  def __init__(
      self, env, kind, k, seed, index=0, key='image', patch=8,
      amplitude=50.0, period_min=10.0, period_max=100.0):
    # Checks kind, k and the periods, and sets up the k values (see above).
    super().__init__(
        env, kind, k, seed, index,
        period_min=period_min, period_max=period_max)
    if key not in env.obs_space:
      raise ValueError(
          f'No image key {key!r} in the observations: use an image config '
          f'such as --configs dmc_vision. Keys: {list(env.obs_space)}')
    space = env.obs_space[key]
    if space.dtype != np.uint8 or len(space.shape) != 3:
      raise ValueError(f'{key!r} is not a uint8 image (H, W, C): {space}')
    height, width, _ = space.shape
    if int(patch) != patch or patch < 1 or height % patch or width % patch:
      raise ValueError(
          f'patch={patch} must divide the image size {height}x{width}.')
    rows, cols = height // int(patch), width // int(patch)
    if self.k > rows * cols:
      raise ValueError(
          f'k={self.k} patches do not fit in the {rows}x{cols} grid of '
          f'{patch}x{patch} cells; use a smaller patch or a smaller k.')
    if not amplitude > 0:
      raise ValueError(f'amplitude must be positive: {amplitude}')
    self.key = key  # The image key (the parent used it for the vector key).
    self.patch = int(patch)
    self.amplitude = float(amplitude)

    # Step 2: choose the k cells, once per run. This RNG stream only depends
    # on the seed (the per-env streams use index + 1 >= 1, never 0), so every
    # environment of the run puts the patches at the same place.
    layout_rng = np.random.default_rng([int(seed), _SALT, 0])
    self.cells = np.sort(layout_rng.choice(rows * cols, self.k, replace=False))

    # Precompute, for every pixel, which patch it belongs to: owner[y, x] is
    # the patch number i in 0..k-1, or k if the pixel is in no patch.
    self.owner = np.full((height, width), self.k, np.int64)
    for i, cell in enumerate(self.cells):
      row, col = divmod(int(cell), cols)  # cell number -> grid position
      y, x = row * self.patch, col * self.patch
      self.owner[y: y + self.patch, x: x + self.patch] = i

  @property
  def obs_space(self):
    return self.env.obs_space  # Same keys, same image shape.

  def step(self, action):
    obs = self.env.step(action)
    values = self._next_values(obs)  # The k values n_t of this step.
    # Brightness shift of every pixel: amplitude * n_t^i inside patch i, and
    # 0 outside the patches. We append a 0 at position k so that
    # shifts[owner] reads 0 for the pixels whose owner is k (no patch).
    shifts = np.append(self.amplitude * values, 0.0)[self.owner]  # (H, W)
    image = obs[self.key].astype(np.float32) + shifts[:, :, None]  # all RGB
    image = np.clip(np.round(image), 0, 255).astype(np.uint8)
    return {**obs, self.key: image}
