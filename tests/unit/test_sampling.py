"""
Unit tests for the collocation-point sampler.
"""

import jax
import jax.numpy as jnp
import pytest

from src.training.sampling import (
  N_ACTIVE,
  N_CMB,
  N_INACTIVE,
  sample_ball,
  sample_cube,
)

CENTRE = jnp.array([0.3, -0.2, 0.1])


def _radius(coords, centre):
  return jnp.linalg.norm(coords[:, 1:4] - centre, axis=1)


def _time_space_correlation(coords, k):
  t = coords[:, 0] - jnp.mean(coords[:, 0])
  x = coords[:, k] - jnp.mean(coords[:, k])
  return float(jnp.sum(t * x) / jnp.sqrt(jnp.sum(t**2) * jnp.sum(x**2)))


def test_cube_points_lie_in_their_time_range_and_cube():
  coords = sample_cube(jax.random.PRNGKey(0), 500, (-2.0, 0.5), (-0.5, 0.25))

  assert coords.shape == (500, 4)
  assert float(coords[:, 0].min()) >= -2.0
  assert float(coords[:, 0].max()) <= 0.5
  assert float(coords[:, 1:4].min()) >= -0.5
  assert float(coords[:, 1:4].max()) <= 0.25


def test_ball_points_lie_in_their_time_range_and_ball():
  coords = sample_ball(jax.random.PRNGKey(1), 500, (0.0, 1.0), CENTRE, 0.4)

  assert coords.shape == (500, 4)
  assert float(coords[:, 0].min()) >= 0.0
  assert float(coords[:, 0].max()) <= 1.0
  assert float(_radius(coords, CENTRE).max()) <= 0.4 + 1e-6


def test_ball_radius_is_uniform():
  coords = sample_ball(jax.random.PRNGKey(2), 20000, (0.0, 1.0), CENTRE, 0.5)
  r = _radius(coords, CENTRE)

  assert float(jnp.median(r)) == pytest.approx(0.25, abs=0.01)
  assert float(jnp.mean(r < 0.2)) == pytest.approx(0.4, abs=0.01)


def test_ball_directions_are_isotropic():
  coords = sample_ball(jax.random.PRNGKey(3), 20000, (0.0, 1.0), CENTRE, 0.5)
  offset = coords[:, 1:4] - CENTRE
  unit = offset / _radius(coords, CENTRE)[:, None]

  assert jnp.allclose(jnp.mean(unit, axis=0), 0.0, atol=0.02)
  assert jnp.allclose(jnp.mean(unit**2, axis=0), 1.0 / 3.0, atol=0.01)


@pytest.mark.parametrize(
  "draw",
  [
    lambda key: sample_cube(key, 20000, (-4.0, -3.99)),
    lambda key: sample_ball(key, 20000, (0.0, 1.0), CENTRE, 0.5),
  ],
)
def test_time_and_space_are_drawn_independently(draw):
  coords = draw(jax.random.PRNGKey(4))

  for k in range(1, 4):
    assert abs(_time_space_correlation(coords, k)) < 0.03


def test_cmb_slice_matches_the_box_spatial_density():
  # Both cover the same cube, so equal counts are equal points per unit
  # volume.
  assert N_CMB == N_ACTIVE + N_INACTIVE
