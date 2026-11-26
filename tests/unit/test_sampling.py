"""
Unit tests for the collocation-point sampler.
"""

import jax
import jax.numpy as jnp
import pytest

from src.training.sampling import (
  N_ACTIVE,
  N_INACTIVE,
  N_OBSERVER,
  OBSERVER_RADIUS,
  T_ACTIVE,
  T_INACTIVE,
  T_OBSERVER,
  sample_efe_coords,
  sample_observer_coords,
)


def _radius(coords):
  return jnp.linalg.norm(coords[:, 1:4], axis=1)


def test_observer_tier_lies_in_the_late_ball():
  coords = sample_observer_coords(jax.random.PRNGKey(0))

  assert coords.shape == (N_OBSERVER, 4)
  assert float(coords[:, 0].min()) >= T_OBSERVER[0]
  assert float(coords[:, 0].max()) <= T_OBSERVER[1]
  assert float(_radius(coords).max()) <= OBSERVER_RADIUS + 1e-6


def test_observer_tier_radius_is_uniform():
  coords = sample_observer_coords(jax.random.PRNGKey(1), n=20000)
  r = _radius(coords)

  assert float(jnp.median(r)) == pytest.approx(OBSERVER_RADIUS / 2, abs=0.01)
  assert float(jnp.mean(r < 0.2)) == pytest.approx(0.4, abs=0.01)


def test_observer_tier_directions_are_isotropic():
  coords = sample_observer_coords(jax.random.PRNGKey(2), n=20000)
  unit = coords[:, 1:4] / _radius(coords)[:, None]

  assert jnp.allclose(jnp.mean(unit, axis=0), 0.0, atol=0.02)
  assert jnp.allclose(jnp.mean(unit**2, axis=0), 1.0 / 3.0, atol=0.01)


def test_efe_coords_are_the_box_followed_by_the_observer_tier():
  coords = sample_efe_coords(jax.random.PRNGKey(3))
  n_box = N_ACTIVE + N_INACTIVE
  active = coords[:N_ACTIVE]
  inactive = coords[N_ACTIVE:n_box]
  observer = coords[n_box:]

  assert coords.shape == (n_box + N_OBSERVER, 4)
  assert float(active[:, 0].min()) >= T_ACTIVE[0]
  assert float(active[:, 0].max()) <= T_ACTIVE[1]
  assert float(inactive[:, 0].min()) >= T_INACTIVE[0]
  assert float(inactive[:, 0].max()) <= T_INACTIVE[1]
  assert float(jnp.abs(coords[:n_box, 1:4]).max()) <= 1.0
  assert float(observer[:, 0].min()) >= T_OBSERVER[0]
  assert float(_radius(observer).max()) <= OBSERVER_RADIUS + 1e-6
