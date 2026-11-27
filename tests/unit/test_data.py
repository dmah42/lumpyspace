"""
Unit tests for the data helpers.
"""

import jax.numpy as jnp

from src.training.data import fibonacci_sphere, unique_rays


def test_unique_rays_reconstruct_every_supernova():
  directions = fibonacci_sphere(4)
  z = jnp.array([0.1, 0.2, 0.1, 0.3, 0.2, 0.1])
  direction = directions[jnp.array([0, 1, 0, 2, 1, 3])]

  ray_z, ray_dir, ray_index = unique_rays(z, direction)

  assert len(ray_z) == 4
  assert jnp.array_equal(ray_z[ray_index], z)
  assert jnp.array_equal(ray_dir[ray_index], direction)


def test_unique_rays_keeps_same_redshift_in_different_directions():
  directions = fibonacci_sphere(3)
  z = jnp.full(3, 0.5)

  ray_z, _, ray_index = unique_rays(z, directions)

  assert len(ray_z) == 3
  assert len(set(ray_index.tolist())) == 3
