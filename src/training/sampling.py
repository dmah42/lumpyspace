"""
Collocation points for the field equations and the energy conditions.

Coordinates follow a = 1/(1+z), t = 5a - 4, so t = 1 is today and t = -4 is
recombination. The box covers [-1, 1]^3 in space in two time tiers. A third
tier sits around the observer at late times, where every supernova ray
starts, so the physics terms check the metric there as densely as the
supernova term uses it.
"""

import jax
import jax.numpy as jnp

from src.core.metric import OBSERVER_COORDS

# Supernova era, t in [-2.5, 1]: span 3.5, about 228 points per unit t.
N_ACTIVE = 800
T_ACTIVE = (-2.5, 1.0)

# Deep past, t in [-3.99, -2.5]: span 1.49, about 134 points per unit t.
N_INACTIVE = 200
T_INACTIVE = (-3.99, -2.5)

SPATIAL_BOX = (-1.0, 1.0)

# Around the observer: t in [0, 1] is z <= 0.25. The distance from the
# observer's spatial position is uniform in [0, 0.5], so the density falls as
# r^-2 and about 80 of the 200 points lie within 0.2 Gpc.
N_OBSERVER = 200
T_OBSERVER = (0.0, 1.0)
OBSERVER_RADIUS = 0.5


def sample_box_coords(key: jax.Array) -> jnp.ndarray:
  """
  The two time tiers over the spatial box, shape (N_ACTIVE + N_INACTIVE, 4).
  """
  k_active, k_inactive, k_space = jax.random.split(key, 3)
  t_active = jax.random.uniform(
    k_active, (N_ACTIVE, 1), minval=T_ACTIVE[0], maxval=T_ACTIVE[1]
  )
  t_inactive = jax.random.uniform(
    k_inactive, (N_INACTIVE, 1), minval=T_INACTIVE[0], maxval=T_INACTIVE[1]
  )
  t = jnp.concatenate([t_active, t_inactive], axis=0)
  space = jax.random.uniform(
    k_space,
    (N_ACTIVE + N_INACTIVE, 3),
    minval=SPATIAL_BOX[0],
    maxval=SPATIAL_BOX[1],
  )
  return jnp.concatenate([t, space], axis=1)


def sample_observer_coords(key: jax.Array, n: int = N_OBSERVER) -> jnp.ndarray:
  """
  Points around the observer's spatial position at late times, shape (n, 4).
  The radius is uniform in [0, OBSERVER_RADIUS] and the direction uniform on
  the sphere.
  """
  k_t, k_r, k_dir = jax.random.split(key, 3)
  t = jax.random.uniform(
    k_t, (n, 1), minval=T_OBSERVER[0], maxval=T_OBSERVER[1]
  )
  r = jax.random.uniform(k_r, (n, 1), minval=0.0, maxval=OBSERVER_RADIUS)
  direction = jax.random.normal(k_dir, (n, 3))
  direction = direction / jnp.linalg.norm(direction, axis=1, keepdims=True)
  space = OBSERVER_COORDS[1:] + r * direction
  return jnp.concatenate([t, space], axis=1)


def sample_efe_coords(key: jax.Array) -> jnp.ndarray:
  """
  The collocation points of one step: the box tiers followed by the observer
  tier, shape (N_ACTIVE + N_INACTIVE + N_OBSERVER, 4). The physics terms
  average over all of them together.
  """
  k_box, k_observer = jax.random.split(key)
  return jnp.concatenate(
    [sample_box_coords(k_box), sample_observer_coords(k_observer)], axis=0
  )
