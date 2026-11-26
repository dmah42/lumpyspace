"""
Collocation points for the field equations, the energy conditions and the
CMB boundary.

Coordinates follow a = 1/(1+z), t = 5a - 4, so t = 1 is today and t = -4 is
recombination. The box covers [-1, 1]^3 in space in two time tiers. A third
tier sits around the observer at late times, where every supernova ray
starts, so the physics terms check the metric there as densely as the
supernova term uses it. The CMB boundary is a narrow slice at the start of
the box, sampled as densely in space as the box.

Every set is drawn by sample_cube or sample_ball. Both take time uniform in
a range and space from a separate key, so the sets differ only in their
stated parameters.
"""

import jax
import jax.numpy as jnp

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

# CMB boundary slice at recombination. Its 1000 points match the box's 1000
# in the same [-1, 1]^3, so a localised lump at the boundary is as likely to
# be sampled as one in the box.
N_CMB = 1000
T_CMB = (-4.0, -3.99)


def _sample_t(
  key: jax.Array, n: int, t_range: tuple[float, float]
) -> jnp.ndarray:
  return jax.random.uniform(key, (n, 1), minval=t_range[0], maxval=t_range[1])


def sample_cube(
  key: jax.Array,
  n: int,
  t_range: tuple[float, float],
  bounds: tuple[float, float] = SPATIAL_BOX,
) -> jnp.ndarray:
  """
  n points with t uniform in t_range and space uniform in the cube
  bounds^3, shape (n, 4).
  """
  k_t, k_space = jax.random.split(key)
  space = jax.random.uniform(
    k_space, (n, 3), minval=bounds[0], maxval=bounds[1]
  )
  return jnp.concatenate([_sample_t(k_t, n, t_range), space], axis=1)


def sample_ball(
  key: jax.Array,
  n: int,
  t_range: tuple[float, float],
  centre: jnp.ndarray,
  radius: float,
) -> jnp.ndarray:
  """
  n points with t uniform in t_range and space in the ball of the given
  radius around centre, shape (n, 4). The distance from the centre is
  uniform in [0, radius] and the direction uniform on the sphere, so the
  density falls as r^-2.
  """
  k_t, k_space = jax.random.split(key)
  k_r, k_dir = jax.random.split(k_space)
  r = jax.random.uniform(k_r, (n, 1), minval=0.0, maxval=radius)
  direction = jax.random.normal(k_dir, (n, 3))
  direction = direction / jnp.linalg.norm(direction, axis=1, keepdims=True)
  space = centre + r * direction
  return jnp.concatenate([_sample_t(k_t, n, t_range), space], axis=1)
