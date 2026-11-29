"""
Verification test for the geodesic ray-tracer against analytic FLRW solutions.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from src.core.metric import MetricNN
from src.physics.geodesics import L_UNIT, get_luminosity_distance
from src.training.data import load_bao_data, load_pantheon_plus
from src.training.run import PRODUCTION
from src.training.trainer import step_data


def test_flrw_distance_match():
  """
  Verification of the Observational Link (Luminosity Distance in FLRW).

  Physical Principle: In a flat Einstein-de Sitter (EdS) universe, there is a
  well-known analytical relationship between a source's redshift (z) and its
  luminosity distance (dL). By integrating null geodesics backwards from an
  observer through a metric representing an EdS universe, we should recover
  this analytical distance.

  Verification Ritual:
  1. Define a background metric representing a flat, matter-dominated FLRW
     universe with H0=70.
  2. The metric must be aware of the characteristic scale L_UNIT (1000 Mpc).
  3. Use the `get_luminosity_distance` ray-tracer to numerically integrate
     light paths for redshifts z=0.1 and z=0.5.
  4. Compare the numerical results with the analytical EdS solution.

  Expected Outcome:
  - The numerical ray-tracer must match the analytical solution to within
    0.1%. The ray stops at the source redshift, so the remaining error is
    the solver's.
  """
  h0 = 70.0
  h0_mpc = h0 / 299792.458  # H0 in 1/Mpc
  t0 = (2.0 / 3.0) / h0_mpc  # Age of universe in EdS (Mpc)

  def flrw_eds_metric(coords):
    t, x, y, z = coords
    # PINN time is relative to today (t=1).
    # Global cosmic time is T = t0 + (t - 1.0) * L_UNIT
    # (Since c=1 in these units, and 1 coordinate unit = L_UNIT Mpc)
    cosmic_time = t0 + (t - 1.0) * L_UNIT
    # Ensure cosmic_time is positive
    cosmic_time = jnp.maximum(cosmic_time, 1e-6)
    a = jnp.power(cosmic_time / t0, 2.0 / 3.0)

    g = jnp.zeros((4, 4))
    g = g.at[0, 0].set(-1.0)
    g = g.at[1, 1].set(a**2)
    g = g.at[2, 2].set(a**2)
    g = g.at[3, 3].set(a**2)
    return g

  # Test redshifts
  for z_test in [0.1, 0.5]:
    dl_numeric, z_reached = get_luminosity_distance(
      flrw_eds_metric, z_test, direction=jnp.array([1.0, 0.0, 0.0])
    )
    assert (
      z_reached >= z_test
    ), f"ray did not reach z={z_test} (got {z_reached})"

    # Analytic dL for Einstein-de Sitter
    dl_analytic = (2.0 / h0_mpc) * (1.0 + z_test - jnp.sqrt(1.0 + z_test))

    print(f"\nz={z_test}")
    print(f"dL Numeric:  {dl_numeric:.4f} Mpc")
    print(f"dL Analytic: {dl_analytic:.4f} Mpc")

    rel_error = jnp.abs(dl_numeric - dl_analytic) / dl_analytic
    assert rel_error < 1e-3


def _noisy_production_start(scale: float, key: int) -> MetricNN:
  """
  The model a production run starts from, with Gaussian noise of standard
  deviation scale on every weight.
  """
  model_key, _ = jax.random.split(jax.random.PRNGKey(PRODUCTION.seed))
  params, static = eqx.partition(MetricNN(model_key), eqx.is_inexact_array)
  leaves, treedef = jax.tree_util.tree_flatten(params)
  keys = jax.random.split(jax.random.PRNGKey(key), len(leaves))
  noisy = [
    leaf + scale * jax.random.normal(k, leaf.shape, leaf.dtype)
    for leaf, k in zip(leaves, keys, strict=True)
  ]
  return eqx.combine(jax.tree_util.tree_unflatten(treedef, noisy), static)


@pytest.mark.parametrize("scale, key", [(0.01, 0), (0.01, 3), (0.03, 3)])
def test_low_redshift_rays_stop_on_network_geometries(scale, key):
  """
  The supernova rays below z = 0.03, traced through the production start
  with noise on its weights, which gives solves of a few steps. Every ray
  finds its stop, and the gradients of the distances and of the reached
  redshifts with respect to the weights are finite.
  """
  ray_z, ray_dir = step_data((load_pantheon_plus(), load_bao_data()))[:2]
  low = ray_z < 0.03
  ray_z, ray_dir = ray_z[low], ray_dir[low]
  params, static = eqx.partition(
    _noisy_production_start(scale, key), eqx.is_inexact_array
  )

  @eqx.filter_jit
  def outputs(params):
    metric = eqx.combine(params, static).fixed_scale()
    return jax.vmap(lambda z, d: get_luminosity_distance(metric, z, d))(
      ray_z, ray_dir
    )

  dl, z_reached = outputs(params)
  grads = [
    eqx.filter_jit(jax.grad(lambda p, i=i: jnp.sum(outputs(p)[i])))(params)
    for i in (0, 1)
  ]

  assert bool(jnp.all(jnp.isfinite(dl)))
  assert bool(jnp.all(jnp.isfinite(z_reached)))
  for grad in grads:
    leaves = jax.tree_util.tree_leaves(grad)
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves)
