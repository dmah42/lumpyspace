"""
Traces one supernova ray through a checkpoint's metric and prints what the
ray tracer's ODE solver saw at each accepted step.

  python -m scripts.trace_ray --ray 1463 [checkpoints/pinn_metric_failed.eqx]

--ray indexes the distinct rays of step_data, the order the training step
traces them in and scripts.replay_failed_step reports them in. It claims the
GPU unless run with JAX_PLATFORMS=cpu.

The solve is the production one, saving every accepted step. Per step it
prints the affine parameter and step size, the coordinates, k^t, g_00 and
det g, the largest Christoffel symbol, the redshift, the largest
deviation-vector component, the largest component of the vector field, and
whether the state is finite. It ends with how the ray stopped and whether the
gradients of its distance and reached redshift are finite.
"""

import argparse

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from src.core.metric import MetricNN
from src.core.tensors import christoffel_symbols
from src.physics.geodesics import (
  DOMAIN_EDGE_T,
  L_MAX,
  _integrate_geodesic,
  bundle_initial_state,
  geodesic_deviation_system,
  get_luminosity_distance,
  get_redshift,
)
from src.training.data import load_bao_data, load_pantheon_plus
from src.training.trainer import step_data

DEFAULT_PATH = "checkpoints/pinn_metric_failed.eqx"


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("path", nargs="?", default=DEFAULT_PATH)
  parser.add_argument("--ray", type=int, required=True)
  options = parser.parse_args()

  model = eqx.tree_deserialise_leaves(
    options.path, MetricNN(jax.random.PRNGKey(0))
  )
  ray_z, ray_dir = step_data((load_pantheon_plus(), load_bao_data()))[:2]
  z_target, direction = ray_z[options.ray], ray_dir[options.ray]
  metric = model.fixed_scale()

  initial_ray, initial_state = bundle_initial_state(metric, direction)
  production, sol = (
    _integrate_geodesic(
      metric,
      initial_state,
      L_MAX,
      jnp.asarray(z_target),
      saveat=saveat,
      throw=False,
    )
    for saveat in (None, diffrax.SaveAt(t0=True, steps=True))
  )
  args = (metric, jax.jacfwd(metric), initial_state[:8], z_target, False)

  def diagnose(state):
    coords, k = state[:4], state[4:8]
    g = metric(coords)
    gamma = christoffel_symbols(
      jnp.linalg.inv(g + jnp.eye(4) * 1e-12), jax.jacfwd(metric)(coords)
    )
    flow = geodesic_deviation_system(0.0, state, args)
    return (
      coords,
      k[0],
      g[0, 0],
      jnp.linalg.det(g),
      jnp.max(jnp.abs(gamma)),
      get_redshift(metric, initial_ray, state[:8]) - 1.0,
      jnp.max(jnp.abs(state[8:])),
      jnp.max(jnp.abs(flow)),
      jnp.all(jnp.isfinite(state)),
    )

  # SaveAt(steps=True) records the initial state and each accepted step; the
  # last of them is the stop.
  steps = int(sol.stats["num_accepted_steps"])
  ts = np.asarray(sol.ts)[: steps + 1]
  ys = sol.ys[: steps + 1]
  coords, k_t, g00, det_g, gamma_max, z, xi_max, flow_max, finite = (
    np.asarray(x)
    for x in jax.device_get(eqx.filter_jit(jax.vmap(diagnose))(ys))
  )

  print(
    f"Ray {options.ray}: target z {float(z_target):.4f}, direction "
    f"{np.asarray(direction).round(4)}"
  )
  for name, s in (("production", production), ("every step", sol)):
    print(
      f"  {name}: result {s.result}, steps {int(s.stats['num_steps'])}, "
      f"accepted {int(s.stats['num_accepted_steps'])}, "
      f"rejected {int(s.stats['num_rejected_steps'])}"
    )

  print(
    f"\n  {'step':>4}{'l':>11}{'dl':>11}{'t':>9}{'x':>9}{'y':>9}{'z_c':>9}"
    f"{'k^t':>11}{'g_00':>11}{'det g':>11}{'max Gamma':>11}{'z':>10}"
    f"{'max xi':>11}{'max flow':>11}{'finite':>7}"
  )
  for i in range(len(ts)):
    dl = ts[i] - ts[i - 1] if i else 0.0
    t, x, y, zc = coords[i]
    print(
      f"  {i:>4}{ts[i]:>11.3e}{dl:>11.3e}{t:>9.4f}{x:>9.4f}{y:>9.4f}{zc:>9.4f}"
      f"{k_t[i]:>11.3e}{g00[i]:>11.3e}{det_g[i]:>11.3e}{gamma_max[i]:>11.3e}"
      f"{z[i]:>10.4f}{xi_max[i]:>11.3e}{flow_max[i]:>11.3e}"
      f"{str(bool(finite[i])):>7}"
    )

  if not diffrax.is_okay(production.result):
    print(f"\n  The solve failed: {production.result}.")
    return
  assert production.ys is not None
  stop = production.ys[-1]
  z_stop = float(get_redshift(metric, initial_ray, stop[:8]) - 1.0)
  how = (
    "at L_MAX"
    if not bool(production.event_mask)
    else "where it failed"
    if not bool(jnp.all(jnp.isfinite(stop)))
    else "at the source"
    if z_stop - float(z_target) >= DOMAIN_EDGE_T - float(stop[0])
    else "at the edge of the domain"
  )
  print(
    f"\n  The ray stopped {how}, at l {float(production.ts[-1]):.6e}, "
    f"t {float(stop[0]):.6f}, z {z_stop:.6f}."
  )
  _report_gradients(model, z_target, direction)


def _report_gradients(model: MetricNN, z_target, direction) -> None:
  """Whether the gradients of the distance and reached redshift are finite."""
  params, static = eqx.partition(model, eqx.is_inexact_array)

  def production(params, which):
    metric = eqx.combine(params, static).fixed_scale()
    return get_luminosity_distance(metric, z_target, direction)[which]

  def finite_grad(fn):
    grad = eqx.filter_jit(jax.grad(fn))(params)
    leaves = jax.tree_util.tree_leaves(grad)
    return all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves)

  print("\n  Gradient with respect to the weights is finite:")
  print(f"    distance: {finite_grad(lambda p: production(p, 0))}")
  print(f"    reached redshift: {finite_grad(lambda p: production(p, 1))}")


if __name__ == "__main__":
  main()
