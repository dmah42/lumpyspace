"""
Traces light back from the observer through a checkpoint's metric and reports
where it leaves the box the field equations are imposed in, [-1, 1]^3, and
the redshift it has reached at the CMB slice, t = -4.

  python -m scripts.light_cone_reach [checkpoint.eqx] [--directions N]

It claims the GPU unless run with JAX_PLATFORMS=cpu.

1. Every supernova ray of the training step, solved as production solves it:
   how many stop at their source, and how many of those sources lie outside
   the box, by redshift.
2. Rays towards N directions spread evenly over the sky, traced with no
   source until they reach t = -5 (the tracer's domain edge) or L_MAX. Per
   ray: the coordinate time and redshift where it first leaves the box, and
   the redshift and position where it crosses t = -4. Values between saved
   solver steps are interpolated linearly.
"""

import argparse

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from src.core.metric import MetricNN
from src.physics.geodesics import (
  DOMAIN_EDGE_T,
  L_MAX,
  _integrate_geodesic,
  bundle_initial_state,
  get_redshift,
)
from src.training.data import load_bao_data, load_pantheon_plus
from src.training.sampling import SPATIAL_BOX, T_CMB
from src.training.trainer import step_data

DEFAULT_PATH = "checkpoints/pinn_metric.eqx"
# A target redshift no ray reaches, so a sky ray runs to the domain edge.
NO_SOURCE_Z = 1e6
# Redshift bins for the supernova rays.
Z_EDGES = (0.0, 0.1, 0.3, 0.5, 1.0, 1.5, 2.5)
BOX_EDGE = SPATIAL_BOX[1]
CMB_T = T_CMB[0]


def fibonacci_sphere(n: int) -> np.ndarray:
  """n unit vectors spread evenly over the sphere."""
  i = np.arange(n) + 0.5
  polar = np.arccos(1.0 - 2.0 * i / n)
  azimuth = np.pi * (1.0 + 5.0**0.5) * i
  return np.stack(
    [
      np.sin(polar) * np.cos(azimuth),
      np.sin(polar) * np.sin(azimuth),
      np.cos(polar),
    ],
    axis=1,
  )


@eqx.filter_jit
def _solve(metric, directions, z_targets, saveat):
  """Each ray from the observer, solved as production solves it, saving
  saveat's states. Returns (initial rays, saved states, event masks)."""

  def one(direction, z_target):
    initial_ray, _ = bundle_initial_state(metric, direction)
    sol = _integrate_geodesic(
      metric, initial_ray, L_MAX, z_target, saveat=saveat, throw=False
    )
    return initial_ray, sol.ys, sol.event_mask

  return jax.vmap(one)(directions, z_targets)


@eqx.filter_jit
def _redshifts(metric, initial_rays, states):
  """The redshift at each saved state of each ray."""
  per_ray = jax.vmap(lambda s, r: get_redshift(metric, r, s) - 1.0, (0, None))
  return jax.vmap(per_ray)(states, initial_rays)


def supernova_rays(metric) -> None:
  ray_z, ray_dir = step_data((load_pantheon_plus(), load_bao_data()))[:2]
  initial, states, event = jax.device_get(
    _solve(metric, ray_dir, ray_z, diffrax.SaveAt(t1=True))
  )
  final = states[:, -1]
  z = np.asarray(
    jax.device_get(_redshifts(metric, initial, states[:, -1:]))[:, 0]
  )
  finite = np.all(np.isfinite(final), axis=1)
  ray_z = np.asarray(ray_z)
  reached = event & finite & (z - ray_z >= DOMAIN_EDGE_T - final[:, 0])
  radius = np.max(np.abs(final[:, 1:4]), axis=1)
  outside = reached & (radius > BOX_EDGE)

  print(f"1. Supernova rays: {len(ray_z)} distinct rays")
  print(f"  reached their source: {reached.sum()}")
  print(f"  sources outside the box: {outside.sum()}")
  print(
    f"\n  {'z':>12}{'rays':>7}{'reached':>9}{'outside':>9}{'max|x| median':>15}"
  )
  for lo, hi in zip(Z_EDGES[:-1], Z_EDGES[1:], strict=True):
    in_bin = (ray_z >= lo) & (ray_z < hi)
    hit = in_bin & reached
    median = np.median(radius[hit]) if hit.any() else float("nan")
    print(
      f"  [{lo:4.1f},{hi:4.1f}){in_bin.sum():>7}{hit.sum():>9}"
      f"{(in_bin & outside).sum():>9}{median:>15.3f}"
    )


def _crossing(values: np.ndarray, level: float) -> float | None:
  """The fractional index where values first reaches level, or None."""
  above = np.nonzero(values >= level)[0]
  if len(above) == 0:
    return None
  i = int(above[0])
  if i == 0:
    return 0.0
  span = values[i] - values[i - 1]
  return i - 1 + (level - values[i - 1]) / span if span else float(i)


def _at(series: np.ndarray, index: float) -> np.ndarray:
  """series linearly interpolated at a fractional index."""
  i = int(np.floor(index))
  if i + 1 >= len(series):
    return series[i]
  return series[i] + (index - i) * (series[i + 1] - series[i])


def sky_rays(metric, n: int) -> None:
  directions = jnp.asarray(fibonacci_sphere(n))
  z_targets = jnp.full(n, NO_SOURCE_Z)
  initial, states, _ = _solve(
    metric, directions, z_targets, diffrax.SaveAt(t0=True, steps=True)
  )
  z = np.asarray(jax.device_get(_redshifts(metric, initial, states)))
  states = np.asarray(jax.device_get(states))

  exits, at_cmb, ends = [], [], []
  for ray, zs in zip(states, z, strict=True):
    valid = np.all(np.isfinite(ray), axis=1) & np.isfinite(zs)
    ray, zs = ray[valid], zs[valid]
    ends.append(ray[-1, 0])
    radius = np.max(np.abs(ray[:, 1:4]), axis=1)
    exit_index = _crossing(radius, BOX_EDGE)
    if exit_index is not None:
      exits.append((_at(ray[:, 0], exit_index), _at(zs, exit_index)))
    cmb_index = _crossing(-ray[:, 0], -CMB_T)
    if cmb_index is not None:
      position = _at(ray[:, 1:4], cmb_index)
      at_cmb.append((_at(zs, cmb_index), np.max(np.abs(position))))

  def spread(values) -> str:
    v = np.asarray(values)
    return f"min {v.min():.3g}, median {np.median(v):.3g}, max {v.max():.3g}"

  print(f"\n2. Sky rays: {n} directions, traced with no source")
  print(f"  final coordinate time: {spread(ends)}")
  print(f"  rays that leave the box: {len(exits)}")
  if exits:
    t_exit, z_exit = zip(*exits, strict=True)
    print(f"    coordinate time at exit: {spread(t_exit)}")
    print(f"    redshift at exit: {spread(z_exit)}")
  print(f"  rays that reach t = {CMB_T}: {len(at_cmb)}")
  if at_cmb:
    z_cmb, r_cmb = zip(*at_cmb, strict=True)
    print(f"    redshift there: {spread(z_cmb)}")
    print(f"    max |x| there: {spread(r_cmb)}")


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("path", nargs="?", default=DEFAULT_PATH)
  parser.add_argument("--directions", type=int, default=100)
  options = parser.parse_args()

  model = eqx.tree_deserialise_leaves(
    options.path, MetricNN(jax.random.PRNGKey(0))
  )
  metric = model.fixed_scale()
  print(options.path)
  supernova_rays(metric)
  sky_rays(metric, options.directions)


if __name__ == "__main__":
  main()
