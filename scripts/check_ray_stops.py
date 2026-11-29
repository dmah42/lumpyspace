"""
Solves every supernova ray of the training step through a model's metric,
returning a failed solve's result code in place of raising, and counts how
each solve ended.

  python -m scripts.check_ray_stops [checkpoint.eqx] [--perturb SCALE]
                                    [--samples N]

Without a checkpoint it takes the model a production run starts from.
--perturb adds Gaussian noise with that standard deviation to every weight,
--samples times with different keys, to probe the geometries around the
model; --save DIR writes each noisy model to DIR for scripts.trace_ray. It
claims the GPU unless run with JAX_PLATFORMS=cpu.

Per model it prints how many rays ended with each solver result, their
solver steps, and the first rays whose solve failed, by their index in
step_data, the index scripts.trace_ray takes. When every solve succeeds, it
also prints how many rays reached their source, and whether the gradients
of the summed luminosity distances and of the summed reached redshifts with
respect to the weights are finite. A solve can also raise, outside the
result codes: then it lists the rays whose solve raises, and the error.
"""

import argparse
import os

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from src.core.metric import MetricNN
from src.physics.geodesics import (
  L_MAX,
  _integrate_geodesic,
  bundle_initial_state,
  get_luminosity_distance,
)
from src.training.data import load_bao_data, load_pantheon_plus
from src.training.run import PRODUCTION
from src.training.trainer import step_data

# Solver results that end a solve without an error.
OKAY = ("successful", "event_occurred")
# Rays per solve when isolating the rays whose solve raises.
CHUNK = 64


def result_names() -> dict[int, str]:
  """diffrax's result names by their code."""
  return {
    int(item._value): name
    for name, item in diffrax.RESULTS._name_to_item.items()
  }


@eqx.filter_jit
def solve_rays(model: MetricNN, ray_z: jnp.ndarray, ray_dir: jnp.ndarray):
  """Each ray's solver result code and its number of solver steps."""
  metric = model.fixed_scale()

  def one_ray(z, direction):
    _, initial_state = bundle_initial_state(metric, direction)
    sol = _integrate_geodesic(
      metric, initial_state, L_MAX, jnp.asarray(z), throw=False
    )
    return sol.result._value, sol.stats["num_steps"]

  return jax.vmap(one_ray)(ray_z, ray_dir)


@eqx.filter_jit
def reached_and_gradients(
  model: MetricNN, ray_z: jnp.ndarray, ray_dir: jnp.ndarray
):
  """
  The number of rays that reached their source, and whether the gradients of
  the summed distances and summed reached redshifts are finite.
  """
  params, static = eqx.partition(model, eqx.is_inexact_array)

  def outputs(params):
    metric = eqx.combine(params, static).fixed_scale()
    return jax.vmap(lambda z, d: get_luminosity_distance(metric, z, d))(
      ray_z, ray_dir
    )

  def finite(tree):
    leaves = jax.tree_util.tree_leaves(tree)
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in leaves]))

  _, z_reached = outputs(params)
  dl_grad = jax.grad(lambda p: jnp.sum(outputs(p)[0]))(params)
  z_grad = jax.grad(lambda p: jnp.sum(outputs(p)[1]))(params)
  return jnp.sum(z_reached >= ray_z), finite(dl_grad), finite(z_grad)


def perturbed(model: MetricNN, scale: float, key: jnp.ndarray) -> MetricNN:
  """
  The model with Gaussian noise of standard deviation scale on every weight.
  """
  params, static = eqx.partition(model, eqx.is_inexact_array)
  leaves, treedef = jax.tree_util.tree_flatten(params)
  keys = jax.random.split(key, len(leaves))
  noisy = [
    leaf + scale * jax.random.normal(k, leaf.shape, leaf.dtype)
    for leaf, k in zip(leaves, keys, strict=True)
  ]
  return eqx.combine(jax.tree_util.tree_unflatten(treedef, noisy), static)


def raising_rays(model: MetricNN, ray_z, ray_dir) -> list[int]:
  """
  The rays whose solve raises, found a chunk at a time and then one ray at a
  time within the chunks that raise.
  """
  raising = []
  for start in range(0, len(ray_z), CHUNK):
    chunk = slice(start, start + CHUNK)
    try:
      jax.block_until_ready(solve_rays(model, ray_z[chunk], ray_dir[chunk]))
      continue
    except eqx.EquinoxRuntimeError:
      pass
    for i in range(start, min(start + CHUNK, len(ray_z))):
      try:
        jax.block_until_ready(
          solve_rays(model, ray_z[i : i + 1], ray_dir[i : i + 1])
        )
      except eqx.EquinoxRuntimeError as error:
        message = str(error).split("\n")[-1] or str(error)
        print(f"  ray {i}: z {float(ray_z[i]):.4f} raises: {message}")
        raising.append(i)
  return raising


def report(label: str, model: MetricNN, ray_z, ray_dir) -> int:
  """Prints how the model's ray solves ended; returns the failed count."""
  try:
    solved = jax.device_get(solve_rays(model, ray_z, ray_dir))
  except eqx.EquinoxRuntimeError:
    print(f"{label}: the solve raises")
    return len(raising_rays(model, ray_z, ray_dir))
  codes, steps = (np.asarray(x) for x in solved)
  names = result_names()
  counts = {names[c]: int((codes == c).sum()) for c in np.unique(codes)}
  failed = np.flatnonzero([names[c] not in OKAY for c in codes])
  print(
    f"{label}: {counts}; solver steps median {np.median(steps):.0f}, "
    f"max {steps.max()}"
  )
  for i in failed[:10]:
    print(
      f"  ray {i}: z {float(ray_z[i]):.4f}, {names[int(codes[i])]}, "
      f"{steps[i]} steps"
    )
  if not len(failed):
    reached, dl_ok, z_ok = jax.device_get(
      reached_and_gradients(model, ray_z, ray_dir)
    )
    print(
      f"  reached {int(reached)} of {len(codes)}; gradient finite: "
      f"distance {bool(dl_ok)}, reached redshift {bool(z_ok)}"
    )
  return len(failed)


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("path", nargs="?")
  parser.add_argument("--perturb", type=float, default=0.0)
  parser.add_argument("--samples", type=int, default=1)
  parser.add_argument("--save")
  options = parser.parse_args()

  model_key, _ = jax.random.split(jax.random.PRNGKey(PRODUCTION.seed))
  model = MetricNN(model_key)
  if options.path:
    model = eqx.tree_deserialise_leaves(options.path, model)
  ray_z, ray_dir = step_data((load_pantheon_plus(), load_bao_data()))[:2]
  label = options.path or "production initial model"

  if options.perturb == 0.0:
    failed = report(label, model, ray_z, ray_dir)
  else:
    failed = 0
    for s in range(options.samples):
      noisy = perturbed(model, options.perturb, jax.random.PRNGKey(s))
      if options.save:
        os.makedirs(options.save, exist_ok=True)
        path = os.path.join(options.save, f"noise_{options.perturb:g}_{s}.eqx")
        eqx.tree_serialise_leaves(path, noisy)
      failed += report(
        f"{label}, noise {options.perturb:g} sample {s}", noisy, ray_z, ray_dir
      )
  print(f"Failed solves: {failed}.")


if __name__ == "__main__":
  main()
