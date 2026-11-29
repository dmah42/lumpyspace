"""
Replays the training step saved in a failure checkpoint and reports where its
failure comes from. train_model writes the checkpoint when a step raises or
its loss or updated weights are not finite.

  python -m scripts.replay_failed_step [checkpoints/pinn_metric_failed.eqx]

It runs the step with run.PRODUCTION's settings, and claims the GPU unless
run with JAX_PLATFORMS=cpu.

1. Runs the step on the saved inputs and compares its metrics with the ones
   the failing step returned.
2. Takes the gradient of the loss and of each term in it, as logged, with
   respect to the weights, each on its own, and reports whether it is finite.
   A separate gradient per term leaves out the operations that term does not
   depend on, so a NaN names the terms the failure comes through.
3. Evaluates the loss, or its gradient when the loss is finite, under
   jax_debug_nans. That raises at the first operation producing a NaN and
   prints its traceback. The operation can sit in a branch that a jnp.where
   discards, where a zero cotangent times an infinite derivative gives NaN,
   so read the traceback with the surrounding code.
4. Solves each supernova ray, returning a failed solve's result code in
   place of raising, and lists the rays whose solve failed. When none did,
   takes each ray's distance and reached redshift with its own gradient, and
   lists the rays whose gradient is not finite or that did not reach their
   source.

A step that raises stops after 1, with the error, and goes to 4.
"""

import argparse
import math
import traceback

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from scripts.check_ray_stops import OKAY, result_names, solve_rays
from src.core.metric import MetricNN
from src.physics.geodesics import get_luminosity_distance, ray_ode_steps
from src.training.checkpoint import load_failed_meta
from src.training.data import load_bao_data, load_pantheon_plus
from src.training.loss import (
  METRIC_BAO,
  METRIC_EFE,
  METRIC_ENERGY,
  METRIC_EXPAND,
  METRIC_LOSS,
  METRIC_PHYS,
  METRIC_SHEAR,
  METRIC_SN,
  METRIC_SN_COVER,
  METRIC_SPATIAL,
)
from src.training.run import PRODUCTION
from src.training.trainer import (
  METRIC_WEIGHTS_FINITE,
  make_loss,
  make_optimizer,
  make_step,
  step_data,
)

DEFAULT_PATH = "checkpoints/pinn_metric_failed.eqx"

# The logged terms the loss is built from, besides the BAO term.
LOSS_TERMS = (
  METRIC_PHYS,
  METRIC_EFE,
  METRIC_ENERGY,
  METRIC_EXPAND,
  METRIC_SHEAR,
  METRIC_SPATIAL,
  METRIC_SN,
  METRIC_SN_COVER,
)


def _tree_finite(tree) -> jnp.ndarray:
  """Whether every array in the tree is finite."""
  return jnp.all(
    jnp.stack(
      [jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree_util.tree_leaves(tree)]
    )
  )


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("path", nargs="?", default=DEFAULT_PATH)
  path = parser.parse_args().path

  failed = load_failed_meta(path + ".meta")
  model = eqx.tree_deserialise_leaves(path, MetricNN(jax.random.PRNGKey(0)))
  optimizer = make_optimizer()
  opt_state = eqx.tree_deserialise_leaves(
    path + ".opt", optimizer.init(eqx.filter(model, eqx.is_array))
  )
  key = jnp.array(failed.key, dtype=jnp.uint32)
  lambdas = {k: jnp.array(v) for k, v in failed.lambdas.items()}
  w_penalties = {k: jnp.array(v) for k, v in failed.w_penalties.items()}
  inputs = step_data((load_pantheon_plus(), load_bao_data()))
  loss_args = (key, *inputs, lambdas, w_penalties)

  print(
    f"Step {failed.step} on {jax.devices()[0].device_kind}, "
    f"learning rate {failed.learning_rate:.6e}. Input weights finite: "
    f"{bool(_tree_finite(eqx.filter(model, eqx.is_array)))}."
  )

  # 1. The step itself.
  step = make_step(optimizer, PRODUCTION)
  print("\n1. The step on the saved inputs")
  try:
    _, _, _, step_metrics = step(
      model,
      opt_state,
      key,
      jnp.asarray(failed.learning_rate),
      *inputs,
      lambdas,
      w_penalties,
    )
    replay = {k: float(v) for k, v in jax.device_get(step_metrics).items()}
  except eqx.EquinoxRuntimeError as error:
    print(f"  The step raises:\n{error}")
    _report_rays(model, inputs[0], inputs[1])
    return
  print(f"  {'metric':<26}{'failing step':>16}{'replay':>16}")
  for k in sorted(replay):
    print(
      f"  {k:<26}{failed.metrics.get(k, math.nan):>16.6e}{replay[k]:>16.6e}"
    )
  reproduced = not (
    math.isfinite(replay[METRIC_LOSS]) and replay[METRIC_WEIGHTS_FINITE]
  )
  print(
    "  The failure " f"{'reproduces' if reproduced else 'does not reproduce'}."
  )

  # 2. The gradient of the loss and of each of its terms, one at a time. The
  # map runs one term's gradient per iteration, so the memory is that of one.
  loss_fn = make_loss(PRODUCTION)
  names = [METRIC_LOSS, *LOSS_TERMS]
  if PRODUCTION.w_bao > 0.0:
    names.append(METRIC_BAO)

  @eqx.filter_jit
  def term_gradients(model, loss_args):
    params, static = eqx.partition(model, eqx.is_inexact_array)

    def term_gradient(name):
      def value(params):
        return loss_fn(eqx.combine(params, static), *loss_args)[1][name]

      def gradient(_):
        grad = jax.grad(value)(params)
        return _tree_finite(grad), optax.global_norm(grad)

      return gradient

    branches = [term_gradient(name) for name in names]
    return jax.lax.map(
      lambda i: jax.lax.switch(i, branches, None), jnp.arange(len(names))
    )

  finite, norms = jax.device_get(term_gradients(model, loss_args))
  print("\n2. The loss and each of its terms, with its own gradient")
  print(f"  {'term':<26}{'value':>16}{'gradient finite':>17}{'|gradient|':>16}")
  for k, ok, norm in zip(names, finite, norms, strict=True):
    print(f"  {k:<26}{replay[k]:>16.6e}{str(bool(ok)):>17}{norm:>16.6e}")

  # 3. The first operation producing a NaN.
  if not math.isfinite(replay[METRIC_LOSS]):
    print("\n3. The loss under jax_debug_nans")
    _trace_nans(lambda m: loss_fn(m, *loss_args)[0], model)
  elif not finite[0]:
    print("\n3. The gradient of the loss under jax_debug_nans")
    _trace_nans(
      lambda m: eqx.filter_grad(lambda m: loss_fn(m, *loss_args)[0])(m), model
    )
  else:
    print(
      "\n3. The loss and its gradient are finite; there is nothing to trace."
    )

  _report_rays(model, inputs[0], inputs[1])


def _trace_nans(fn, model: MetricNN) -> None:
  """Evaluates fn(model) under jax_debug_nans and prints where a NaN arises."""
  jax.config.update("jax_debug_nans", True)
  try:
    jax.block_until_ready(eqx.filter_jit(fn)(model))
  except FloatingPointError:
    traceback.print_exc()
  else:
    print("  jax_debug_nans found no NaN.")
  jax.config.update("jax_debug_nans", False)


def _report_rays(model: MetricNN, ray_z: jnp.ndarray, ray_dir: jnp.ndarray):
  """
  4. Each supernova ray's solve result; when every solve succeeds, its
  distance and reached redshift, each with its own gradient, next to whether
  the ray reached its source and the solver's step count.
  """

  @eqx.filter_jit
  def per_ray(model, ray_z, ray_dir):
    params, static = eqx.partition(model, eqx.is_inexact_array)

    def outputs(params, z, d):
      metric = eqx.combine(params, static).fixed_scale()
      return get_luminosity_distance(metric, z, d)

    def one_ray(z, d):
      dl, z_reached = outputs(params, z, d)
      dl_grad = jax.grad(lambda p: outputs(p, z, d)[0])(params)
      z_grad = jax.grad(lambda p: outputs(p, z, d)[1])(params)
      return (
        dl,
        z_reached,
        _tree_finite(dl_grad),
        _tree_finite(z_grad),
        ray_ode_steps(model.fixed_scale(), z, d),
      )

    return jax.vmap(one_ray)(ray_z, ray_dir)

  print("\n4. The supernova rays")
  codes, _ = jax.device_get(solve_rays(model, ray_z, ray_dir))
  codes = np.asarray(codes)
  names = result_names()
  failed = np.flatnonzero([names[c] not in OKAY for c in codes])
  if len(failed):
    print(f"  rays: {len(ray_z)}, failed solves: {len(failed)}")
    for i in failed[:30]:
      print(f"  ray {i}: z {float(ray_z[i]):.4f}, {names[int(codes[i])]}")
    return

  dl, z_reached, dl_ok, z_ok, steps = (
    np.asarray(x) for x in jax.device_get(per_ray(model, ray_z, ray_dir))
  )
  ray_z = np.asarray(ray_z)
  bad = ~(dl_ok & z_ok)
  unreached = z_reached < ray_z

  print(f"  rays: {len(ray_z)}, each with its own gradient")
  print(
    f"  non-finite gradient: {bad.sum()} (distance {(~dl_ok).sum()}, "
    f"reached redshift {(~z_ok).sum()})"
  )
  print(
    f"  unreached: {unreached.sum()}, of which non-finite gradient: "
    f"{(unreached & bad).sum()}"
  )
  print(f"  solver steps: median {np.median(steps):.0f}, max {steps.max()}")
  shown = np.flatnonzero(bad | unreached)[:30]
  if len(shown):
    print(
      f"\n  {'ray':>5}{'z':>9}{'z reached':>11}{'steps':>7}"
      f"{'d_L ok':>8}{'z ok':>6}"
    )
  for i in shown:
    print(
      f"  {i:>5}{ray_z[i]:>9.4f}{z_reached[i]:>11.4f}{steps[i]:>7}"
      f"{str(bool(dl_ok[i])):>8}{str(bool(z_ok[i])):>6}"
    )


if __name__ == "__main__":
  main()
