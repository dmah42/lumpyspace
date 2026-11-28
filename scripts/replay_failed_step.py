"""
Replays the training step saved in a failure checkpoint and reports where its
non-finite values come from. train_model writes the checkpoint when a step's
loss or updated weights are not finite.

  python -m scripts.replay_failed_step [checkpoints/pinn_metric_failed.eqx]

It runs the step with run.PRODUCTION's settings, and claims the GPU unless
run with JAX_PLATFORMS=cpu.

1. Runs the step on the saved inputs and compares its metrics with the ones
   the failing step returned.
2. Evaluates every metric of the loss and whether its gradient with respect
   to the weights is finite, which names the terms the failure comes
   through.
3. Evaluates the first non-finite metric, or else the gradient of the first
   metric whose gradient is not finite, under jax_debug_nans. That raises at
   the first operation producing a NaN and prints its traceback. The
   operation can sit in a branch that a jnp.where discards, so read the
   traceback with the surrounding code.
"""

import argparse
import math
import traceback

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from src.core.metric import MetricNN
from src.training.checkpoint import load_failed_meta
from src.training.data import load_bao_data, load_pantheon_plus
from src.training.loss import METRIC_LOSS
from src.training.run import PRODUCTION
from src.training.trainer import (
  METRIC_WEIGHTS_FINITE,
  make_loss,
  make_optimizer,
  make_step,
  step_data,
)

DEFAULT_PATH = "checkpoints/pinn_metric_failed.eqx"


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
  print("\n1. The step on the saved inputs")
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

  # 2. Every metric's value and gradient. One forward pass, then one
  # backward pass per metric in sequence, so the memory is that of one step.
  loss_fn = make_loss(PRODUCTION)
  names = sorted(k for k in replay if k != METRIC_WEIGHTS_FINITE)

  @eqx.filter_jit
  def metric_gradients(model, loss_args):
    params, static = eqx.partition(model, eqx.is_inexact_array)

    def metric_values(params):
      _, metrics = loss_fn(eqx.combine(params, static), *loss_args)
      return jnp.stack([metrics[k] for k in names])

    values, vjp_fn = jax.vjp(metric_values, params)

    def gradient(i):
      (grad,) = vjp_fn(jax.nn.one_hot(i, len(names), dtype=values.dtype))
      return _tree_finite(grad), optax.global_norm(grad)

    finite, norms = jax.lax.map(gradient, jnp.arange(len(names)))
    return values, finite, norms

  values, finite, norms = jax.device_get(metric_gradients(model, loss_args))
  print("\n2. Each metric and its gradient with respect to the weights")
  print(
    f"  {'metric':<26}{'value':>16}{'gradient finite':>17}{'|gradient|':>16}"
  )
  for k, value, ok, norm in zip(names, values, finite, norms, strict=True):
    print(f"  {k:<26}{value:>16.6e}{str(bool(ok)):>17}{norm:>16.6e}")

  # 3. The first operation producing a NaN.
  forward = [
    k for k, v in zip(names, values, strict=True) if not math.isfinite(v)
  ]
  backward = [k for k, ok in zip(names, finite, strict=True) if not ok]
  if forward:
    target = forward[0]
    print(f"\n3. The value of {target} under jax_debug_nans")

    def traced(model):
      return loss_fn(model, *loss_args)[1][target]

  elif backward:
    target = backward[0]
    print(f"\n3. The gradient of {target} under jax_debug_nans")

    def traced(model):
      return eqx.filter_grad(lambda m: loss_fn(m, *loss_args)[1][target])(model)

  else:
    print(
      "\n3. Every metric and gradient is finite; there is nothing to trace."
    )
    return

  jax.config.update("jax_debug_nans", True)
  try:
    jax.block_until_ready(eqx.filter_jit(traced)(model))
  except FloatingPointError:
    traceback.print_exc()
  else:
    print("  jax_debug_nans found no NaN.")


if __name__ == "__main__":
  main()
