"""
Benchmark of the training step on the Pantheon+ supernovae.

The step is the one train_model runs, built by make_step, so a change
anywhere in how the loss is put together shows up here. It runs only when
named, on an idle GPU:

  pytest tests/benchmark --benchmark-autosave
  pytest tests/benchmark --benchmark-autosave --profile-step
  pytest tests/benchmark --benchmark-compare --benchmark-compare-fail=median:10%

pytest-benchmark saves each run under .benchmarks/ with the commit it ran
on. Alongside the timings, extra_info records:
  - compile_seconds: lowering and compiling the step.
  - flops, bytes_accessed: XLA's cost analysis of the compiled step. XLA
    counts the body of a loop once, so for the ray tracer's ODE solves this
    is the cost of one solver step on every ray. An extra network evaluation
    or derivative in the loss changes it, and it does not depend on what
    else is running on the GPU.
  - temp_bytes: the step's working memory.
  - ode_steps_total, ode_steps_max: solver steps over the supernova rays.
  - gpu_other_processes, gpu_utilisation_percent: whether the timings were
    taken on an idle GPU.
  - metrics: the step's loss and its terms, to confirm two commits compute
    the same thing.
"""

import os
import subprocess
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from src.core.metric import MetricNN
from src.physics.geodesics import ray_ode_steps
from src.training.data import load_bao_data, load_pantheon_plus
from src.training.trainer import (
  make_optimizer,
  make_step,
  penalty_arrays,
  starting_constraints,
  step_data,
)

PANTHEON_PATH = "data/pantheon_plus.dat"
WARMUP_ROUNDS = 2
ROUNDS = 20
PROFILE_STEPS = 3
PROFILE_DIR = Path(".benchmarks/profiles")

# The production run's settings (run.py). Of these, only whether w_bao is
# zero changes what the step computes; the rest scale its terms.
LEARNING_RATE = 1e-4
PEAK_LEARNING_RATE = 3e-4
KICK_PERIOD_0 = 500
KICK_PERIOD_MULT = 1.5
MAX_IMPULSE_STEPS = 100
W_EFE = 2.0
W_SN = 10.0
W_BAO = 0.0
W_SN_COVER = 2000.0


def _commit() -> str:
  """The short commit hash, marked dirty when tracked files have changed."""
  commit = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"],
    capture_output=True,
    text=True,
    check=True,
  ).stdout.strip()
  changed = subprocess.run(
    ["git", "status", "--porcelain", "--untracked-files=no"],
    capture_output=True,
    text=True,
    check=True,
  ).stdout.strip()
  return f"{commit}-dirty" if changed else commit


def _gpu_state() -> dict[str, int | None]:
  """Other processes on the GPU and its utilisation, or None without one."""
  try:
    apps = subprocess.run(
      ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
      capture_output=True,
      text=True,
      check=True,
    ).stdout.split()
    utilisation = subprocess.run(
      [
        "nvidia-smi",
        "--query-gpu=utilization.gpu",
        "--format=csv,noheader,nounits",
      ],
      capture_output=True,
      text=True,
      check=True,
    ).stdout.split()
  except (FileNotFoundError, subprocess.CalledProcessError):
    return {"gpu_other_processes": None, "gpu_utilisation_percent": None}
  others = [pid for pid in apps if pid.isdigit() and int(pid) != os.getpid()]
  return {
    "gpu_other_processes": len(others),
    "gpu_utilisation_percent": int(utilisation[0]) if utilisation else None,
  }


def test_training_step(benchmark, request) -> None:
  if not os.path.exists(PANTHEON_PATH):
    pytest.skip(f"{PANTHEON_PATH} not found; run scripts/download_pantheon.py")
  # Production trains in float32. Another test module in the same session
  # can switch on float64, which would time a different program.
  assert not jax.config.jax_enable_x64, "run the benchmark on its own"

  # The production run's model and step keys (run.py).
  model_key, train_key = jax.random.split(jax.random.PRNGKey(42))
  _, step_key = jax.random.split(train_key)
  model = MetricNN(model_key)

  optimizer = make_optimizer(
    LEARNING_RATE,
    PEAK_LEARNING_RATE,
    KICK_PERIOD_0,
    KICK_PERIOD_MULT,
    MAX_IMPULSE_STEPS,
  )
  opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
  inputs = step_data((load_pantheon_plus(), load_bao_data()))
  lambdas, w_penalties = penalty_arrays(starting_constraints())
  step = make_step(optimizer, W_EFE, W_SN, W_BAO, W_SN_COVER)
  args = (model, opt_state, step_key, *inputs, lambdas, w_penalties)

  start = time.perf_counter()
  # eqx.filter_jit is typed as returning a plain Callable; the object it
  # returns has lower().
  compiled = step.lower(*args).compile()  # type: ignore[attr-defined]
  compile_seconds = time.perf_counter() - start

  _, _, _, metrics = jax.block_until_ready(compiled(*args))

  ray_z, ray_dir = inputs[0], inputs[1]
  metric = model.fixed_scale()
  ode_steps = eqx.filter_jit(
    jax.vmap(lambda z, d: ray_ode_steps(metric, z, d))
  )(ray_z, ray_dir)

  cost = compiled.compiled.cost_analysis() or {}
  memory = compiled.compiled.memory_analysis()
  benchmark.extra_info.update(
    {
      "compile_seconds": compile_seconds,
      "flops": cost.get("flops"),
      "bytes_accessed": cost.get("bytes accessed"),
      "temp_bytes": memory.temp_size_in_bytes if memory else None,
      "ode_steps_total": int(jnp.sum(ode_steps)),
      "ode_steps_max": int(jnp.max(ode_steps)),
      "rays": len(ray_z),
      "device": jax.devices()[0].device_kind,
      **_gpu_state(),
      "metrics": {k: float(v) for k, v in jax.device_get(metrics).items()},
    }
  )

  benchmark.pedantic(
    lambda: jax.block_until_ready(compiled(*args)),
    rounds=ROUNDS,
    iterations=1,
    warmup_rounds=WARMUP_ROUNDS,
  )

  if request.config.getoption("--profile-step"):
    trace_dir = PROFILE_DIR / _commit()
    # The Perfetto trace opens at ui.perfetto.dev without TensorBoard.
    with jax.profiler.trace(str(trace_dir), create_perfetto_trace=True):
      for _ in range(PROFILE_STEPS):
        jax.block_until_ready(compiled(*args))
    benchmark.extra_info["profile"] = str(trace_dir)
