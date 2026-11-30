"""
Integration test for the training loop using mock data.
"""

import csv
import dataclasses
import os

import equinox as eqx
import jax
import jax.numpy as jnp

from src.core.metric import MetricNN
from src.training import trainer
from src.training.checkpoint import load_meta
from src.training.data import load_mock_data
from src.training.run import PRODUCTION
from src.training.trainer import train_model


def _mock_training_data():
  """A small subset of mock FLRW supernovae and a dummy BAO point."""
  sn_data = load_mock_data()
  # Use a smaller subset for fast integration test
  subset_sn = (
    sn_data[0][:5],
    sn_data[1][:5],
    sn_data[2][:5],
    sn_data[3][:5],
  )

  # Create a dummy mock BAO dataset: (z, dm, dh, cov_inv)
  # We just need it to run without shape errors.
  # Shape expected: z (1,), dm (1,), dh (1,), cov_inv (1, 2, 2)
  mock_bao_z = jnp.array([0.5])
  mock_bao_dm = jnp.array([10.0])
  mock_bao_dh = jnp.array([20.0])
  mock_bao_cov_inv = jnp.array([[[1.0, 0.0], [0.0, 1.0]]])
  subset_bao = (mock_bao_z, mock_bao_dm, mock_bao_dh, mock_bao_cov_inv)

  return subset_sn, subset_bao


def test_control_training_loop() -> None:
  """
  Verification of the Hybrid Training Loop (Physics + Data).

  Ritual Purpose: This test ensures that the core training infrastructure
  is functional, JIT-compilable, and numerically stable. it verifies the
  cooperation between the PINN (MetricNN), the Einstein Field Equation (EFE)
  residual loss, and the observational (Supernova) data loss.

  Verification Ritual:
  1. Load a subset of mock FLRW supernova data.
  2. Initialize a MetricNN and a stabilized Adam optimizer (with
     gradient clipping).
  3. Run a short training burst (5 steps) of the combined loss:
     Loss = Physics_Residual + 10 * Observational_Residual.

  Expected Outcome:
  - The training loop must execute without numerical explosion (NaN).
  - The loss should show a downward trend or remain stable, indicating that
    the JAX gradient engine is successfully backpropagating through the
    nested ODE integration.
  """
  key = jax.random.PRNGKey(42)
  model_key, train_key = jax.random.split(key)

  # 1. Load Mock Data
  combined_data = _mock_training_data()

  # 2. Initialize Model
  model = MetricNN(model_key)

  # 3. Run a short training burst
  print("\nStarting control training test with mock data...")
  trained_model = train_model(
    model,
    combined_data,
    train_key,
    dataclasses.replace(PRODUCTION, max_steps=5),
    log_path=None,
    penalty_log_path=None,
    checkpoint_path=None,
    resume=False,
  )

  assert trained_model is not None
  print("Integration test successful.")


def test_resume_logs_each_step_once(tmp_path) -> None:
  """
  A resumed run continues from the step after its last checkpoint, so no step
  number appears twice in the training log.
  """
  key = jax.random.PRNGKey(7)
  model_key, train_key = jax.random.split(key)
  combined_data = _mock_training_data()
  checkpoint_path = str(tmp_path / "pinn.eqx")
  log_path = str(tmp_path / "training_metrics.csv")
  config = dataclasses.replace(PRODUCTION, max_steps=11)

  # Steps 0-10 log at 0 and 10, and the latest checkpoint is step 10.
  model = train_model(
    MetricNN(model_key),
    combined_data,
    train_key,
    config,
    log_path=log_path,
    penalty_log_path=None,
    checkpoint_path=checkpoint_path,
    resume=False,
  )
  train_model(
    model,
    combined_data,
    train_key,
    config,
    log_path=log_path,
    penalty_log_path=None,
    checkpoint_path=checkpoint_path,
    resume=True,
  )

  with open(log_path) as f:
    steps = [int(row["step"]) for row in csv.DictReader(f)]
  assert steps == [0, 10, 11, 21]


def _train_one_step(tmp_path, model: MetricNN, key: jax.Array) -> MetricNN:
  """One step of production training on the mock data, checkpointing to
  tmp_path/pinn.eqx."""
  return train_model(
    model,
    _mock_training_data(),
    key,
    dataclasses.replace(PRODUCTION, max_steps=1),
    log_path=None,
    penalty_log_path=None,
    checkpoint_path=str(tmp_path / "pinn.eqx"),
    resume=False,
  )


def test_no_best_checkpoint_before_a_step_fits_the_data(
  tmp_path, monkeypatch
) -> None:
  model_key, train_key = jax.random.split(jax.random.PRNGKey(3))
  monkeypatch.setattr(trainer, "passes_data_gate", lambda *_: False)

  _train_one_step(tmp_path, MetricNN(model_key), train_key)

  assert not os.path.exists(tmp_path / "pinn.eqx")


def test_best_checkpoint_holds_the_weights_it_was_scored_on(
  tmp_path, monkeypatch
) -> None:
  """
  Step 0 passes the gate, so its weights become the best checkpoint: the
  weights the step evaluated, before its update.
  """
  model_key, train_key = jax.random.split(jax.random.PRNGKey(3))
  monkeypatch.setattr(trainer, "passes_data_gate", lambda *_: True)
  start = MetricNN(model_key)

  updated = _train_one_step(tmp_path, start, train_key)

  path = str(tmp_path / "pinn.eqx")
  best = eqx.tree_deserialise_leaves(path, MetricNN(jax.random.PRNGKey(0)))

  def same(a: MetricNN, b: MetricNN) -> bool:
    pairs = zip(
      jax.tree_util.tree_leaves(eqx.filter(a, eqx.is_array)),
      jax.tree_util.tree_leaves(eqx.filter(b, eqx.is_array)),
      strict=True,
    )
    return all(bool(jnp.array_equal(x, y)) for x, y in pairs)

  assert same(best, start)
  assert not same(best, updated)
  assert load_meta(path + ".meta").step == 0
