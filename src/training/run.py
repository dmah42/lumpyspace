"""
Execution entry point for production training on Pantheon+ data.
"""

import os

import equinox as eqx
import jax

from src.core.metric import MetricNN
from src.training.data import load_bao_data, load_pantheon_plus
from src.training.trainer import TrainingConfig, train_model

# The production run's settings. Anything that needs other settings derives
# them from these with dataclasses.replace.
PRODUCTION = TrainingConfig(
  seed=42,
  max_steps=100000,
  target_loss=1e-6,
  learning_rate=1e-4,
  peak_learning_rate=3e-4,
  kick_period_0=500,
  kick_period_mult=1.5,
  max_impulse_steps=100,
  w_efe=2.0,
  w_sn=10.0,
  w_bao=0.0,
  # Sized so that leaving a source unreachable is never cheaper than fitting
  # it badly: w_sn_cover * (typical shortfall ~ 0.25) >= w_sn * (chi^2 of a
  # bad fit ~ 50). Safe to set high because l_sn_cover is a hinge - it is
  # exactly zero once coverage is achieved, so it costs nothing at
  # convergence, unlike a weight on a term with a nonzero floor.
  w_sn_cover=2000.0,
  adaptive_check_interval=1000,
  best_warmup_steps=1000,
)


def run_training(
  config: TrainingConfig,
  checkpoint_path: str = "checkpoints/pinn_metric.eqx",
  log_path: str = "logs/training_metrics.csv",
  penalty_log_path: str = "logs/penalty_events.csv",
) -> None:
  """
  Orchestrates the full training pipeline on the real dataset.
  """
  # 1. Setup PRNG
  model_key, train_key = jax.random.split(jax.random.PRNGKey(config.seed))

  # 2. Load Real Data
  print("Loading Pantheon+ Supernova dataset...")
  try:
    sn_data = load_pantheon_plus()
  except FileNotFoundError:
    print("Error: Pantheon+ data not found. Run scripts/download_pantheon.py.")
    return

  print("Loading SDSS DR12 BAO dataset...")
  try:
    bao_data = load_bao_data()
  except FileNotFoundError:
    print("Error: BAO data not found. Run scripts/generate_bao_data.py.")
    return

  combined_data = (sn_data, bao_data)

  # 3. Initialize Model
  print("Initializing 4D Metric PINN...")
  model = MetricNN(model_key)
  latest_path = checkpoint_path.replace(".eqx", "_latest.eqx")
  resume = os.path.exists(latest_path)

  if resume:
    print(f"Resuming training from latest checkpoint: {latest_path}")
    model = eqx.tree_deserialise_leaves(latest_path, model)
  else:
    print("No latest checkpoint found. Starting from scratch.")

  # 4. Run Training
  train_model(
    model,
    combined_data,
    train_key,
    config,
    log_path=log_path,
    penalty_log_path=penalty_log_path,
    checkpoint_path=checkpoint_path,
    resume=resume,
  )

  # 5. Training Complete
  print(f"Training session concluded. Best model is saved at {checkpoint_path}")


if __name__ == "__main__":
  run_training(PRODUCTION)
