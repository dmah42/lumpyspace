"""
Training library for the PINN, including early stopping and telemetry.
"""

import csv
import dataclasses
import math
import os
from collections.abc import Callable
from contextlib import contextmanager

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from src.core.metric import OBSERVER_COORDS, MetricNN, clip_matter_density
from src.training.checkpoint import (
  ConstraintStates,
  FailedStep,
  TrainingState,
  load_best,
  load_meta,
  save_failed_meta,
  save_meta,
)
from src.training.constraints import ConstraintManager
from src.training.data import unique_rays
from src.training.loss import (
  CONSTRAINT_METRICS,
  METRIC_BAO,
  METRIC_EFE,
  METRIC_ENERGY,
  METRIC_EXPAND,
  METRIC_KAPPA_RHO_0,
  METRIC_LOSS,
  METRIC_MEAN_W_SPATIAL,
  METRIC_OMEGA_M,
  METRIC_PHYS,
  METRIC_SHEAR,
  METRIC_SN,
  METRIC_SN_COVER,
  METRIC_SPATIAL,
  augmented_lagrangian_penalty,
  cmb_fractions,
  cmb_violations,
  get_bao_loss,
  get_data_loss,
  get_efe_loss,
  physics_loss,
)
from src.training.sampling import (
  N_ACTIVE,
  N_CMB,
  N_INACTIVE,
  N_OBSERVER,
  OBSERVER_RADIUS,
  T_ACTIVE,
  T_CMB,
  T_INACTIVE,
  T_OBSERVER,
  sample_ball,
  sample_cube,
)
from src.training.scheduler import (
  START_W,
  PenaltyAction,
  full_cycle_without_improvement,
  sgdr_learning_rate,
)
from src.training.selection import (
  METRIC_SCORE,
  RAW_CONTRACTION_FRACTION,
  RAW_EFE_REL_SQ,
  RAW_ENERGY_REL_SQ,
  RAW_GRADIENT_SQ,
  RAW_SHEAR_FRACTION,
  efe_point_ratios,
  passes_data_gate,
  selection_score,
  selection_terms,
)

# Starting penalty weight per constraint, which is also its floor. At 100, a
# violation of order 1 costs about as much as a mediocre supernova fit. The
# CMB violations are fractions of order 1. The energy-condition violation, a
# sum of curvature hinges (see energy_condition_violation), is unbounded, and
# is of order 1 early in training, while the supernova term shapes the
# geometry fastest. The field-equation violation, the residual over the local
# matter term, is of order 10 by step 500. At EFE_START_W it costs about 5
# there, a tenth of the supernova term, so the supernova fit forms first.
EFE_START_W = 0.1
START_WEIGHTS = {
  METRIC_EFE: EFE_START_W,
  METRIC_ENERGY: 100.0,
  METRIC_EXPAND: START_W,
  METRIC_SHEAR: START_W,
  METRIC_SPATIAL: START_W,
}

# The field of each constraint's state in ConstraintStates.
CHECKPOINT_FIELDS = {
  METRIC_EFE: "efe",
  METRIC_ENERGY: "energy",
  METRIC_EXPAND: "expand",
  METRIC_SHEAR: "shear",
  METRIC_SPATIAL: "spatial",
}

# The CMB constraints, in the order cmb_violations returns them.
CMB_CONSTRAINTS = (METRIC_EXPAND, METRIC_SHEAR, METRIC_SPATIAL)

# The step's metric saying whether every weight is finite after its update.
METRIC_WEIGHTS_FINITE = "weights_finite"

# Steps between logged steps. A logged step writes its metrics and selection
# score to the training log and the latest checkpoint, and is a candidate for
# the best checkpoint.
LOG_INTERVAL = 10

# The selection score's points are drawn once, from this seed, so the scores
# of different steps differ only through the model.
SCORE_POINTS_SEED = 0

CSV_FIELDNAMES = [
  "step",
  METRIC_LOSS,
  METRIC_PHYS,
  METRIC_EFE,
  METRIC_ENERGY,
  METRIC_EXPAND,
  METRIC_SHEAR,
  METRIC_SPATIAL,
  METRIC_SN,
  METRIC_BAO,
  METRIC_SN_COVER,
  METRIC_OMEGA_M,
  METRIC_KAPPA_RHO_0,
  METRIC_SCORE,
]

# Sidecar log for adaptive Augmented Lagrangian bump/decay events, kept
# separate from training_metrics.csv so that file's schema stays fixed to
# core training metrics only.
PENALTY_LOG_FIELDNAMES = [
  "step",
  "constraint",
  "action",
  "w_penalty",
  "lambda_val",
]

TrainingData = tuple[
  # Supernovae: (z, mu, mu_err, direction)
  tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
  # BAO: (z, dm_obs, dh_obs, cov_inv)
  tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
]

# (model, opt_state, loss, metrics) after one step.
StepResult = tuple[
  MetricNN, optax.OptState, jnp.ndarray, dict[str, jnp.ndarray]
]


@dataclasses.dataclass(frozen=True)
class TrainingConfig:
  """
  The settings of a training run. run.PRODUCTION holds the production run's.
  """

  # The seed of the model's initialisation and the training keys.
  seed: int
  max_steps: int
  # Training stops once the loss falls below this.
  target_loss: float
  # The geometric SGDR learning-rate schedule (see scheduler.py).
  learning_rate: float
  peak_learning_rate: float
  kick_period_0: int
  kick_period_mult: float
  max_impulse_steps: int
  # Loss weights. At w_bao = 0 the step leaves BAO out.
  w_efe: float
  w_sn: float
  w_bao: float
  w_sn_cover: float
  # Steps between the adaptive penalty checks.
  adaptive_check_interval: int


@contextmanager
def _get_log_writer(
  log_path: str | None, fieldnames: list[str], resume: bool = False
):
  """Helper to handle optional CSV logging."""
  if log_path is None:
    yield None
  else:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    file_exists = os.path.exists(log_path) and os.path.getsize(log_path) > 0
    mode = "a" if (resume and file_exists) else "w"
    with open(log_path, mode=mode, newline="") as log_file:
      log_writer = csv.DictWriter(log_file, fieldnames=fieldnames)
      if not (resume and file_exists):
        log_writer.writeheader()
      yield log_writer, log_file


def save_checkpoint(
  path: str,
  model: eqx.Module,
  opt_state: optax.OptState,
  state: TrainingState,
) -> None:
  """Helper to serialize model leaves, opt_state, and meta state atomically."""
  os.makedirs(os.path.dirname(path), exist_ok=True)
  eqx.tree_serialise_leaves(path, model)
  eqx.tree_serialise_leaves(path + ".opt", opt_state)
  save_meta(path + ".meta", state)


def save_failed_checkpoint(
  path: str,
  model: eqx.Module,
  opt_state: optax.OptState,
  failed: FailedStep,
) -> None:
  """Serializes the model and opt_state a failed step took, and its meta."""
  os.makedirs(os.path.dirname(path), exist_ok=True)
  eqx.tree_serialise_leaves(path, model)
  eqx.tree_serialise_leaves(path + ".opt", opt_state)
  save_failed_meta(path + ".meta", failed)


def _save_failure(
  checkpoint_path: str | None,
  model: eqx.Module,
  opt_state: optax.OptState,
  step: int,
  learning_rate: jnp.ndarray,
  key: jnp.ndarray,
  lambdas: dict[str, jnp.ndarray],
  w_penalties: dict[str, jnp.ndarray],
  metrics: dict,
) -> None:
  """
  Saves a failed step's inputs and the metrics it returned, if any, to the
  failure checkpoint beside checkpoint_path.
  """
  if not checkpoint_path:
    return
  failed_path = checkpoint_path.replace(".eqx", "_failed.eqx")
  failed = FailedStep(
    step=step,
    learning_rate=float(learning_rate),
    key=[int(word) for word in jax.device_get(key)],
    lambdas={k: float(v) for k, v in lambdas.items()},
    w_penalties={k: float(v) for k, v in w_penalties.items()},
    metrics={k: float(v) for k, v in metrics.items()},
  )
  save_failed_checkpoint(failed_path, model, opt_state, failed)
  print(f"The step's inputs are saved at {failed_path}.")


def _training_state(
  step: int,
  l_sn: float,
  score: float,
  score_terms: dict[str, float],
  constraints: dict[str, ConstraintManager],
) -> TrainingState:
  return TrainingState(
    step=step,
    l_sn=l_sn,
    score=score,
    score_terms=score_terms,
    constraints=ConstraintStates(
      **{
        field: constraints[k].to_state()
        for k, field in CHECKPOINT_FIELDS.items()
      }
    ),
  )


def starting_constraints() -> dict[str, ConstraintManager]:
  """Each constraint's manager at its starting weight."""
  return {
    k: ConstraintManager.starting_at(START_WEIGHTS[k])
    for k in CONSTRAINT_METRICS
  }


def penalty_arrays(
  constraints: dict[str, ConstraintManager],
) -> tuple[dict[str, jnp.ndarray], dict[str, jnp.ndarray]]:
  """Each constraint's multiplier and penalty weight, as the step takes them."""
  lambdas = {}
  w_penalties = {}
  for k, m in constraints.items():
    lam, w = m.get_arrays()
    lambdas[k] = jnp.array(lam)
    w_penalties[k] = jnp.array(w)
  return lambdas, w_penalties


def step_data(data: TrainingData) -> tuple[jnp.ndarray, ...]:
  """
  The data arguments of the training step, in its order: the distinct
  supernova rays (see data.unique_rays), the supernova distance moduli and
  their errors, and the BAO data.
  """
  sn_data, bao_data = data
  sn_z, sn_mu, sn_err, sn_dir = sn_data
  ray_z, ray_dir, ray_index = unique_rays(sn_z, sn_dir)
  return (ray_z, ray_dir, ray_index, sn_mu, sn_err, *bao_data)


def step_learning_rate(step: int, config: TrainingConfig) -> jnp.ndarray:
  """The learning rate of the given step on the geometric SGDR schedule."""
  return jnp.asarray(
    sgdr_learning_rate(
      step,
      config.learning_rate,
      config.peak_learning_rate,
      config.kick_period_0,
      config.kick_period_mult,
      config.max_impulse_steps,
    )
  )


def collocation_points(key: jax.Array) -> tuple[jnp.ndarray, jnp.ndarray]:
  """
  The field-equation and energy-condition points, and the CMB boundary
  slice, drawn from key.

  Domain bounds follow a = 1/(1+z), t = 5a - 4, so t=1 is z=0 (today) and
  t=-4 is z~999 (recombination). That is why the CMB constraints sit at the
  far end. This mapping fixes where each constraint is applied; the network
  learns the metric freely within it.
  """
  k_active, k_inactive, k_observer, k_cmb = jax.random.split(key, 4)

  # Field-equation and energy-condition points: the box in two time tiers,
  # and a tier around the observer at late times (see sampling.py). The
  # physics terms average over all of them together.
  coords = jnp.concatenate(
    [
      sample_cube(k_active, N_ACTIVE, T_ACTIVE),
      sample_cube(k_inactive, N_INACTIVE, T_INACTIVE),
      sample_ball(
        k_observer,
        N_OBSERVER,
        T_OBSERVER,
        OBSERVER_COORDS[1:],
        OBSERVER_RADIUS,
      ),
    ],
    axis=0,
  )

  # The narrow CMB boundary slice for the deep-past priors.
  coords_cmb = sample_cube(k_cmb, N_CMB, T_CMB)
  return coords, coords_cmb


@eqx.filter_jit
def score_quantities(
  model: MetricNN, coords: jnp.ndarray, coords_cmb: jnp.ndarray
) -> dict[str, jnp.ndarray]:
  """
  The selection score's raw means: the field-equation and energy-condition
  ratios (see selection.efe_point_ratios) over coords, and the CMB fractions
  (see loss.cmb_fractions) over coords_cmb.
  """
  kappa_rho_0 = model.get_cosmology_today()[0][0]
  diagnostics = jax.vmap(lambda c: get_efe_loss(model, c, kappa_rho_0)[4])(
    coords
  )
  efe_rel_sq, energy_rel_sq = efe_point_ratios(diagnostics)
  metric = model.fixed_scale()
  shear, contraction, gradient = jax.vmap(lambda c: cmb_fractions(metric, c))(
    coords_cmb
  )
  return {
    RAW_SHEAR_FRACTION: jnp.mean(shear),
    RAW_CONTRACTION_FRACTION: jnp.mean(contraction),
    RAW_GRADIENT_SQ: jnp.mean(gradient**2),
    RAW_EFE_REL_SQ: jnp.mean(efe_rel_sq),
    RAW_ENERGY_REL_SQ: jnp.mean(energy_rel_sq),
  }


def make_optimizer() -> optax.GradientTransformation:
  """
  Adam, at the learning rate the step sets in its state (see make_step), so
  the schedule is computed on the host in exact arithmetic.
  """

  # Use gradient clipping to stabilize training for the MLP, but let the
  # matter density learn independently so it is not suppressed. It lives in
  # log space, so a step of ~1e-2 moves the density by ~1%.
  def label_fn(tree):
    labels = jax.tree_util.tree_map(lambda _: "mlp", tree)
    return eqx.tree_at(
      lambda m: m.kappa_rho_0_raw,
      labels,
      "density",
      is_leaf=lambda x: x is None,
    )

  def optimizer(learning_rate):
    return optax.multi_transform(
      {
        "mlp": optax.chain(
          optax.clip_by_global_norm(1.0), optax.adam(learning_rate)
        ),
        "density": optax.adam(learning_rate * 100.0),
      },
      label_fn,
    )

  return optax.inject_hyperparams(optimizer)(learning_rate=0.0)


def make_loss(
  config: TrainingConfig,
) -> Callable[..., tuple[jnp.ndarray, dict[str, jnp.ndarray]]]:
  """
  The full training loss, with fresh collocation points drawn from the key.
  It takes (model, key, *step_data(data), lambdas, w_penalties) and returns
  the loss and the step's metrics. make_step differentiates it with
  respect to the model.
  """

  def loss_fn(
    model: MetricNN,
    key: jax.Array,
    ray_z: jnp.ndarray,
    ray_dir: jnp.ndarray,
    ray_index: jnp.ndarray,
    sn_mu: jnp.ndarray,
    sn_err: jnp.ndarray,
    bao_z: jnp.ndarray,
    bao_dm: jnp.ndarray,
    bao_dh: jnp.ndarray,
    bao_cov: jnp.ndarray,
    lambdas: dict[str, jnp.ndarray],
    w_penalties: dict[str, jnp.ndarray],
  ) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
    coords, coords_cmb = collocation_points(key)

    # Compute matter density and Omega_m today in a single pass to avoid
    # redundant AD evaluations.
    kappa_rho_0_today, omega_m_today = model.get_cosmology_today()

    # The metric with its observer scale evaluated once, for the terms
    # that call it repeatedly, such as the ray tracer's ODE solves.
    metric = model.fixed_scale()

    # 1. Physics Loss (EFE residuals, field-equation and energy-condition
    # penalties)
    v_efe_loss = jax.vmap(
      lambda c: get_efe_loss(model, c, kappa_rho_0_today[0])
    )
    (
      l_phys_raw_vals,
      efe_violations,
      energy_violations,
      w_4d_vals,
      _,
    ) = v_efe_loss(coords)

    # The 4D Spatial Curriculum weights the EFE residual point-wise; the
    # field-equation and energy-condition penalties sit outside it.
    total_phys = physics_loss(
      l_phys_raw_vals,
      w_4d_vals,
      config.w_efe,
      efe_violations,
      lambdas[METRIC_EFE],
      w_penalties[METRIC_EFE],
      energy_violations,
      lambdas[METRIC_ENERGY],
      w_penalties[METRIC_ENERGY],
    )

    # 1.5 CMB Boundary Penalties (Deep Past).
    shear_fraction, contraction_fraction, gradient = jax.vmap(
      lambda c: cmb_fractions(metric, c)
    )(coords_cmb)
    cmb_means = {
      k: jnp.mean(v)
      for k, v in zip(
        CMB_CONSTRAINTS,
        cmb_violations(shear_fraction, contraction_fraction, gradient),
        strict=True,
      )
    }
    cmb_penalty = sum(
      augmented_lagrangian_penalty(cmb_means[k], lambdas[k], w_penalties[k])
      for k in CMB_CONSTRAINTS
    )

    # Means for logging and lambda update
    l_phys = jnp.mean(l_phys_raw_vals)
    l_efe = jnp.mean(efe_violations)
    l_energy = jnp.mean(energy_violations)
    mean_w_spatial = jnp.mean(w_4d_vals)

    # 2. Data Loss (Supernova chi-squared)
    l_sn, l_sn_cover = get_data_loss(
      metric, ray_z, ray_dir, ray_index, sn_mu, sn_err
    )

    # 3. BAO Loss (3D Chi-squared), traced only when it is weighted.
    l_bao = (
      get_bao_loss(metric, bao_z, bao_dm, bao_dh, bao_cov)
      if config.w_bao > 0.0
      else jnp.array(0.0)
    )

    # Total Loss combines the physics loss (spatially weighted EFE + AL
    # field equations and energy conditions) with the global data losses
    # and CMB constraints.
    total_loss = (
      total_phys
      + cmb_penalty
      + config.w_sn * l_sn
      + config.w_bao * l_bao
      + config.w_sn_cover * l_sn_cover
    )
    return total_loss, {
      METRIC_LOSS: total_loss,
      METRIC_PHYS: l_phys,
      METRIC_EFE: l_efe,
      METRIC_ENERGY: l_energy,
      **cmb_means,
      METRIC_SN: l_sn,
      METRIC_BAO: l_bao,
      METRIC_SN_COVER: l_sn_cover,
      METRIC_OMEGA_M: omega_m_today[0],
      METRIC_KAPPA_RHO_0: kappa_rho_0_today[0],
      METRIC_MEAN_W_SPATIAL: mean_w_spatial,
    }

  return loss_fn


def make_step(
  optimizer: optax.GradientTransformation, config: TrainingConfig
) -> Callable[..., StepResult]:
  """
  The jitted training step: one optimizer update of the model on the full
  loss (see make_loss), with fresh collocation points drawn from the key and
  the learning rate from step_learning_rate. It takes
  (model, opt_state, key, learning_rate, *step_data(data), lambdas,
  w_penalties). Its metrics include METRIC_WEIGHTS_FINITE, whether every
  weight is finite after the update.
  """
  loss_fn = make_loss(config)

  @eqx.filter_jit
  def step(
    model: MetricNN,
    opt_state: optax.OptState,
    key: jax.Array,
    learning_rate: jnp.ndarray,
    ray_z: jnp.ndarray,
    ray_dir: jnp.ndarray,
    ray_index: jnp.ndarray,
    sn_mu: jnp.ndarray,
    sn_err: jnp.ndarray,
    bao_z: jnp.ndarray,
    bao_dm: jnp.ndarray,
    bao_dh: jnp.ndarray,
    bao_cov: jnp.ndarray,
    lambdas: dict[str, jnp.ndarray],
    w_penalties: dict[str, jnp.ndarray],
  ) -> StepResult:
    (loss, metrics), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
      model,
      key,
      ray_z,
      ray_dir,
      ray_index,
      sn_mu,
      sn_err,
      bao_z,
      bao_dm,
      bao_dh,
      bao_cov,
      lambdas,
      w_penalties,
    )

    opt_state = optax.tree_utils.tree_set(
      opt_state, learning_rate=learning_rate
    )
    updates, opt_state = optimizer.update(
      grads, opt_state, eqx.filter(model, eqx.is_array)
    )
    model = eqx.apply_updates(model, updates)

    # Projected Gradient Descent: keep the matter density between the baryons
    # and the total matter.
    model = clip_matter_density(model)

    # A NaN gradient on a step whose loss is finite shows up here first.
    weights_finite = jnp.all(
      jnp.stack(
        [
          jnp.all(jnp.isfinite(leaf))
          for leaf in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array))
        ]
      )
    )
    return (
      model,
      opt_state,
      loss,
      {**metrics, METRIC_WEIGHTS_FINITE: weights_finite},
    )

  return step


def train_model(
  model: MetricNN,
  data: TrainingData,
  key: jax.Array,
  config: TrainingConfig,
  log_path: str | None,
  penalty_log_path: str | None,
  checkpoint_path: str | None,
  resume: bool,
) -> MetricNN:
  """
  Executes the training loop for the PINN.
  Minimizes combined EFE and Data residuals with early stopping and telemetry.
  """
  optimizer = make_optimizer()
  opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
  inputs = step_data(data)
  step = make_step(optimizer, config)
  score_points = collocation_points(jax.random.PRNGKey(SCORE_POINTS_SEED))
  # The supernova count, for the data gate: the ray index has one entry per
  # supernova.
  n_supernovae = len(inputs[2])

  # Training State for early stopping
  best_step: int | None = None
  best_score = float("inf")
  start_step = 0

  constraints = starting_constraints()

  if resume and checkpoint_path:
    latest_path = checkpoint_path.replace(".eqx", "_latest.eqx")
    meta_path = latest_path + ".meta"
    opt_path = latest_path + ".opt"
    state = load_meta(meta_path)

    # The saved step has already run; resume with the one after it.
    start_step = state.step + 1
    best_step, best_score = load_best(checkpoint_path + ".meta")

    saved = state.constraints
    for k, field in CHECKPOINT_FIELDS.items():
      constraints[k] = ConstraintManager.from_state(
        getattr(saved, field), w_min=START_WEIGHTS[k]
      )

    if os.path.exists(opt_path):
      opt_state = eqx.tree_deserialise_leaves(opt_path, opt_state)

  with (
    _get_log_writer(log_path, CSV_FIELDNAMES, resume=resume) as writer_context,
    _get_log_writer(
      penalty_log_path, PENALTY_LOG_FIELDNAMES, resume=resume
    ) as penalty_writer_context,
  ):
    for i in range(config.max_steps):
      current_step = start_step + i

      # Stop once a full SGDR cycle has passed without a new best step. Until
      # the first best step, max_steps is the bound.
      if best_step is not None and full_cycle_without_improvement(
        current_step,
        best_step,
        config.kick_period_0,
        config.kick_period_mult,
      ):
        print(
          f"No new best step since step {best_step}; "
          f"stopping at step {current_step}."
        )
        break

      key, subkey = jax.random.split(key)

      lambdas, w_penalties = penalty_arrays(constraints)
      learning_rate = step_learning_rate(current_step, config)

      # The step's inputs, for the failure checkpoint.
      step_inputs = (current_step, learning_rate, subkey, lambdas, w_penalties)

      # A step that raises, such as from a failed ray solve, ends the run
      # with its inputs in the failure checkpoint, and the error propagates.
      try:
        next_model, next_opt_state, _, metrics = step(
          model,
          opt_state,
          subkey,
          learning_rate,
          *inputs,
          lambdas,
          w_penalties,
        )
        # One device-to-host transfer for every metric of the step.
        metrics = jax.device_get(metrics)
      except eqx.EquinoxRuntimeError:
        print(f"CRITICAL: step {current_step} raised.")
        _save_failure(checkpoint_path, model, opt_state, *step_inputs, {})
        raise

      current_loss = float(metrics[METRIC_LOSS])

      # A step whose loss or updated weights are not finite ends the run. Its
      # inputs go to the failure checkpoint for scripts/replay_failed_step.py,
      # and its update reaches neither the model, the constraints, the logs
      # nor the latest checkpoint.
      if not (math.isfinite(current_loss) and metrics[METRIC_WEIGHTS_FINITE]):
        non_finite = sorted(
          k for k, v in metrics.items() if not math.isfinite(float(v))
        )
        print(
          f"CRITICAL: step {current_step} is not finite: loss {current_loss}, "
          f"weights finite {bool(metrics[METRIC_WEIGHTS_FINITE])}, "
          f"non-finite metrics {non_finite}."
        )
        _save_failure(checkpoint_path, model, opt_state, *step_inputs, metrics)
        break

      current_sn = float(metrics[METRIC_SN])
      logged = i % LOG_INTERVAL == 0

      # A logged step scores the weights the step was evaluated on, before
      # its update, on the fixed score points. The step's supernova fit and
      # coverage are those weights' too, and the best checkpoint holds them.
      if logged:
        quantities = jax.device_get(score_quantities(model, *score_points))
        score_terms = selection_terms(
          shear_fraction=float(quantities[RAW_SHEAR_FRACTION]),
          contraction_fraction=float(quantities[RAW_CONTRACTION_FRACTION]),
          gradient_sq=float(quantities[RAW_GRADIENT_SQ]),
          efe_rel_sq=float(quantities[RAW_EFE_REL_SQ]),
          energy_rel_sq=float(quantities[RAW_ENERGY_REL_SQ]),
        )
        current_score = selection_score(score_terms)

        # The best checkpoint is the lowest selection score among the steps
        # that fit the supernovae (see selection.py). Until a step does,
        # there is no best checkpoint.
        fits = passes_data_gate(
          current_sn, float(metrics[METRIC_SN_COVER]), n_supernovae
        )
        if fits and current_score < best_score:
          best_score = current_score
          best_step = current_step
          if checkpoint_path:
            breakdown = ", ".join(
              f"{k} {v:.2e}" for k, v in score_terms.items()
            )
            print(
              f"Saving best model at step {current_step}: "
              f"score {current_score:.3e}, chi^2/N {current_sn:.3f}\n"
              f"  ({breakdown})"
            )
            save_checkpoint(
              checkpoint_path,
              model,
              opt_state,
              _training_state(
                current_step,
                current_sn,
                current_score,
                score_terms,
                constraints,
              ),
            )

      model, opt_state = next_model, next_opt_state

      # Update Constraints
      for k in CONSTRAINT_METRICS:
        manager = constraints[k]
        val = float(metrics[k])
        action = manager.update(
          val, current_step, config.adaptive_check_interval
        )
        if action in (PenaltyAction.BUMPED, PenaltyAction.DECAYED):
          w_val = manager.scheduler.w_penalty
          verb = "bumped" if action == PenaltyAction.BUMPED else "decayed"
          print(f"Adaptive Penalty: {k} {verb} to {w_val:.1f}")
          if penalty_writer_context:
            p_writer, p_file = penalty_writer_context
            p_writer.writerow(
              {
                "step": current_step,
                "constraint": k,
                "action": action.value,
                "w_penalty": f"{w_val:.6e}",
                "lambda_val": f"{manager.lambda_val:.6e}",
              }
            )
            p_file.flush()

      # Logging & Telemetry
      if writer_context and logged:
        log_writer, log_file = writer_context
        row: dict[str, int | str] = {
          "step": current_step,
          METRIC_SCORE: f"{current_score:.6e}",
        }
        for k in CSV_FIELDNAMES:
          if k not in row:
            row[k] = f"{float(metrics[k]):.6e}"
        log_writer.writerow(row)
        log_file.flush()

        # Continually save the latest state so resumption never loses progress
        if checkpoint_path:
          latest_path = checkpoint_path.replace(".eqx", "_latest.eqx")
          save_checkpoint(
            latest_path,
            model,
            opt_state,
            _training_state(
              current_step,
              current_sn,
              current_score,
              score_terms,
              constraints,
            ),
          )

      if i % (10 * LOG_INTERVAL) == 0:
        print(
          f"step {current_step}, loss: {current_loss:.3e} | "
          f"{METRIC_SCORE}: {current_score:.3e}"
        )

      if current_loss < config.target_loss:
        print(
          f"Target loss reached at step {current_step}. "
          f"Final loss: {current_loss:.6e}"
        )
        break

  return model
