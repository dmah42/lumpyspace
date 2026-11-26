"""
Training library for the PINN, including early stopping and telemetry.
"""

import csv
import os
from contextlib import contextmanager

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from src.core.metric import OBSERVER_COORDS, MetricNN, clip_matter_density
from src.training.checkpoint import (
  ConstraintStates,
  TrainingState,
  load_best,
  load_meta,
  save_meta,
)
from src.training.constraints import ConstraintManager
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
  get_bao_loss,
  get_cmb_loss,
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
  create_geometric_sgdr_schedule,
  full_cycle_without_improvement,
)
from src.training.selection import (
  METRIC_SCORE,
  RAW_CONTRACTION_FRACTION,
  RAW_COVER_SQ,
  RAW_EFE_REL_SQ,
  RAW_ENERGY_REL_SQ,
  RAW_GRADIENT_SQ,
  RAW_SHEAR_FRACTION,
  cmb_point_ratios,
  efe_point_ratios,
  selection_score,
  selection_terms,
)

# Starting penalty weight per constraint, which is also its floor. At 100, a
# violation of order 1 costs about as much as a mediocre supernova fit. The
# CMB violations are fractions of order 1. The energy-condition violation, a
# sum of curvature hinges (see energy_condition_violation), is unbounded, and
# is of order 1 early in training, while the supernova term shapes the
# geometry fastest. The field-equation violation, the residual over the local
# matter term, is of order EFE_START_SCALE early in training, so its weight
# starts where that violation costs about 50.
EFE_START_SCALE = 100.0
START_WEIGHTS = {
  METRIC_EFE: 100.0 / EFE_START_SCALE**2,
  METRIC_ENERGY: 100.0,
  METRIC_EXPAND: START_W,
  METRIC_SHEAR: START_W,
  METRIC_SPATIAL: START_W,
}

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
      efe=constraints[METRIC_EFE].to_state(),
      energy=constraints[METRIC_ENERGY].to_state(),
      expand=constraints[METRIC_EXPAND].to_state(),
      shear=constraints[METRIC_SHEAR].to_state(),
      spatial=constraints[METRIC_SPATIAL].to_state(),
    ),
  )


def train_model(
  # MetricNN, not eqx.Module: this function reaches for kappa_rho_0_raw,
  # get_cosmology_today() and get_spatial_weight(), so the wider annotation
  # was claiming a generality the body does not have.
  model: MetricNN,
  data: tuple[
    # Supernovae: (z, mu, mu_err, direction)
    tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
    # BAO: (z, dm_obs, dh_obs, cov_inv)
    tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray],
  ],
  key: jax.Array,
  max_steps: int = 10000,
  learning_rate: float = 1e-4,
  target_loss: float = 1e-6,
  kick_period_0: int = 500,
  kick_period_mult: float = 1.5,
  peak_learning_rate: float = 1e-3,
  log_path: str | None = "logs/training_metrics.csv",
  penalty_log_path: str | None = "logs/penalty_events.csv",
  checkpoint_path: str | None = None,
  w_efe: float = 1.0,
  w_sn: float = 10.0,
  w_bao: float = 0.5,
  # Sized so that leaving a source unreachable is never cheaper than fitting
  # it badly: w_sn_cover * (typical shortfall ~ 0.25) >= w_sn * (chi^2 of a
  # bad fit ~ 50). Safe to set high because l_sn_cover is a hinge - it is
  # exactly zero once coverage is achieved, so it costs nothing at
  # convergence, unlike a weight on a term with a nonzero floor.
  w_sn_cover: float = 2000.0,
  adaptive_check_interval: int = 1000,
  best_warmup_steps: int = 1000,
  resume: bool = False,
  max_impulse_steps: int = 100,
) -> MetricNN:
  """
  Executes the training loop for the PINN.
  Minimizes combined EFE and Data residuals with early stopping and telemetry.
  """

  lr_schedule = create_geometric_sgdr_schedule(
    learning_rate=learning_rate,
    peak_learning_rate=peak_learning_rate,
    kick_period_0=kick_period_0,
    kick_period_mult=kick_period_mult,
    max_impulse_steps=max_impulse_steps,
  )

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

  optimizers = {
    "mlp": optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr_schedule)),
    "density": optax.adam(lambda s: lr_schedule(s) * 100.0),
  }

  optimizer = optax.multi_transform(optimizers, label_fn)
  opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

  sn_data, bao_data = data
  sn_z, sn_mu, sn_err, sn_dir = sn_data
  bao_z, bao_dm, bao_dh, bao_cov = bao_data

  @eqx.filter_jit
  def step(
    model: MetricNN,
    opt_state: optax.OptState,
    key: jax.Array,
    sn_z: jnp.ndarray,
    sn_mu: jnp.ndarray,
    sn_err: jnp.ndarray,
    sn_dir: jnp.ndarray,
    bao_z: jnp.ndarray,
    bao_dm: jnp.ndarray,
    bao_dh: jnp.ndarray,
    bao_cov: jnp.ndarray,
    lambdas: dict[str, jnp.ndarray],
    w_penalties: dict[str, jnp.ndarray],
  ) -> tuple[MetricNN, optax.OptState, jnp.ndarray, dict[str, jnp.ndarray]]:
    # Domain bounds follow a = 1/(1+z), t = 5a - 4, so t=1 is z=0 (today)
    # and t=-4 is z~999 (recombination). That is why the CMB constraints sit
    # at the far end. This mapping fixes where each constraint is applied;
    # the network learns the metric freely within it.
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

    def loss_fn(model):
      # Compute matter density and Omega_m today in a single pass to avoid
      # redundant AD evaluations.
      kappa_rho_0_today, omega_m_today = model.get_cosmology_today()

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
        efe_diagnostics,
      ) = v_efe_loss(coords)

      # The 4D Spatial Curriculum weights the EFE residual point-wise; the
      # field-equation and energy-condition penalties sit outside it.
      total_phys = physics_loss(
        l_phys_raw_vals,
        w_4d_vals,
        w_efe,
        efe_violations,
        lambdas[METRIC_EFE],
        w_penalties[METRIC_EFE],
        energy_violations,
        lambdas[METRIC_ENERGY],
        w_penalties[METRIC_ENERGY],
      )

      # 1.5 CMB Boundary Penalties (Deep Past)
      v_cmb_loss = jax.vmap(lambda c: get_cmb_loss(model, c))
      l_expand_raw, l_shear_raw, l_spatial_raw = v_cmb_loss(coords_cmb)

      l_expand = jnp.mean(l_expand_raw)
      l_shear = jnp.mean(l_shear_raw)
      l_spatial_cmb = jnp.mean(l_spatial_raw)

      cmb_penalty = (
        augmented_lagrangian_penalty(
          l_expand, lambdas["l_expand"], w_penalties["l_expand"]
        )
        + augmented_lagrangian_penalty(
          l_shear, lambdas["l_shear"], w_penalties["l_shear"]
        )
        + augmented_lagrangian_penalty(
          l_spatial_cmb, lambdas["l_spatial"], w_penalties["l_spatial"]
        )
      )

      # Means for logging and lambda update
      l_phys = jnp.mean(l_phys_raw_vals)
      l_efe = jnp.mean(efe_violations)
      l_energy = jnp.mean(energy_violations)
      mean_w_spatial = jnp.mean(w_4d_vals)

      # 2. Data Loss (Supernova chi-squared)
      l_sn, l_sn_cover, cover_sq = get_data_loss(
        model, sn_z, sn_mu, sn_err, sn_dir
      )

      # Raw quantities for the selection score. They are returned alongside
      # the loss and never added to it, so no gradient flows through them.
      shear_fraction, contraction_fraction, gradient_sq = jax.vmap(
        lambda c: cmb_point_ratios(model, c)
      )(coords_cmb)
      efe_rel_sq, energy_rel_sq = efe_point_ratios(efe_diagnostics)

      # 3. BAO Loss (3D Chi-squared)
      l_bao = jax.lax.cond(
        w_bao > 0.0,
        lambda _: get_bao_loss(model, bao_z, bao_dm, bao_dh, bao_cov),
        lambda _: jnp.array(0.0),
        operand=None,
      )

      # Total Loss combines the physics loss (spatially weighted EFE + AL
      # field equations and energy conditions) with the global data losses
      # and CMB constraints.
      total_loss = (
        total_phys
        + cmb_penalty
        + w_sn * l_sn
        + w_bao * l_bao
        + w_sn_cover * l_sn_cover
      )
      return total_loss, {
        METRIC_LOSS: total_loss,
        METRIC_PHYS: l_phys,
        METRIC_EFE: l_efe,
        METRIC_ENERGY: l_energy,
        METRIC_EXPAND: l_expand,
        METRIC_SHEAR: l_shear,
        METRIC_SPATIAL: l_spatial_cmb,
        METRIC_SN: l_sn,
        METRIC_BAO: l_bao,
        METRIC_SN_COVER: l_sn_cover,
        METRIC_OMEGA_M: omega_m_today[0],
        METRIC_KAPPA_RHO_0: kappa_rho_0_today[0],
        METRIC_MEAN_W_SPATIAL: mean_w_spatial,
        RAW_COVER_SQ: cover_sq,
        RAW_SHEAR_FRACTION: jnp.mean(shear_fraction),
        RAW_CONTRACTION_FRACTION: jnp.mean(contraction_fraction),
        RAW_GRADIENT_SQ: jnp.mean(gradient_sq),
        RAW_EFE_REL_SQ: jnp.mean(efe_rel_sq),
        RAW_ENERGY_REL_SQ: jnp.mean(energy_rel_sq),
      }

    (loss, metrics), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
      model
    )

    updates, opt_state = optimizer.update(
      grads, opt_state, eqx.filter(model, eqx.is_array)
    )
    model = eqx.apply_updates(model, updates)

    # Projected Gradient Descent: keep the matter density between the baryons
    # and the total matter.
    model = clip_matter_density(model)
    return model, opt_state, loss, metrics

  # Training State for early stopping
  best_step: int | None = None
  best_score = float("inf")
  start_step = 0

  constraints = {
    k: ConstraintManager.starting_at(START_WEIGHTS[k])
    for k in CONSTRAINT_METRICS
  }

  if resume and checkpoint_path:
    latest_path = checkpoint_path.replace(".eqx", "_latest.eqx")
    meta_path = latest_path + ".meta"
    opt_path = latest_path + ".opt"
    state = load_meta(meta_path)

    # The saved step has already run; resume with the one after it.
    start_step = state.step + 1
    best_step, best_score = load_best(checkpoint_path + ".meta")

    saved = state.constraints
    for k, saved_state in (
      (METRIC_EFE, saved.efe),
      (METRIC_ENERGY, saved.energy),
      (METRIC_EXPAND, saved.expand),
      (METRIC_SHEAR, saved.shear),
      (METRIC_SPATIAL, saved.spatial),
    ):
      constraints[k] = ConstraintManager.from_state(
        saved_state, w_min=START_WEIGHTS[k]
      )

    if os.path.exists(opt_path):
      opt_state = eqx.tree_deserialise_leaves(opt_path, opt_state)

  with (
    _get_log_writer(log_path, CSV_FIELDNAMES, resume=resume) as writer_context,
    _get_log_writer(
      penalty_log_path, PENALTY_LOG_FIELDNAMES, resume=resume
    ) as penalty_writer_context,
  ):
    for i in range(max_steps):
      current_step = start_step + i

      # Stop once a full SGDR cycle has passed without a new best step. Until
      # the first best step, max_steps is the bound.
      if best_step is not None and full_cycle_without_improvement(
        current_step, best_step, kick_period_0, kick_period_mult
      ):
        print(
          f"No new best step since step {best_step}; "
          f"stopping at step {current_step}."
        )
        break

      key, subkey = jax.random.split(key)

      lambdas = {}
      w_penalties = {}
      for k, m in constraints.items():
        lam, w = m.get_arrays()
        lambdas[k] = jnp.array(lam)
        w_penalties[k] = jnp.array(w)

      model, opt_state, _, metrics = step(
        model,
        opt_state,
        subkey,
        sn_z,
        sn_mu,
        sn_err,
        sn_dir,
        bao_z,
        bao_dm,
        bao_dh,
        bao_cov,
        lambdas,
        w_penalties,
      )

      current_loss = float(metrics[METRIC_LOSS])
      current_sn = float(metrics[METRIC_SN])
      score_terms = selection_terms(
        l_sn=current_sn,
        cover_sq=float(metrics[RAW_COVER_SQ]),
        shear_fraction=float(metrics[RAW_SHEAR_FRACTION]),
        contraction_fraction=float(metrics[RAW_CONTRACTION_FRACTION]),
        gradient_sq=float(metrics[RAW_GRADIENT_SQ]),
        efe_rel_sq=float(metrics[RAW_EFE_REL_SQ]),
        energy_rel_sq=float(metrics[RAW_ENERGY_REL_SQ]),
      )
      current_score = selection_score(score_terms)

      # Update Constraints
      for k in CONSTRAINT_METRICS:
        manager = constraints[k]
        val = float(metrics[k])
        action = manager.update(val, current_step, adaptive_check_interval)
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
      if writer_context and i % 10 == 0:
        log_writer, log_file = writer_context
        log_writer.writerow(
          {
            "step": current_step,
            METRIC_LOSS: f"{current_loss:.6e}",
            METRIC_PHYS: f"{float(metrics[METRIC_PHYS]):.6e}",
            METRIC_EFE: f"{float(metrics[METRIC_EFE]):.6e}",
            METRIC_ENERGY: f"{float(metrics[METRIC_ENERGY]):.6e}",
            METRIC_EXPAND: f"{float(metrics[METRIC_EXPAND]):.6e}",
            METRIC_SHEAR: f"{float(metrics[METRIC_SHEAR]):.6e}",
            METRIC_SPATIAL: f"{float(metrics[METRIC_SPATIAL]):.6e}",
            METRIC_SN: f"{float(metrics[METRIC_SN]):.6e}",
            METRIC_BAO: f"{float(metrics[METRIC_BAO]):.6e}",
            METRIC_SN_COVER: f"{float(metrics[METRIC_SN_COVER]):.6e}",
            METRIC_OMEGA_M: f"{float(metrics[METRIC_OMEGA_M]):.6e}",
            METRIC_KAPPA_RHO_0: f"{float(metrics[METRIC_KAPPA_RHO_0]):.6e}",
            METRIC_SCORE: f"{current_score:.6e}",
          }
        )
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

      if i % 100 == 0:
        print(
          f"step {current_step}, loss: {current_loss:.3e} | "
          f"{METRIC_SCORE}: {current_score:.3e}"
        )

      # Early Stopping & Safety Checks
      if jnp.isnan(current_loss):
        print(f"CRITICAL: NaN loss detected at step {current_step}.")
        break

      if current_loss < target_loss:
        print(
          f"Target loss reached at step {current_step}. "
          f"Final loss: {current_loss:.6e}"
        )
        break

      # The best checkpoint is the step with the lowest selection score (see
      # selection.py). Near-Minkowski geometry scores zero on every physics
      # term and is held back only by supernova coverage, so
      # best_warmup_steps keeps the opening steps, before the geometry carries
      # structure, out of selection.
      if current_step >= best_warmup_steps and current_score < best_score:
        best_score = current_score
        best_step = current_step
        if checkpoint_path:
          breakdown = ", ".join(f"{k} {v:.2e}" for k, v in score_terms.items())
          print(
            f"Saving best model at step {current_step}: "
            f"score {current_score:.3e}\n"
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

  return model
