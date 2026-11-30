"""
Selection of the best checkpoint: a gate on the supernova data, then a rank
on the physics.

A step qualifies when every supernova ray reaches its source and chi^2/N is
within SN_GATE_SIGMAS standard deviations of 1, the spread of chi^2/N for a
model that fits. Among the steps that qualify, the best has the lowest
selection score

  S = sum_k log(1 + r_k)

over the field-equation, energy-condition and three CMB terms. Each r_k is a
mean squared deviation in units of how precisely that quantity is known, so
r_k of order 1 means "as good as the accuracy allows". The log counts the
same relative change in any term equally, wherever the term sits: a term far
outside its accuracy moves S by the same amount for halving as one close to
it. A term within its accuracy adds about r_k. The training loss does not see
the gate or the score.
"""

import math

import jax.numpy as jnp

from src.training.loss import (
  CMB_ACCURACY,
  EFE_ACCURACY,
  KAPPA_RHO_FLOOR,
  EfeDiagnostics,
)

# The gate's width: chi^2/N of N supernovae fitted to their errors has
# standard deviation sqrt(2 / N) about 1.
SN_GATE_SIGMAS = 3.0
# The field equations hold to EFE_ACCURACY, 1% of the local matter term, the
# tolerance of their constraint. The energy conditions hold to the same 1%.
SIGMA_EFE = EFE_ACCURACY
SIGMA_ENERGY = 1e-2

METRIC_SCORE = "score"

# The score's raw means over its points.
RAW_SHEAR_FRACTION = "shear_fraction"
RAW_CONTRACTION_FRACTION = "contraction_fraction"
RAW_GRADIENT_SQ = "gradient_sq"
RAW_EFE_REL_SQ = "efe_rel_sq"
RAW_ENERGY_REL_SQ = "energy_rel_sq"

# Score terms, in accuracy units.
TERM_SHEAR = "shear"
TERM_EXPAND = "expand"
TERM_HOMOGENEITY = "homogeneity"
TERM_EFE = "efe"
TERM_ENERGY = "energy"
SCORE_TERMS = (
  TERM_SHEAR,
  TERM_EXPAND,
  TERM_HOMOGENEITY,
  TERM_EFE,
  TERM_ENERGY,
)


def efe_point_ratios(
  diagnostics: EfeDiagnostics,
) -> tuple[jnp.ndarray, jnp.ndarray]:
  """
  Field-equation residual and energy-condition violation relative to the
  local matter term: (residual / kappa rho)^2 and
  (energy_condition_violation / kappa rho)^2.
  """
  kappa_rho = jnp.maximum(diagnostics.kappa_rho, KAPPA_RHO_FLOOR)
  efe = diagnostics.residual_sq / kappa_rho**2
  energy = (diagnostics.energy_violation / kappa_rho) ** 2
  return efe, energy


def passes_data_gate(l_sn: float, l_sn_cover: float, n_supernovae: int) -> bool:
  """
  Whether a step fits the supernovae: every ray reaches its source, so the
  coverage shortfall l_sn_cover is zero, and chi^2/N is at most
  1 + SN_GATE_SIGMAS sqrt(2 / N). A chi^2/N below 1 passes.
  """
  bound = 1.0 + SN_GATE_SIGMAS * math.sqrt(2.0 / n_supernovae)
  return l_sn_cover == 0.0 and l_sn <= bound


def selection_terms(
  shear_fraction: float,
  contraction_fraction: float,
  gradient_sq: float,
  efe_rel_sq: float,
  energy_rel_sq: float,
) -> dict[str, float]:
  """Converts the score's raw means into accuracy units."""
  cmb_var = CMB_ACCURACY**2
  return {
    TERM_SHEAR: shear_fraction / cmb_var,
    TERM_EXPAND: contraction_fraction / cmb_var,
    TERM_HOMOGENEITY: gradient_sq / cmb_var,
    TERM_EFE: efe_rel_sq / SIGMA_EFE**2,
    TERM_ENERGY: energy_rel_sq / SIGMA_ENERGY**2,
  }


def selection_score(terms: dict[str, float]) -> float:
  """The selection score: the sum of log(1 + term) over the terms."""
  return float(sum(math.log1p(v) for v in terms.values()))
