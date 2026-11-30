import math

import jax.numpy as jnp
import pytest

from src.training.loss import EfeDiagnostics
from src.training.selection import (
  CMB_ACCURACY,
  SCORE_TERMS,
  SIGMA_EFE,
  SIGMA_ENERGY,
  SN_GATE_SIGMAS,
  TERM_EFE,
  TERM_ENERGY,
  TERM_EXPAND,
  TERM_HOMOGENEITY,
  TERM_SHEAR,
  efe_point_ratios,
  passes_data_gate,
  selection_score,
  selection_terms,
)

# The Pantheon+ supernova count the production gate is set for.
N_SUPERNOVAE = 1701


def test_efe_point_ratios_are_relative_to_the_matter_term():
  efe, energy = efe_point_ratios(
    EfeDiagnostics(
      residual_sq=jnp.array(4e-4),
      kappa_rho=jnp.array(0.1),
      energy_violation=jnp.array(0.002),
    )
  )

  assert jnp.allclose(efe, 4e-4 / 0.1**2)
  assert jnp.allclose(energy, (0.002 / 0.1) ** 2)


def test_efe_point_ratios_vacuum_scores_zero():
  efe, energy = efe_point_ratios(
    EfeDiagnostics(
      residual_sq=jnp.array(0.0),
      kappa_rho=jnp.array(0.0),
      energy_violation=jnp.array(0.0),
    )
  )

  assert efe == 0.0
  assert energy == 0.0


def test_selection_terms_are_in_accuracy_units():
  terms = selection_terms(
    shear_fraction=CMB_ACCURACY**2,
    contraction_fraction=4 * CMB_ACCURACY**2,
    gradient_sq=9 * CMB_ACCURACY**2,
    efe_rel_sq=SIGMA_EFE**2,
    energy_rel_sq=0.25 * SIGMA_ENERGY**2,
  )

  assert set(terms) == set(SCORE_TERMS)
  assert terms[TERM_SHEAR] == pytest.approx(1.0)
  assert terms[TERM_EXPAND] == pytest.approx(4.0)
  assert terms[TERM_HOMOGENEITY] == pytest.approx(9.0)
  assert terms[TERM_EFE] == pytest.approx(1.0)
  assert terms[TERM_ENERGY] == pytest.approx(0.25)


def test_selection_score_sums_log_one_plus_each_term():
  terms = {name: float(i) for i, name in enumerate(SCORE_TERMS)}

  expected = sum(math.log1p(i) for i in range(len(SCORE_TERMS)))
  assert selection_score(terms) == pytest.approx(expected)


def test_a_model_inside_every_accuracy_scores_zero():
  assert selection_score({name: 0.0 for name in SCORE_TERMS}) == 0.0


def test_halving_any_term_far_outside_its_accuracy_counts_the_same():
  base = {name: 0.0 for name in SCORE_TERMS}
  far_shear = {**base, TERM_SHEAR: 1e6, TERM_EFE: 1e2}
  halved_shear = {**far_shear, TERM_SHEAR: 5e5}
  halved_efe = {**far_shear, TERM_EFE: 5e1}

  shear_gain = selection_score(far_shear) - selection_score(halved_shear)
  efe_gain = selection_score(far_shear) - selection_score(halved_efe)
  assert shear_gain == pytest.approx(efe_gain, rel=2e-2)


def test_a_large_term_does_not_drown_a_tenfold_change_in_a_small_one():
  # The shear term doubles while the field-equation term falls tenfold. The
  # shear term is ten thousand times the larger, and the field equations
  # still win.
  base = {name: 0.0 for name in SCORE_TERMS}
  before = {**base, TERM_SHEAR: 1e6, TERM_EFE: 1e2}
  after = {**base, TERM_SHEAR: 2e6, TERM_EFE: 1e1}

  assert selection_score(after) < selection_score(before)


def test_data_gate_passes_a_fit_at_its_bound_with_every_ray_reached():
  bound = 1.0 + SN_GATE_SIGMAS * math.sqrt(2.0 / N_SUPERNOVAE)

  assert passes_data_gate(bound, 0.0, N_SUPERNOVAE)


def test_data_gate_fails_a_fit_above_its_bound():
  bound = 1.0 + SN_GATE_SIGMAS * math.sqrt(2.0 / N_SUPERNOVAE)

  assert not passes_data_gate(bound + 1e-3, 0.0, N_SUPERNOVAE)


def test_data_gate_fails_any_unreached_supernova():
  assert not passes_data_gate(0.9, 1e-6, N_SUPERNOVAE)


def test_data_gate_passes_a_fit_below_one():
  assert passes_data_gate(0.45, 0.0, N_SUPERNOVAE)
