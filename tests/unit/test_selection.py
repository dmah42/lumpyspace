import jax.numpy as jnp
import pytest

from src.training.loss import EfeDiagnostics
from src.training.selection import (
  CMB_ACCURACY,
  SCORE_TERMS,
  SIGMA_EFE,
  SIGMA_ENERGY,
  SIGMA_Z,
  TERM_EFE,
  TERM_ENERGY,
  TERM_EXPAND,
  TERM_HOMOGENEITY,
  TERM_SHEAR,
  TERM_SN,
  TERM_SN_COVER,
  efe_point_ratios,
  selection_score,
  selection_terms,
)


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
    l_sn=0.9,
    cover_sq=SIGMA_Z**2,
    shear_fraction=CMB_ACCURACY**2,
    contraction_fraction=4 * CMB_ACCURACY**2,
    gradient_sq=9 * CMB_ACCURACY**2,
    efe_rel_sq=SIGMA_EFE**2,
    energy_rel_sq=0.25 * SIGMA_ENERGY**2,
  )

  assert set(terms) == set(SCORE_TERMS)
  assert terms[TERM_SN] == 0.9
  assert terms[TERM_SN_COVER] == pytest.approx(1.0)
  assert terms[TERM_SHEAR] == pytest.approx(1.0)
  assert terms[TERM_EXPAND] == pytest.approx(4.0)
  assert terms[TERM_HOMOGENEITY] == pytest.approx(9.0)
  assert terms[TERM_EFE] == pytest.approx(1.0)
  assert terms[TERM_ENERGY] == pytest.approx(0.25)


def test_selection_score_is_the_sum_of_terms():
  terms = {name: float(i) for i, name in enumerate(SCORE_TERMS)}

  assert selection_score(terms) == pytest.approx(sum(range(len(SCORE_TERMS))))


def test_lower_score_wins_whichever_terms_differ():
  # A better fit with an unbalanced field equation loses to a slightly worse
  # fit that balances it.
  base = dict(
    cover_sq=0.0,
    shear_fraction=0.0,
    contraction_fraction=0.0,
    gradient_sq=0.0,
    energy_rel_sq=0.0,
  )
  good_fit = selection_terms(l_sn=0.9, efe_rel_sq=SIGMA_EFE**2 * 10, **base)
  good_physics = selection_terms(l_sn=1.1, efe_rel_sq=SIGMA_EFE**2, **base)

  assert selection_score(good_physics) < selection_score(good_fit)
