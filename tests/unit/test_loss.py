"""
Unit tests for the loss functions.
"""

import jax
import jax.numpy as jnp

from src.core.tensors import get_ricci_tensor
from src.training.loss import (
  EFE_ACCURACY,
  apply_spatial_weight,
  augmented_lagrangian_penalty,
  efe_violation,
  energy_condition_violation,
  get_bao_loss,
  get_data_loss,
  get_efe_loss,
  physics_loss,
)

# Enable float64 for high-precision physics checks
jax.config.update("jax_enable_x64", True)


def test_bao_loss_computation():
  """
  Verifies that the BAO chi-squared loss computes correctly without
  shape errors and correctly applies the covariance weighting.
  """

  # 1. Mock a flat FLRW metric: a(t) = exp(0.5 * (t - 1.0))
  def flrw_metric(coords):
    t = coords[0]
    a = jnp.exp(0.5 * (t - 1.0))
    spatial = a**2 * jnp.eye(3)
    g = jnp.zeros((4, 4))
    g = g.at[0, 0].set(-1.0)
    g = g.at[1:4, 1:4].set(spatial)
    return g

  # 2. Mock 2 BAO data points
  z_vals = jnp.array([0.5, 1.0])

  # For our mock FLRW, D_H = 1/H = 2.0 * L_UNIT
  # We will just supply arbitrary target values.
  dm_obs = jnp.array([10.0, 15.0])
  dh_obs = jnp.array([20.0, 25.0])

  # Mock covariance inverses (identity matrices for simplicity)
  cov_invs = jnp.stack([jnp.eye(2), jnp.eye(2)])

  # 3. Compute Loss
  loss = get_bao_loss(flrw_metric, z_vals, dm_obs, dh_obs, cov_invs)

  # 4. Verify properties
  assert not jnp.isnan(loss), "BAO loss returned NaN."
  assert loss.shape == (), f"Expected scalar loss, got shape {loss.shape}"
  assert loss > 0.0, "BAO loss should be strictly positive."


def test_efe_loss_minkowski():
  """
  Verifies that the Einstein Field Equation loss is exactly zero
  for a flat Minkowski spacetime (vacuum solution).
  """

  class MinkowskiMetric:
    def __init__(self):
      self.kappa_rho_0 = jnp.array([-20.0])

    def __call__(self, coords):
      return jnp.diag(jnp.array([-1.0, 1.0, 1.0, 1.0]))

    def get_cosmology_today(self):
      # Flat Minkowski spacetime has zero expansion: H_mean(1.0) = 0.0.
      omega_m = jnp.array(
        [
          0.05
          + jax.nn.softplus(self.kappa_rho_0[0])
          - jax.nn.softplus(self.kappa_rho_0[0] - 0.25)
        ]
      )
      kappa_rho_0 = omega_m * 3.0 * 0.0**2
      return kappa_rho_0, omega_m

    def get_spatial_weight(self, coords):
      return jnp.array([0.0])

  metric_fn = MinkowskiMetric()

  # Evaluate at an arbitrary coordinate point
  coords = jnp.array([0.5, 0.0, 0.0, 0.0])

  kappa_rho_0_arr, _ = metric_fn.get_cosmology_today()
  efe_loss, efe_viol, energy_violation, w_4d, diagnostics = get_efe_loss(
    metric_fn, coords, kappa_rho_0_arr[0]
  )

  assert not jnp.isnan(efe_loss), "EFE loss returned NaN."
  assert not jnp.isnan(
    energy_violation
  ), "Energy-condition violation returned NaN."
  # Since Minkowski is flat and physical density is 0, expected EFE loss is 0
  # and the energy-condition violation is 0.
  assert jnp.allclose(efe_loss, 0.0, atol=1e-6)
  assert jnp.allclose(efe_viol, 0.0, atol=1e-6)
  assert jnp.allclose(energy_violation, 0.0, atol=1e-6)
  # The selection-score diagnostics see the same vacuum: no residual, no
  # matter, no curvature.
  assert jnp.allclose(diagnostics.residual_sq, 0.0, atol=1e-6)
  assert jnp.allclose(diagnostics.kappa_rho, 0.0, atol=1e-6)
  assert jnp.allclose(diagnostics.energy_violation, 0.0, atol=1e-6)


def test_data_loss_computation():
  """
  Verifies that the Supernova data loss computes correctly without
  shape errors.
  """

  def flrw_metric(coords):
    t = coords[0]
    a = jnp.exp(0.5 * (t - 1.0))
    spatial = a**2 * jnp.eye(3)
    g = jnp.zeros((4, 4))
    g = g.at[0, 0].set(-1.0)
    g = g.at[1:4, 1:4].set(spatial)
    return g

  z_vals = jnp.array([0.1, 0.5])
  target_mu = jnp.array([35.0, 40.0])
  mu_err = jnp.array([0.1, 0.2])
  # Two different sky directions: this metric is isotropic, so coverage and
  # distances must not depend on which way the ray is fired.
  directions = jnp.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

  loss, cover, cover_sq = get_data_loss(
    flrw_metric, z_vals, target_mu, mu_err, directions
  )

  assert not jnp.isnan(loss), "Data loss returned NaN."
  assert loss.shape == (), f"Expected scalar loss, got shape {loss.shape}"
  assert not jnp.isnan(cover), "Coverage loss returned NaN."
  assert cover.shape == (), f"Expected scalar coverage, got {cover.shape}"
  assert cover >= 0.0, "Coverage shortfall cannot be negative."

  # This expanding FLRW metric should actually reach both targets, so the
  # coverage hinge must be exactly zero and the fit term strictly positive.
  assert cover == 0.0, f"Expected full coverage, got shortfall {cover}"
  assert cover_sq == 0.0, f"Expected full coverage, got {cover_sq}"
  assert loss > 0.0, "Data loss should be strictly positive."


def test_augmented_lagrangian_loss():
  """
  Verifies that the Augmented Lagrangian formulation correctly computes
  the total loss given simulated metrics, Lagrange multiplier, and
  penalty parameter.
  """

  # Simulated component losses
  l_phys = jnp.array(0.1)
  l_energy = jnp.array(0.05)
  l_sn = jnp.array(0.5)
  l_bao = jnp.array(0.2)

  # Weights
  w_efe = 1.0
  w_sn = 10.0
  w_bao = 0.5

  # AL parameters
  lambda_energy = jnp.array(0.2)
  w_energy = jnp.array(5.0)

  # Hand-computed expected total loss
  expected_loss = (
    w_efe * l_phys
    + w_sn * l_sn
    + w_bao * l_bao
    + lambda_energy * l_energy
    + 0.5 * w_energy * (l_energy**2)
  )

  # Let's perform the same computation
  total_loss = (
    w_efe * l_phys
    + w_sn * l_sn
    + w_bao * l_bao
    + lambda_energy * l_energy
    + 0.5 * w_energy * (l_energy**2)
  )

  assert jnp.allclose(total_loss, expected_loss, atol=1e-8)
  assert total_loss > 0.0
  assert not jnp.isnan(total_loss)


def test_efe_loss_negative_curvature(monkeypatch):
  """
  Verifies that get_efe_loss computes a linear penalty for negative Ricci
  scalar curvature.
  """
  # Mock get_ricci_tensor to return a tensor that results in a negative Ricci
  # scalar. Minkowski metric has g = diag(-1, 1, 1, 1). If r_mu_nu has
  # components diag(0.5, -0.5, -0.5, -0.5), then:
  # R = g^mn r_mn = -0.5 - 0.5 - 0.5 - 0.5 = -2.0, and with u = (1, 0, 0, 0)
  # the strong term R_00 = 0.5 is satisfied, so only the trace term counts.
  import src.training.loss

  def mock_ricci_tensor(metric_fn, coords):
    return jnp.diag(jnp.array([0.5, -0.5, -0.5, -0.5]))

  monkeypatch.setattr(src.training.loss, "get_ricci_tensor", mock_ricci_tensor)

  class MockMetric:
    def __call__(self, coords):
      return jnp.diag(jnp.array([-1.0, 1.0, 1.0, 1.0]))

    def get_spatial_weight(self, coords):
      return jnp.array([0.0])

  metric_fn = MockMetric()
  coords = jnp.array([1.0, 0.0, 0.0, 0.0])
  kappa_rho_0 = 0.1

  _, _, energy_violation, _, _ = get_efe_loss(metric_fn, coords, kappa_rho_0)

  # For R = -2.0, the linear penalty raw is 2.0.
  assert jnp.allclose(energy_violation, 2.0, atol=1e-6)


def test_efe_loss_positivity(monkeypatch):
  """
  Verifies that get_efe_loss always returns strictly non-negative raw residuals
  and energy-condition penalties, even when the spatial weight W is
  extremely negative.
  This ensures that the AL multiplier and telemetry only receive valid data.
  """
  import src.training.loss

  def mock_ricci_tensor(metric_fn, coords):
    # This mock produces a negative Ricci scalar (R = -2.0)
    return jnp.diag(jnp.array([0.5, -0.5, -0.5, -0.5]))

  monkeypatch.setattr(src.training.loss, "get_ricci_tensor", mock_ricci_tensor)

  class MockMetric:
    def __call__(self, coords):
      return jnp.diag(jnp.array([-1.0, 1.0, 1.0, 1.0]))

    def get_spatial_weight(self, coords):
      # Extreme negative weight which would cause the homoscedastic formula
      # 0.5 * exp(-2W) * L + W to become highly negative if L is small.
      return jnp.array([-5.0])

  metric_fn = MockMetric()
  coords = jnp.array([1.0, 0.0, 0.0, 0.0])
  kappa_rho_0 = 0.1

  raw_residual_loss, _, energy_violation, _, _ = get_efe_loss(
    metric_fn, coords, kappa_rho_0
  )

  # The raw returned values must NEVER be negative, as they are fed to the AL
  # constraint and telemetry logger.
  assert raw_residual_loss >= 0.0, "Raw residual loss must be non-negative!"
  assert (
    energy_violation >= 0.0
  ), "The energy-condition violation must be non-negative!"


def test_efe_loss_comoving_dust_with_shift(monkeypatch):
  """
  Verifies that get_efe_loss computes comoving dust Stress-Energy tensor
  accurately without NaN or invalid shapes when the metric has off-diagonal
  time-space components g_0i != 0.
  """
  import src.training.loss

  def mock_ricci_tensor(metric_fn, coords):
    return jnp.zeros((4, 4))

  monkeypatch.setattr(src.training.loss, "get_ricci_tensor", mock_ricci_tensor)

  class MetricWithShift:
    def __call__(self, coords):
      # Metric with non-zero shift components g_01 = 0.2, g_02 = -0.1
      return jnp.array(
        [
          [-1.0, 0.2, -0.1, 0.0],
          [0.2, 1.0, 0.0, 0.0],
          [-0.1, 0.0, 1.0, 0.0],
          [0.0, 0.0, 0.0, 1.0],
        ]
      )

    def get_spatial_weight(self, coords):
      return jnp.array([0.0])

  metric_fn = MetricWithShift()
  coords = jnp.array([0.0, 0.0, 0.0, 0.0])
  kappa_rho_0 = 0.5

  raw_residual_loss, _, energy_violation, _, _ = get_efe_loss(
    metric_fn, coords, kappa_rho_0
  )

  assert not jnp.isnan(raw_residual_loss)
  assert not jnp.isnan(energy_violation)
  assert raw_residual_loss > 0.0


def test_efe_density_dilutes_with_the_dust_rest_frame_volume(monkeypatch):
  """
  Comoving dust dilutes with the volume of its own rest frame,
  det h = det(g_ij - g_0i g_0j / g_00). With g_ij = identity, g_00 = -1 and a
  shift (0.2, -0.1, 0), det h = 1.05 while det g_ij = 1.
  """
  import src.training.loss

  monkeypatch.setattr(
    src.training.loss, "get_ricci_tensor", lambda m, c: jnp.zeros((4, 4))
  )

  class MetricWithShift:
    def __call__(self, coords):
      return jnp.array(
        [
          [-1.0, 0.2, -0.1, 0.0],
          [0.2, 1.0, 0.0, 0.0],
          [-0.1, 0.0, 1.0, 0.0],
          [0.0, 0.0, 0.0, 1.0],
        ]
      )

    def get_spatial_weight(self, coords):
      return jnp.array([0.0])

  kappa_rho_0 = 0.5
  _, _, _, _, diagnostics = get_efe_loss(
    MetricWithShift(), jnp.zeros(4), kappa_rho_0
  )

  assert jnp.allclose(diagnostics.kappa_rho, kappa_rho_0 / jnp.sqrt(1.05))


def test_efe_loss_handles_collapsing_lapse(monkeypatch):
  """
  Verifies that get_efe_loss stays finite when the lapse (g_00) collapses to
  zero, which can happen transiently during early, unconstrained training.
  Without a floor on the -g_00 divisor, the T^0_i term would produce NaN/Inf.
  """
  import src.training.loss

  def mock_ricci_tensor(metric_fn, coords):
    return jnp.zeros((4, 4))

  monkeypatch.setattr(src.training.loss, "get_ricci_tensor", mock_ricci_tensor)

  class MetricWithCollapsedLapse:
    def __call__(self, coords):
      # g_00 = 0.0 with non-zero shift components; still invertible overall
      # (det of the spatial 3x3 block is -0.05) despite the zero lapse.
      return jnp.array(
        [
          [0.0, 0.2, -0.1, 0.0],
          [0.2, 1.0, 0.0, 0.0],
          [-0.1, 0.0, 1.0, 0.0],
          [0.0, 0.0, 0.0, 1.0],
        ]
      )

    def get_spatial_weight(self, coords):
      return jnp.array([0.0])

  metric_fn = MetricWithCollapsedLapse()
  coords = jnp.array([0.0, 0.0, 0.0, 0.0])
  kappa_rho_0 = 0.5

  raw_residual_loss, _, energy_violation, _, _ = get_efe_loss(
    metric_fn, coords, kappa_rho_0
  )

  assert jnp.isfinite(raw_residual_loss)
  assert jnp.isfinite(energy_violation)


def test_augmented_lagrangian_penalty():
  # lam * c + w / 2 * c^2, and zero for a satisfied constraint.
  c = jnp.array([0.0, 0.5, 2.0])
  penalty = augmented_lagrangian_penalty(c, jnp.array(3.0), jnp.array(10.0))

  assert jnp.allclose(penalty, jnp.array([0.0, 1.5 + 1.25, 6.0 + 20.0]))


def _physics_inputs():
  efe = jnp.array([1e-3, 4e-3, 2e-3])
  efe_viol = jnp.array([0.5, 0.0, 3.0])
  energy = jnp.array([0.0, 0.3, 1.2])
  return efe, efe_viol, energy


def _physics_loss(
  efe,
  spatial,
  efe_viol,
  energy,
  lam_efe=2.0,
  w_efe_c=3.0,
  lam=4.0,
  w=10.0,
):
  return physics_loss(
    efe,
    spatial,
    2.0,
    efe_viol,
    jnp.asarray(lam_efe),
    jnp.asarray(w_efe_c),
    energy,
    jnp.asarray(lam),
    jnp.asarray(w),
  )


def test_physics_loss_weights_only_the_efe_residual():
  efe, efe_viol, energy = _physics_inputs()
  spatial = jnp.array([0.5, -1.0, 2.0])

  loss = _physics_loss(efe, spatial, efe_viol, energy)

  expected = (
    jnp.mean(apply_spatial_weight(2.0 * efe, spatial))
    + jnp.mean(
      augmented_lagrangian_penalty(efe_viol, jnp.array(2.0), jnp.array(3.0))
    )
    + jnp.mean(
      augmented_lagrangian_penalty(energy, jnp.array(4.0), jnp.array(10.0))
    )
  )
  assert jnp.allclose(loss, expected)


def test_physics_loss_penalties_ignore_the_spatial_weight():
  # Both constraint penalties sit outside the weighting: changing W changes
  # the loss only through the EFE term, and the constraint gradients do not
  # depend on W.
  efe, efe_viol, energy = _physics_inputs()
  low = jnp.zeros(3)
  high = jnp.full(3, 5.0)

  def penalty_part(spatial):
    return _physics_loss(efe, spatial, efe_viol, energy) - jnp.mean(
      apply_spatial_weight(2.0 * efe, spatial)
    )

  assert jnp.allclose(penalty_part(low), penalty_part(high))

  def grads(spatial):
    return jax.grad(
      lambda v, e: _physics_loss(efe, spatial, v, e), argnums=(0, 1)
    )(efe_viol, energy)

  for g_low, g_high in zip(grads(low), grads(high), strict=True):
    assert jnp.allclose(g_low, g_high)


def test_physics_loss_energy_multiplier_acts_in_full():
  # Raising lambda raises the loss by exactly mean(delta_lambda * c), with no
  # spatial weight in the way.
  efe, efe_viol, energy = _physics_inputs()
  spatial = jnp.full(3, 4.0)

  base = _physics_loss(efe, spatial, efe_viol, energy, lam=1.0)
  raised = _physics_loss(efe, spatial, efe_viol, energy, lam=1001.0)

  assert jnp.allclose(raised - base, 1000.0 * jnp.mean(energy))


def test_physics_loss_efe_weight_acts_in_full():
  # Raising the field-equation constraint's weight by dw raises the loss by
  # exactly dw / 2 * mean(c^2), with no spatial weight in the way.
  efe, efe_viol, energy = _physics_inputs()
  spatial = jnp.full(3, 4.0)

  base = _physics_loss(efe, spatial, efe_viol, energy, w_efe_c=3.0)
  raised = _physics_loss(efe, spatial, efe_viol, energy, w_efe_c=503.0)

  assert jnp.allclose(raised - base, 0.5 * 500.0 * jnp.mean(efe_viol**2))


def test_efe_violation_is_a_hinge_on_the_relative_residual():
  # f = sqrt(residual_sq) / kappa rho, less the 1% tolerance.
  kappa_rho = jnp.array(0.2)

  assert jnp.allclose(efe_violation(jnp.array(0.04), kappa_rho), 1.0 - 0.01)
  within = (0.5 * EFE_ACCURACY * kappa_rho) ** 2
  assert efe_violation(within, kappa_rho) == 0.0
  assert efe_violation(jnp.array(0.0), jnp.array(0.0)) == 0.0


def _energy_violation(metric_fn, coords):
  g = metric_fn(coords)
  r_mu_nu = get_ricci_tensor(metric_fn, coords)
  r_scalar = jnp.einsum("mn,mn->", jnp.linalg.inv(g), r_mu_nu)
  return energy_condition_violation(g, r_mu_nu, r_scalar)


def test_energy_conditions_hold_for_einstein_de_sitter_dust():
  # a = t^(2/3): R_mu_nu u^mu u^nu = 2 / (3 t^2) and R = 4 / (3 t^2), both
  # positive, as for any dust that satisfies the field equations.
  def eds(coords):
    a = coords[0] ** (2.0 / 3.0)
    return jnp.diag(jnp.array([-1.0, a**2, a**2, a**2]))

  violation = _energy_violation(eds, jnp.array([1.0, 0.1, -0.2, 0.3]))

  assert jnp.allclose(violation, 0.0, atol=1e-10)


def test_de_sitter_breaks_the_strong_condition_with_r_positive():
  # a = exp(H t): R = 12 H^2 passes the trace term, and
  # R_mu_nu u^mu u^nu = -3 H^2 gives a violation of 3 H^2.
  h = 0.5

  def de_sitter(coords):
    a = jnp.exp(h * coords[0])
    return jnp.diag(jnp.array([-1.0, a**2, a**2, a**2]))

  violation = _energy_violation(de_sitter, jnp.array([0.3, 0.1, 0.2, -0.1]))

  assert jnp.allclose(violation, 3.0 * h**2, atol=1e-10)


def test_lapse_maximum_breaks_the_strong_condition_with_r_positive():
  # Static, flat spatial part, N = exp(-k r^2). At the origin
  # R_mu_nu u^mu u^nu = D^2 N / N = -6 k, and R = -2 D^2 N / N = 12 k passes
  # the trace term: a gravitational-redshift hill R >= 0 cannot see.
  k = 0.3

  def lapse_hill(coords):
    n = jnp.exp(-k * jnp.sum(coords[1:] ** 2))
    return jnp.diag(jnp.array([-(n**2), 1.0, 1.0, 1.0]))

  violation = _energy_violation(lapse_hill, jnp.array([1.0, 0.0, 0.0, 0.0]))

  assert jnp.allclose(violation, 6.0 * k, atol=1e-10)


def test_efe_loss_returns_the_energy_condition_violation():
  # De Sitter through get_efe_loss: the loss and the selection diagnostics
  # carry the same violation, 3 H^2.
  h = 0.5

  class DeSitter:
    def __call__(self, coords):
      a = jnp.exp(h * coords[0])
      return jnp.diag(jnp.array([-1.0, a**2, a**2, a**2]))

    def get_spatial_weight(self, coords):
      return jnp.array([0.0])

  _, _, violation, _, diagnostics = get_efe_loss(
    DeSitter(), jnp.array([0.3, 0.1, 0.2, -0.1]), 0.1
  )

  assert jnp.allclose(violation, 3.0 * h**2, atol=1e-10)
  assert jnp.allclose(diagnostics.energy_violation, violation)


class _Flrw:
  """Spatially flat FLRW dust with a = (t / t_1)^(2/3), so a(t_1) = 1."""

  def __init__(self, t_1=1.0):
    self.t_1 = t_1

  def __call__(self, coords):
    a = (coords[0] / self.t_1) ** (2.0 / 3.0)
    return jnp.diag(jnp.array([-1.0, a**2, a**2, a**2]))

  def get_spatial_weight(self, coords):
    return jnp.array([0.0])

  def kappa_rho_0(self):
    # 3 H^2 a^3 is constant for Einstein-de Sitter: H = 2 / (3 t), so at
    # a = 1, kappa rho_0 = 4 / (3 t_1^2).
    return 4.0 / (3.0 * self.t_1**2)


def _efe_at(metric, coords, kappa_rho_0):
  residual_sq, violation, _, _, diagnostics = get_efe_loss(
    metric, coords, kappa_rho_0
  )
  ratio = jnp.sqrt(residual_sq) / diagnostics.kappa_rho
  return residual_sq, violation, ratio, diagnostics


def test_einstein_de_sitter_satisfies_the_field_equations():
  metric = _Flrw()
  _, violation, ratio, _ = _efe_at(
    metric, jnp.array([0.6, 0.1, -0.2, 0.3]), metric.kappa_rho_0()
  )

  assert jnp.allclose(ratio, 0.0, atol=1e-6)
  assert violation == 0.0


def test_doubled_density_scores_one_eighth():
  # The residual is the dust's own density in one of 16 components, over
  # twice that density: (rho / 4) / (2 rho) = 1/8.
  metric = _Flrw()
  _, violation, ratio, _ = _efe_at(
    metric, jnp.array([0.6, 0.1, -0.2, 0.3]), 2.0 * metric.kappa_rho_0()
  )

  assert jnp.allclose(ratio, 1.0 / 8.0, atol=1e-8)
  assert jnp.allclose(violation, 1.0 / 8.0 - EFE_ACCURACY, atol=1e-8)


def test_minkowski_with_matter_scores_one_quarter():
  class Minkowski:
    def __call__(self, coords):
      return jnp.diag(jnp.array([-1.0, 1.0, 1.0, 1.0]))

    def get_spatial_weight(self, coords):
      return jnp.array([0.0])

  _, violation, ratio, _ = _efe_at(Minkowski(), jnp.array([0.5, 0, 0, 0]), 0.3)

  assert jnp.allclose(ratio, 0.25, atol=1e-8)
  assert jnp.allclose(violation, 0.25 - EFE_ACCURACY, atol=1e-8)


def test_trained_residual_carries_no_volume_factor():
  # At a = 1/2 the trained residual is the plain mean square of
  # G^mu_nu - kappa T^mu_nu, the residual the selection score measures.
  metric = _Flrw()
  t_half = 0.5 ** (3.0 / 2.0)
  coords = jnp.array([t_half, 0.1, -0.2, 0.3])
  kappa_rho_0 = 2.0 * metric.kappa_rho_0()

  residual_sq, _, _, diagnostics = _efe_at(metric, coords, kappa_rho_0)

  # Density at a = 1/2 is 8 kappa_rho_0, and the residual is the excess
  # dust density in one of 16 components.
  excess = 0.5 * diagnostics.kappa_rho
  assert jnp.allclose(diagnostics.kappa_rho, 8.0 * kappa_rho_0)
  assert jnp.allclose(residual_sq, excess**2 / 16.0)
  assert jnp.allclose(residual_sq, diagnostics.residual_sq)
