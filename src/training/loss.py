"""
Loss functions for the FLRW control baseline.
"""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp

from src.core.kinematics import (
  comoving_four_velocity,
  comoving_kinematics,
  comoving_spatial_metric,
)
from src.core.metric import MetricNN
from src.core.tensors import get_ricci_tensor
from src.physics.geodesics import get_bao_distances, get_luminosity_distance

METRIC_BAO = "l_bao"
METRIC_EXPAND = "l_expand"
METRIC_KAPPA_RHO_0 = "kappa_rho_0"
METRIC_LOSS = "loss"
METRIC_OMEGA_M = "omega_m"
METRIC_PHYS = "l_phys"
METRIC_SHEAR = "l_shear"
METRIC_SN = "l_sn"
METRIC_SN_COVER = "l_sn_cover"
METRIC_SPATIAL = "l_spatial"
METRIC_ENERGY = "l_energy"
METRIC_EFE = "l_efe"
METRIC_MEAN_W_SPATIAL = "mean_w_spatial"

CONSTRAINT_METRICS = (
  METRIC_EFE,
  METRIC_ENERGY,
  METRIC_EXPAND,
  METRIC_SHEAR,
  METRIC_SPATIAL,
)

PLANCK_RD_MPC = 147.09

# CMB temperature anisotropy level, which bounds sigma/H, contraction/H and
# metric perturbations at last scattering.
CMB_ACCURACY = 1e-5

# Expansion rates below this, in code units (~0.03 km/s/Mpc), count as zero
# in the CMB fractions, which keeps them and their gradients bounded on
# near-static geometry.
H_FLOOR = 1e-4

# The field equations must hold to 1% of the local matter term: an order of
# magnitude below the ~10% density effects that inhomogeneous alternatives to
# Lambda predict, so an effect of that size cannot be confused with an
# unbalanced equation.
EFE_ACCURACY = 1e-2

# Small-denominator floor on the local matter term kappa * rho. Vacuum has
# kappa rho = 0, and with this floor it scores zero on the field-equation
# ratio.
KAPPA_RHO_FLOOR = 1e-12

# Guard for square roots, whose gradient is infinite at zero.
_SQRT_FLOOR = 1e-24


def apply_spatial_weight(loss_val: jnp.ndarray, w: jnp.ndarray) -> jnp.ndarray:
  """Applies homoscedastic uncertainty weighting."""
  return 0.5 * jnp.exp(-2.0 * w) * loss_val + w


def augmented_lagrangian_penalty(
  violation: jnp.ndarray, lam: jnp.ndarray, w: jnp.ndarray
) -> jnp.ndarray:
  """The Augmented Lagrangian penalty lam * c + w / 2 * c^2 on violation c."""
  return lam * violation + 0.5 * w * violation**2


def physics_loss(
  efe_residuals: jnp.ndarray,
  spatial_weights: jnp.ndarray,
  w_efe: float,
  efe_violations: jnp.ndarray,
  lambda_efe: jnp.ndarray,
  w_efe_constraint: jnp.ndarray,
  energy_violations: jnp.ndarray,
  lambda_energy: jnp.ndarray,
  w_energy: jnp.ndarray,
) -> jnp.ndarray:
  """
  Field-equation and energy-condition loss over the EFE points.

  The spatial weighting applies to the field-equation residual alone, at the
  fixed weight w_efe. The Augmented Lagrangian penalties of the field-equation
  and energy-condition constraints are averaged over the points outside it:
  inside the weighting the optimal W = 1/2 ln L rises with L, and the gradient
  1/2 d(ln L) is unchanged by any constant multiple of L, so a penalty's
  weight and multiplier would have no effect.
  """
  weighted_efe = jnp.mean(
    apply_spatial_weight(w_efe * efe_residuals, spatial_weights)
  )
  efe_penalty = jnp.mean(
    augmented_lagrangian_penalty(efe_violations, lambda_efe, w_efe_constraint)
  )
  energy_penalty = jnp.mean(
    augmented_lagrangian_penalty(energy_violations, lambda_energy, w_energy)
  )
  return weighted_efe + efe_penalty + energy_penalty


def efe_violation(
  residual_sq: jnp.ndarray, kappa_rho: jnp.ndarray
) -> jnp.ndarray:
  """
  Violation of the field equations at one point: the linear hinge
  max(0, f - EFE_ACCURACY) on f = sqrt(residual_sq) / kappa rho, the
  root-mean-square of G^mu_nu - kappa T^mu_nu over its 16 components relative
  to the local matter term. f is unbounded, so the points with the largest
  residuals keep a constant slope.
  """
  ratio_sq = residual_sq / jnp.maximum(kappa_rho, KAPPA_RHO_FLOOR) ** 2
  f = jnp.sqrt(jnp.maximum(ratio_sq, _SQRT_FLOOR))
  return jnp.maximum(0.0, f - EFE_ACCURACY)


def energy_condition_violation(
  g: jnp.ndarray, r_mu_nu: jnp.ndarray, r_scalar: jnp.ndarray
) -> jnp.ndarray:
  """
  Violation of two energy conditions that dust satisfies, for the comoving
  matter.

  The curvature carries the stress-energy G_mu_nu / kappa. With rho and p its
  density and mean pressure in the frame of the comoving 4-velocity u:
  - the strong condition R_mu_nu u^mu u^nu = kappa (rho + 3p) / 2 >= 0, the
    focusing term in Raychaudhuri's equation, which a lapse maximum breaks;
  - the trace condition R = kappa (rho - 3p) >= 0.
  Dust satisfying the field equations has kappa rho / 2 and kappa rho. A
  negative pressure raises R, so the strong condition is the one that
  registers it. Returns max(0, -R_mu_nu u^mu u^nu) + max(0, -R).
  """
  u = comoving_four_velocity(g)
  r_uu = u @ r_mu_nu @ u
  return jnp.maximum(0.0, -r_uu) + jnp.maximum(0.0, -r_scalar)


class EfeDiagnostics(NamedTuple):
  """Per-point field-equation quantities for the selection score."""

  # Mean square of G^mu_nu - kappa T^mu_nu over its 16 components.
  residual_sq: jnp.ndarray
  # Local matter term kappa * rho.
  kappa_rho: jnp.ndarray
  # energy_condition_violation at the point.
  energy_violation: jnp.ndarray


def get_efe_loss(
  model: MetricNN,
  coords: jnp.ndarray,
  kappa_rho_0: float,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, EfeDiagnostics]:
  """
  Computes the residual of the Einstein Field Equations for comoving dust,
  G^mu_nu - kappa T^mu_nu = 0, in mixed components.

  Returns (residual_sq, efe_violation, energy_violation, w_4d, diagnostics):
  the mean square residual, the field-equation and energy-condition
  violations, and the spatial weight at the point. diagnostics feeds the
  selection score and plays no part in the loss.
  """
  g = model(coords)
  g_inv = jnp.linalg.inv(g)
  r_mu_nu = get_ricci_tensor(model, coords)
  r_scalar = jnp.einsum("mn,mn->", g_inv, r_mu_nu)

  # Einstein Tensor G_mu_nu = R_mu_nu - 0.5 * R * g_mu_nu
  g_mu_nu = r_mu_nu - 0.5 * r_scalar * g

  # Comoving dust conserves rho * sqrt(det h), where h is the spatial metric
  # in the dust's own rest frame, so its density dilutes as 1 / sqrt(det h).
  # kappa_rho_0 is the density where det h = 1.
  rest_volume_sq = jnp.maximum(
    jnp.linalg.det(comoving_spatial_metric(g)), 1e-24
  )
  current_density = kappa_rho_0 / jnp.sqrt(rest_volume_sq)

  # Compute mixed Einstein tensor G^m_n for coordinate invariance
  g_mixed = jnp.matmul(g_inv, g_mu_nu)

  # In comoving coordinates, dust 4-velocity is u^mu = (1/sqrt(-g_00), 0, 0, 0).
  # The mixed Stress-Energy Tensor T^mu_nu = rho * u^mu * u_nu:
  # T^0_0 = -rho
  # T^0_i = rho * g_0i / (-g_00)
  # T^i_0 = 0, T^i_j = 0
  # Protect against a near-zero lapse collapsing during early training.
  neg_g00 = jnp.maximum(-g[0, 0], 1e-12)
  t_mixed = jnp.zeros((4, 4))
  t_mixed = t_mixed.at[0, 0].set(-current_density)
  t_mixed = t_mixed.at[0, 1:4].set(current_density * g[0, 1:4] / neg_g00)

  # Physics Residual (G^m_n - 8*pi*G * T^m_n = 0)
  residual_sq = jnp.mean(jnp.square(g_mixed - t_mixed))

  # Evaluate spatial weight
  w_4d = model.get_spatial_weight(coords)[0]

  energy_violation = energy_condition_violation(g, r_mu_nu, r_scalar)

  diagnostics = EfeDiagnostics(
    residual_sq=residual_sq,
    kappa_rho=current_density,
    energy_violation=energy_violation,
  )
  return (
    residual_sq,
    efe_violation(residual_sq, current_density),
    energy_violation,
    w_4d,
    diagnostics,
  )


def get_data_loss(
  metric_fn: Callable[[jnp.ndarray], jnp.ndarray],
  redshifts: jnp.ndarray,
  target_mu: jnp.ndarray,
  mu_err: jnp.ndarray,
  directions: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """
  Data loss against Supernova distance modulus.
  dL is computed via the geodesic ray-tracer along each source's own sky
  direction. mu = 5 * log10(dL_mpc) + 25

  Returns (l_sn, l_sn_cover, cover_sq):
    l_sn:       weighted chi-squared. Unreachable supernovae contribute zero
                to the numerator but STILL COUNT in the denominator - with a
                moving denominator the model could shed a badly-fit source by
                making it unreachable, which is the same perverse incentive
                the old compass had.
    l_sn_cover: mean redshift shortfall over all supernovae. A hinge, so it
                is exactly zero once every ray reaches its source.
    cover_sq:   mean squared shortfall, for the selection score. Plays no part
                in the loss.

  These are kept separate on purpose. Folding shortfall into the returned
  distance (the old "Optimizer Compass") made the two failure modes fungible
  inside one scalar, and the optimizer settled in a basin where neither was
  solved.
  """
  # To avoid a terminal firehose, we only log diagnostics for the first
  # supernova in each batch.
  should_log_batch = jnp.zeros(len(redshifts), dtype=bool).at[0].set(True)

  # Vectorize over redshifts, directions and logging flags
  v_get_dl = jax.vmap(
    lambda z, d, sl: get_luminosity_distance(
      metric_fn, z, direction=d, should_log=sl
    )
  )
  dl_mpc, z_reached = v_get_dl(redshifts, directions, should_log_batch)

  # A source is only fit if its ray actually got there. No abs() - a negative
  # distance is a failure, not something to quietly rectify.
  reached = z_reached >= redshifts
  mu_pred = 5.0 * jnp.log10(jnp.maximum(dl_mpc, 1e-6)) + 25.0
  chi2 = jnp.square((mu_pred - target_mu) / mu_err)

  l_sn = jnp.sum(jnp.where(reached, chi2, 0.0)) / len(redshifts)
  shortfall = jnp.maximum(0.0, redshifts - z_reached)
  l_sn_cover = jnp.mean(shortfall)
  cover_sq = jnp.mean(jnp.square(shortfall))

  return l_sn, l_sn_cover, cover_sq


def get_bao_loss(
  metric_fn: Callable[[jnp.ndarray], jnp.ndarray],
  z_vals: jnp.ndarray,
  dm_obs: jnp.ndarray,
  dh_obs: jnp.ndarray,
  cov_invs: jnp.ndarray,
) -> jnp.ndarray:
  """
  Data loss against 3D BAO distance measurements.

  Computes the chi-squared statistic using Transverse (D_M) and Radial (D_H)
  distances, weighted by the full inverted covariance matrix.
  """
  # We hardcode the standard Planck sound horizon (r_d) as justified
  # in the technical specs
  r_d = PLANCK_RD_MPC

  # To avoid a terminal firehose, log diagnostics for only the first
  # BAO data point in the batch
  should_log_batch = jnp.zeros(len(z_vals), dtype=bool).at[0].set(True)

  v_get_bao = jax.vmap(
    lambda z, sl: get_bao_distances(metric_fn, z, should_log=sl)
  )

  # Predict physical distances
  dm_pred, dh_pred = v_get_bao(z_vals, should_log_batch)

  # Convert predictions to the observational ratio (D / r_d)
  dm_ratio = dm_pred / r_d
  dh_ratio = dh_pred / r_d

  def compute_chi2(dm_p, dh_p, dm_o, dh_o, c_inv):
    # Delta vector: [D_M - D_M_obs, D_H - D_H_obs]
    delta = jnp.array([dm_p - dm_o, dh_p - dh_o])
    # Chi-squared: delta^T * C^{-1} * delta
    return jnp.einsum("i,ij,j->", delta, c_inv, delta)

  v_compute_chi2 = jax.vmap(compute_chi2)
  chi2_vals = v_compute_chi2(dm_ratio, dh_ratio, dm_obs, dh_obs, cov_invs)

  return jnp.mean(chi2_vals)


def cmb_fractions(
  metric_fn: Callable[[jnp.ndarray], jnp.ndarray],
  coords: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """
  The three CMB quantities at one point, in the dimensionless forms the CMB
  constrains. Returns (shear, contraction, gradient):
    shear:       sigma^2 / (H^2 + sigma^2), which is (sigma/H)^2 while the
                 shear is small and approaches 1 when it dominates.
    contraction: sum_i max(0, -H_i)^2 / sum_i H_i^2, the share of the squared
                 directional expansion rates that is contraction, in [0, 1].
    gradient:    sqrt(sum (d_k g_mu_nu)^2) over the three spatial derivatives,
                 the metric perturbation amplitude per unit code length
                 (~1 Gpc).
  """
  g = metric_fn(coords)

  # Compute Jacobian to get time and spatial derivatives
  # shape of jac_g: (4, 4, 4) -> (mu, nu, k) where k is the derivative index
  jac_g = jax.jacfwd(metric_fn)(coords)

  # Expansion and shear of the comoving matter, including the shift terms.
  kinematics = comoving_kinematics(g, jac_g)
  h_floor_sq = H_FLOOR**2

  sigma_sq = jnp.maximum(kinematics.sigma_sq, 0.0)
  shear = sigma_sq / (kinematics.h_mean**2 + sigma_sq + h_floor_sq)

  contraction = jnp.sum(jnp.maximum(0.0, -kinematics.h_dir) ** 2) / (
    jnp.sum(kinematics.h_dir**2) + h_floor_sq
  )

  gradient_sq = jnp.sum(jnp.square(jac_g[:, :, 1:4]))
  gradient = jnp.sqrt(jnp.maximum(gradient_sq, _SQRT_FLOOR))

  return shear, contraction, gradient


def get_cmb_loss(
  model: MetricNN,
  coords: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """
  Computes the three CMB constraints at the deep past boundary: Expansion,
  Shear (Isotropy), and Spatial Homogeneity.

  Each is a linear hinge on its fraction from cmb_fractions, at the CMB
  accuracy: sigma/H and contraction/H up to 1e-5, so their squared fractions
  up to 1e-10, and the perturbation amplitude up to 1e-5. Returns
  (l_expand, l_shear, l_spatial) before Augmented Lagrangian weighting.
  """
  shear, contraction, gradient = cmb_fractions(model, coords)

  l_expand = jnp.maximum(0.0, contraction - CMB_ACCURACY**2)
  l_shear = jnp.maximum(0.0, shear - CMB_ACCURACY**2)
  l_spatial = jnp.maximum(0.0, gradient - CMB_ACCURACY)

  return l_expand, l_shear, l_spatial
