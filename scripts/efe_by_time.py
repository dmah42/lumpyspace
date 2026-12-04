"""
Reports where a checkpoint's metric breaks the field equations: the
field-equation violation binned by coordinate time, and the parts of the
residual G^mu_nu - kappa T^mu_nu that make it up.

  python -m scripts.efe_by_time [checkpoints/pinn_metric_latest.eqx]
                                [--bins N] [--points N]

It claims the GPU unless run with JAX_PLATFORMS=cpu.

1. The training step's field-equation points, one draw of each tier, with
   each tier's mean violation and the mean over all of them, which is the
   l_efe a training step logs.
2. Per bin of coordinate time, over points uniform in the box [-1, 1]^3:
   - viol: the mean violation, max(0, f - EFE_ACCURACY), as l_efe averages
     it, where f is the root-mean-square of the 16 residual components over
     the local matter term kappa rho;
   - f: the median f;
   - R00: the mean (G^0_0 - kappa T^0_0) / kappa rho. For a homogeneous
     metric it is 1 - 3 H^2 / kappa rho, positive when the expansion is too
     slow for the density;
   - Rii: the mean of G^i_i / kappa rho over the three spatial diagonal
     components, minus the pressure the geometry carries, which dust lacks;
   - the share of the summed squared residual in the 00 component, the
     spatial diagonal, the time-space components and the spatial
     off-diagonal;
   - H: the median expansion rate of the comoving matter, kappa rho: the
     median local matter term, and 3H^2/kr: the median local 3 H^2 / kappa
     rho, which is 1 where the expansion and density satisfy Friedmann's
     equation for dust.
The table ends with the largest difference between f computed here and from
get_efe_loss, which is zero up to rounding.
3. Per bin, what supplies the expansion of the comoving matter in GR's
   energy constraint for its 4-velocity u (Ellis's 1+3 form),
     (2/3) theta^2 = 2 kappa rho + 2 (G_uu - kappa rho) + 2 sigma^2
                     - 2 omega^2 - 3R,
   with theta, sigma^2 and omega^2 the matter's expansion, shear and
   vorticity, and 3R the curvature of its rest spaces, which this equation
   defines. The expansion term on the left is the sum of matter, the
   residual, shear, vorticity and negative curvature. Each column is that
   term summed over the bin, as a share of the summed expansion term; the
   shares add to 1. omega/H is the median vorticity over the expansion rate.
"""

import argparse

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from src.core.kinematics import (
  comoving_four_velocity,
  comoving_kinematics,
  comoving_spatial_det,
)
from src.core.metric import OBSERVER_COORDS, MetricNN
from src.core.tensors import get_ricci_tensor
from src.training.loss import KAPPA_RHO_FLOOR, get_efe_loss
from src.training.sampling import (
  N_ACTIVE,
  N_INACTIVE,
  N_OBSERVER,
  OBSERVER_RADIUS,
  T_ACTIVE,
  T_INACTIVE,
  T_OBSERVER,
  sample_ball,
  sample_cube,
)

DEFAULT_PATH = "checkpoints/pinn_metric_latest.eqx"
# Points per evaluation, the size of a training step's field-equation batch.
CHUNK = 1200
# Index masks of the residual's component groups.
_EYE = np.eye(4, dtype=bool)
GROUPS = {
  "00": np.outer(np.arange(4) == 0, np.arange(4) == 0),
  "ii": _EYE & ~np.outer(np.arange(4) == 0, np.arange(4) == 0),
  "0i": np.logical_xor.outer(np.arange(4) == 0, np.arange(4) == 0),
  "ij": ~_EYE & np.outer(np.arange(4) > 0, np.arange(4) > 0),
}


def point_residual(model: MetricNN, kappa_rho_0: jnp.ndarray, coords):
  """
  At one point: the residual G^mu_nu - kappa T^mu_nu over kappa rho, the
  expansion rate, kappa rho, get_efe_loss's violation and mean square
  residual, and the energy constraint's terms (see energy_terms).
  """
  g = model(coords)
  g_inv = jnp.linalg.inv(g)
  ricci = get_ricci_tensor(model, coords)
  r_scalar = jnp.einsum("mn,mn->", g_inv, ricci)
  einstein = ricci - 0.5 * r_scalar * g
  g_mixed = g_inv @ einstein
  kappa_rho = kappa_rho_0 / jnp.sqrt(
    jnp.maximum(comoving_spatial_det(g), 1e-24)
  )
  u = comoving_four_velocity(g)
  residual = g_mixed - kappa_rho * jnp.outer(u, g @ u)
  h_mean = comoving_kinematics(g, jax.jacfwd(lambda c: model(c))(coords)).h_mean
  residual_sq, violation, *_ = get_efe_loss(model, coords, kappa_rho_0)
  energy = energy_terms(model, coords, g, g_inv, einstein, kappa_rho, u)
  return (
    residual / jnp.maximum(kappa_rho, KAPPA_RHO_FLOOR),
    h_mean,
    kappa_rho,
    violation,
    residual_sq,
    energy,
  )


def energy_terms(model, coords, g, g_inv, einstein, kappa_rho, u):
  """
  The terms of GR's energy constraint for the comoving matter's 4-velocity u,
    (2/3) theta^2 = 2 kappa rho + 2 (G_uu - kappa rho) + 2 sigma^2
                    - 2 omega^2 - 3R,
  where 3R, the curvature of the matter's rest spaces, is defined by the
  equation, so the terms balance exactly. The vorticity is the projected
  curl of u's covector, omega_ab = h_a^c h_b^d d_[c u_d], and
  omega^2 = 1/2 omega_ab omega^ab.

  Returns (expansion (2/3) theta^2, matter 2 kappa rho, residual
  2 (G_uu - kappa rho), shear 2 sigma^2, vorticity -2 omega^2,
  curvature -3R).
  """
  dg = jax.jacfwd(lambda c: model(c))(coords)
  kinematics = comoving_kinematics(g, dg)
  theta = 3.0 * kinematics.h_mean

  def u_lower(c):
    g_c = model(c)
    return g_c @ comoving_four_velocity(g_c)

  du = jax.jacfwd(u_lower)(coords)  # du[d, c] = d_c u_d
  curl = 0.5 * (du.T - du)  # curl[c, d] = d_[c u_d]
  projector = jnp.eye(4) + jnp.outer(u, g @ u)  # h^a_b = delta + u^a u_b
  omega = projector.T @ curl @ projector
  omega_sq = 0.5 * jnp.einsum("ab,cd,ac,bd->", omega, omega, g_inv, g_inv)

  expansion = 2.0 / 3.0 * theta**2
  matter = 2.0 * kappa_rho
  residual = 2.0 * (u @ einstein @ u) - matter
  shear = 2.0 * kinematics.sigma_sq
  vorticity = -2.0 * omega_sq
  curvature = expansion - matter - residual - shear - vorticity
  return jnp.stack(
    [expansion, matter, residual, shear, vorticity, curvature, omega_sq]
  )


@eqx.filter_jit
def _evaluate(model, kappa_rho_0, coords):
  return jax.vmap(lambda c: point_residual(model, kappa_rho_0, c))(coords)


def evaluate(model: MetricNN, kappa_rho_0, coords) -> tuple[np.ndarray, ...]:
  """point_residual over the points, CHUNK at a time."""
  parts = [
    jax.device_get(_evaluate(model, kappa_rho_0, coords[i : i + CHUNK]))
    for i in range(0, len(coords), CHUNK)
  ]
  return tuple(np.concatenate(p) for p in zip(*parts, strict=True))


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("path", nargs="?", default=DEFAULT_PATH)
  parser.add_argument("--bins", type=int, default=20)
  parser.add_argument("--points", type=int, default=300)
  options = parser.parse_args()

  model = eqx.tree_deserialise_leaves(
    options.path, MetricNN(jax.random.PRNGKey(0))
  )
  kappa_rho_0 = model.get_cosmology_today()[0][0]
  print(f"{options.path}: kappa rho_0 {float(kappa_rho_0):.4e}")

  # 1. The training step's field-equation points.
  k_active, k_inactive, k_observer, k_bins = jax.random.split(
    jax.random.PRNGKey(0), 4
  )
  tiers = {
    f"box, t in {T_ACTIVE}": sample_cube(k_active, N_ACTIVE, T_ACTIVE),
    f"box, t in {T_INACTIVE}": sample_cube(k_inactive, N_INACTIVE, T_INACTIVE),
    f"observer, t in {T_OBSERVER}": sample_ball(
      k_observer, N_OBSERVER, T_OBSERVER, OBSERVER_COORDS[1:], OBSERVER_RADIUS
    ),
  }
  print("\n1. The training step's field-equation points")
  violations = []
  for name, coords in tiers.items():
    violation = evaluate(model, kappa_rho_0, coords)[3]
    violations.append(violation)
    print(
      f"  {name:<28} {len(coords):>5} points, mean violation "
      f"{violation.mean():.4f}"
    )
  print(
    f"  {'all, as l_efe':<28} {sum(len(v) for v in violations):>5} "
    f"points, mean violation {np.concatenate(violations).mean():.4f}"
  )

  # 2. By coordinate time.
  edges = np.linspace(-4.0, 1.0, options.bins + 1)
  keys = jax.random.split(k_bins, options.bins)
  print("\n2. By coordinate time")
  print(
    f"  {'t':>13}{'viol':>8}{'f':>8}{'R00':>8}{'Rii':>8}"
    f"{'00':>6}{'ii':>6}{'0i':>6}{'ij':>6}{'H':>9}{'kappa rho':>11}"
    f"{'3H^2/kr':>9}"
  )
  worst = 0.0
  energy_rows = []
  for lo, hi, key in zip(edges[:-1], edges[1:], keys, strict=True):
    coords = sample_cube(key, options.points, (float(lo), float(hi)))
    residual, h_mean, kappa_rho, violation, residual_sq, energy = evaluate(
      model, kappa_rho_0, coords
    )
    energy_rows.append((lo, hi, energy, h_mean))
    f = np.sqrt(np.mean(residual**2, axis=(1, 2)))
    f_loss = np.sqrt(np.maximum(residual_sq, 1e-24)) / np.maximum(
      kappa_rho, KAPPA_RHO_FLOOR
    )
    worst = max(worst, float(np.max(np.abs(f - f_loss))))
    total = np.sum(residual**2)
    shares = {k: np.sum(residual[:, m] ** 2) / total for k, m in GROUPS.items()}
    r_ii = np.mean(residual[:, GROUPS["ii"]], axis=1)
    print(
      f"  [{lo:5.2f},{hi:5.2f}]{violation.mean():>8.3f}{np.median(f):>8.3f}"
      f"{residual[:, 0, 0].mean():>8.3f}{r_ii.mean():>8.3f}"
      + "".join(f"{shares[k]:>6.2f}" for k in GROUPS)
      + f"{np.median(h_mean):>9.4f}{np.median(kappa_rho):>11.4e}"
      f"{np.median(3 * h_mean**2 / kappa_rho):>9.3f}"
    )
  print(f"\n  Largest difference in f from get_efe_loss: {worst:.2e}")

  # 3. The energy constraint's terms.
  print("\n3. What supplies the expansion in the energy constraint")
  print(
    f"  {'t':>13}{'matter':>9}{'residual':>10}{'shear':>8}{'vort':>8}"
    f"{'-3R':>8}{'omega/H':>9}"
  )
  for lo, hi, energy, h_mean in energy_rows:
    sums = energy[:, :6].sum(axis=0)
    shares = sums[1:] / sums[0]
    omega_over_h = np.sqrt(energy[:, 6]) / np.maximum(np.abs(h_mean), 1e-12)
    print(
      f"  [{lo:5.2f},{hi:5.2f}]"
      + "".join(f"{v:>{w}.3f}" for v, w in zip(shares, (9, 10, 8, 8, 8)))
      + f"{np.median(omega_over_h):>9.3f}"
    )


if __name__ == "__main__":
  main()
