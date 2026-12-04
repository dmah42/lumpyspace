"""
Reports the expansion of the comoving matter at the observer today: its rate
along each coordinate axis, its principal rates, and the sky quadrupole they
put in the local Hubble diagram.

  python -m scripts.observer_expansion [checkpoint.eqx]

It claims the GPU unless run with JAX_PLATFORMS=cpu.

For any spacetime, nearby sources in the unit direction n have
cz / d = theta / 3 + sigma_ij n^i n^j at the observer (Kristian & Sachs,
1966): the principal rates of the strain-rate tensor are the extremes of the
expansion rate on the observer's sky. Rates are printed in code units, per
Gpc with c = 1, and in km/s/Mpc.
"""

import argparse

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from src.core.kinematics import comoving_kinematics
from src.core.metric import OBSERVER_COORDS, MetricNN

DEFAULT_PATH = "checkpoints/pinn_metric.eqx"
# One code unit of expansion rate, 1 / Gpc with c = 1, in km/s/Mpc.
KM_S_MPC = 299792.458 / 1000.0


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("path", nargs="?", default=DEFAULT_PATH)
  options = parser.parse_args()

  model = eqx.tree_deserialise_leaves(
    options.path, MetricNN(jax.random.PRNGKey(0))
  )
  metric = model.fixed_scale()
  g = metric(OBSERVER_COORDS)
  dg = jax.jacfwd(metric)(OBSERVER_COORDS)
  kinematics = jax.device_get(comoving_kinematics(g, dg))
  kappa_rho_0, omega_m = jax.device_get(model.get_cosmology_today())

  h_mean = float(kinematics.h_mean)
  principal = np.sort(
    np.linalg.eigvals(np.asarray(kinematics.strain_rate)).real
  )
  print(options.path)
  print(
    f"  H_mean {h_mean:.4f} ({h_mean * KM_S_MPC:.1f} km/s/Mpc), "
    f"Omega_m {float(np.ravel(omega_m)[0]):.3f}, "
    f"kappa rho_0 {float(np.ravel(kappa_rho_0)[0]):.4e}"
  )
  print(
    "  along x, y, z: "
    + ", ".join(f"{h:.4f}" for h in np.asarray(kinematics.h_dir))
  )
  print("  principal rates: " + ", ".join(f"{h:.4f}" for h in principal))
  print(
    f"  sky spread (max - min) / H_mean: "
    f"{(principal[-1] - principal[0]) / h_mean:.2%}"
  )
  print(f"  sigma / H: {float(jnp.sqrt(kinematics.sigma_sq)) / h_mean:.3f}")


if __name__ == "__main__":
  main()
