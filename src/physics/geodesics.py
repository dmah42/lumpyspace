"""
Null geodesic equations for ray-tracing in arbitrary metrics.
"""

import os
from collections.abc import Callable
from typing import Any

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx

from src.core.kinematics import (
  comoving_four_velocity,
  comoving_kinematics,
  comoving_spatial_metric,
)
from src.core.metric import OBSERVER_COORDS
from src.core.tensors import christoffel_symbols

# Mirrors diffrax's RealScalarLike, which is not exported from its public
# API (it lives in the private diffrax._custom_types). Spelled out here
# rather than imported from a private path that may move between versions.
RealScalarLike = int | float | jnp.ndarray | np.ndarray

# PHYSICAL SCALE:
# To maintain numerical stability in the PINN, we use dimensionless
# coordinates where 1.0 unit = 1000 Mpc. This ensures the solver
# stays within the network's stable domain while light travels
# cosmological distances.
L_UNIT = 1000.0
# We integrate null geodesics backwards out to 10,000 Mpc
L_MAX = -10000.0 / L_UNIT
# A ray that reaches this coordinate time before its source stops there. It
# lies past the start of the training domain, t = -4, where the network
# metric is unconstrained.
DOMAIN_EDGE_T = -5.0


def geodesic_system(
  affine_param: RealScalarLike,
  state: jnp.ndarray,
  args: tuple[Any, ...],
) -> jnp.ndarray:
  """
  Defines the first-order ODE system for geodesics:
  dx^mu/dl = k^mu
  dk^mu/dl = -Gamma^mu_{alpha beta} * k^alpha * k^beta
  """
  coords = state[:4]
  k = state[4:]
  metric_fn, jac_fn, _, _, should_log = args

  # Regularize metric to ensure invertibility during early training
  g = metric_fn(coords)
  g_reg = g + jnp.eye(4) * 1e-12
  gamma = christoffel_symbols(jnp.linalg.inv(g_reg), jac_fn(coords))

  dcoords_dl = k
  dk_dl = -jnp.einsum("abc,b,c->a", gamma, k, k)

  # Only print in debug mode AND if this ray is selected for logging
  if os.environ.get("LUMPY_DEBUG") == "1":
    jax.lax.cond(
      should_log,
      lambda: jax.debug.print(
        "Step: l={l} t={t} | g00={g00} | gamma_max={gamma}",
        l=affine_param,
        t=coords[0],
        g00=g[0, 0],
        gamma=jnp.max(jnp.abs(gamma)),
      ),
      lambda: None,
    )

  return jnp.concatenate([dcoords_dl, dk_dl])


def geodesic_deviation_system(
  affine_param: RealScalarLike,
  state: jnp.ndarray,
  args: tuple[Any, ...],
) -> jnp.ndarray:
  """
  A null geodesic and the deviation vectors to its neighbouring rays.

  state is the ray (x^mu, k^mu) followed by one (xi^mu, d xi^mu / dl) per
  neighbour. The deviations evolve by the geodesic flow linearised about the
  ray, which is the geodesic deviation equation in coordinates; the
  curvature enters through the derivatives of the Christoffel symbols.
  """
  ray = state[:8]
  deviations = state[8:].reshape(-1, 8)
  flow, linear_flow = jax.linearize(
    lambda s: geodesic_system(affine_param, s, args), ray
  )
  return jnp.concatenate([flow, jax.vmap(linear_flow)(deviations).reshape(-1)])


def comoving_frequency(g: jnp.ndarray, k: jnp.ndarray) -> jnp.ndarray:
  """Frequency -u . k of the photon k seen by the comoving observer u."""
  return -jnp.einsum("mn,m,n->", g, comoving_four_velocity(g), k)


def get_redshift(
  metric_fn: Callable[[jnp.ndarray], jnp.ndarray],
  state_obs: jnp.ndarray,
  state_source: jnp.ndarray,
) -> jnp.ndarray:
  """
  Calculates redshift 1+z = (u . k)_source / (u . k)_obs, with u the
  4-velocity of the comoving matter at each end.
  """
  coords_obs = state_obs[:4]
  k_obs = state_obs[4:8]
  coords_src = state_source[:4]
  k_src = state_source[4:8]
  return comoving_frequency(metric_fn(coords_src), k_src) / comoving_frequency(
    metric_fn(coords_obs), k_obs
  )


def _stop_condition(
  t: jnp.ndarray, y: jnp.ndarray, args: tuple[Any, ...], **kwargs
) -> jnp.ndarray:
  """
  The ray's stop condition at affine parameter t and state y,
    max(z - z_target, DOMAIN_EDGE_T - y^t),
  negative from the observer until the ray reaches its source, where the
  redshift reaches z_target, or the edge of the domain, past which the
  network metric is unconstrained. Its first zero is the stop. Both terms
  are continuous along the ray, and the slope at the stop is that of the
  term that reaches zero, which the implicit gradient of the stop divides
  by. A non-finite state gives 1 - t: positive, since t <= 0, with slope -1.
  diffrax passes the state by keyword, as y.
  """
  metric_fn, _, initial_ray, z_target, should_log = args
  is_finite = jnp.all(jnp.isfinite(y))
  # The redshift is evaluated on a finite state, so its gradient is too.
  ray = jnp.where(is_finite, y[:8], initial_ray)
  z = get_redshift(metric_fn, initial_ray, ray) - 1.0
  value = jnp.maximum(z - z_target, DOMAIN_EDGE_T - ray[0])

  if os.environ.get("LUMPY_DEBUG") == "1":
    jax.lax.cond(
      should_log,
      lambda: jax.debug.print(
        "Event Check: l={l} t={t} z={z} | finite={fin}",
        l=t,
        t=ray[0],
        z=z,
        fin=is_finite,
      ),
      lambda: None,
    )

  return jnp.where(is_finite, value, 1.0 - t)


class _BracketBisection(optx.Bisection):
  """
  Bisection that stops once the bracket around the root is narrower than
  atol + rtol |t|, whatever the condition's value there, so the bracket
  also closes on a jump in the condition.
  """

  def terminate(self, fn, y, args, options, state, tags):
    del fn, args, options, tags
    scale = self.atol + self.rtol * jnp.abs(y)
    return jnp.abs(state.lower - state.upper) < scale, optx.RESULTS.successful


@eqx.filter_jit
def _integrate_geodesic(
  metric_fn: Callable[[jnp.ndarray], jnp.ndarray],
  initial_state: jnp.ndarray,
  l_max: float,
  z_target: jnp.ndarray,
  should_log: bool = False,
  saveat: diffrax.SaveAt | None = None,
  throw: bool = True,
) -> diffrax.Solution:
  """
  Integrates the ray to where it stops: the source, where the redshift first
  reaches z_target; the point where it fails or leaves the domain; or l_max.
  It saves that state alone, unless saveat asks for more (scripts.trace_ray
  saves every step). With throw=False, a failed solve returns its result
  code in place of raising, for the scripts that diagnose one.
  """
  # Pre-calculate Jacobian function once
  jac_fn = jax.jacfwd(metric_fn)

  # A state longer than the ray itself carries deviation vectors.
  system = (
    geodesic_deviation_system if initial_state.shape[0] > 8 else geodesic_system
  )
  term = diffrax.ODETerm(system)
  solver = diffrax.Tsit5()
  stepsize_controller = diffrax.PIDController(rtol=1e-5, atol=1e-6)

  # Bisection keeps the stop inside the step where the condition changed
  # sign. Its bracket closes to 1e-7 + 1e-6 |l| in affine parameter, a few
  # float32 ulps, in at most about 27 halvings of a step. diffrax brackets
  # the root from the step's start, where the condition is negative, to its
  # end, where it is not, which is flip=False. A condition within rounding of
  # zero at the end can read negative from the step's interpolant; the
  # bracket then closes on the end of the step.
  event = diffrax.Event(
    _stop_condition,
    # mypy reads Bisection's class variable norm as a constructor argument.
    root_finder=_BracketBisection(  # type: ignore[call-arg]
      rtol=1e-6, atol=1e-7, flip=False
    ),
  )

  # The controller picks the first step from the vector field at the
  # observer. A fixed first step longer than the ray can step past a point
  # where the ray diverges; the rejected trial's non-finite stages then reach
  # the gradient, though the solve discards them.
  sol = diffrax.diffeqsolve(
    term,
    solver,
    t0=0.0,
    t1=l_max,
    dt0=None,
    y0=initial_state,
    args=(metric_fn, jac_fn, initial_state[:8], z_target, should_log),
    stepsize_controller=stepsize_controller,
    event=event,
    saveat=diffrax.SaveAt(t1=True) if saveat is None else saveat,
    max_steps=4096,
    throw=throw,
  )
  return sol


def make_null_direction(
  g_obs: jnp.ndarray, direction: jnp.ndarray
) -> jnp.ndarray:
  """
  The null 4-vector of light reaching the observer from a sky direction.

  The observer is the comoving matter, with 4-velocity u, and its sky is laid
  out on a spatial triad orthonormal in the rest-frame metric h. The Cholesky
  factor h = L L^T gives the triad L^-T, which lies along the coordinate axes
  when h is isotropic. `direction` is a 3-vector in that triad, normalised
  here. With m the unit vector towards the source, orthogonal to u,
  k = u - m is null and has unit frequency for the observer, -u . k = 1.

  The spatial part of k points away from the source. The affine parameter
  runs backwards (l: 0 -> L_MAX < 0), so the ray advances towards the source
  into the past.
  """
  n = direction / jnp.sqrt(jnp.sum(jnp.square(direction)) + 1e-12)
  chol = jnp.linalg.cholesky(comoving_spatial_metric(g_obs))
  m_spatial = jnp.linalg.solve(chol.T, n)
  # Orthogonal to u: g_0mu m^mu = 0.
  m_time = -jnp.dot(g_obs[0, 1:4], m_spatial) / g_obs[0, 0]
  m = jnp.concatenate([m_time[None], m_spatial])
  return comoving_four_velocity(g_obs) - m


def _sky_axes(n: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
  """Two unit 3-vectors orthogonal to the unit vector n and to each other."""
  helper = jnp.where(
    jnp.abs(n[0]) < 0.9, jnp.array([1.0, 0.0, 0.0]), jnp.array([0.0, 1.0, 0.0])
  )
  e1 = jnp.cross(n, helper)
  e1 = e1 / jnp.sqrt(jnp.sum(jnp.square(e1)))
  return e1, jnp.cross(n, e1)


def area_distance(
  metric_fn: Callable[[jnp.ndarray], jnp.ndarray], state: jnp.ndarray
) -> jnp.ndarray:
  """
  The area distance d_A at a point on a ray traced with two deviation
  vectors, each started at the observer with zero separation and unit rate
  per radian of sky angle.

  The deviations are projected onto the screen at that point: the 2-plane
  orthogonal to the comoving u and to the ray's direction d in u's rest
  frame, k = omega (u + d). On the screen their inner products are
    G_AB = xi_A . xi_B + (u . xi_A)(u . xi_B) - (d . xi_A)(d . xi_B),
  and d_A^2 = sqrt(det G), the screen area per unit solid angle.
  """
  coords = state[:4]
  k = state[4:8]
  xi = state[8:].reshape(-1, 8)[:, :4]
  g = metric_fn(coords)
  u = comoving_four_velocity(g)
  d = k / comoving_frequency(g, k) - u

  xi_u = xi @ (g @ u)
  xi_d = xi @ (g @ d)
  gram = xi @ g @ xi.T + jnp.outer(xi_u, xi_u) - jnp.outer(xi_d, xi_d)
  det = gram[0, 0] * gram[1, 1] - gram[0, 1] * gram[1, 0]
  # The floor keeps the gradient finite at the observer, where d_A = 0.
  return jnp.sqrt(jnp.sqrt(jnp.maximum(det, 0.0) + 1e-30))


def bundle_initial_state(
  metric_fn: Callable[[jnp.ndarray], jnp.ndarray], direction: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
  """
  The ray from the observer at t=1.0 (today) towards a sky direction, with
  the deviation vectors to its neighbours along two orthogonal sky angles.

  Returns (initial_ray, initial_state): the ray's (x^mu, k^mu), and that
  followed by the deviations, the state _integrate_geodesic takes.
  """
  obs_coords = OBSERVER_COORDS
  g_obs = metric_fn(obs_coords)
  n = direction / jnp.sqrt(jnp.sum(jnp.square(direction)))
  e1, e2 = _sky_axes(n)

  # The initial rate of each deviation is the change in k per radian.
  k0, dk1 = jax.jvp(lambda m: make_null_direction(g_obs, m), (n,), (e1,))
  _, dk2 = jax.jvp(lambda m: make_null_direction(g_obs, m), (n,), (e2,))
  # One constant rescales the whole bundle so that dt/dl = 1 at the observer;
  # L_MAX is measured in it. Redshift and d_A do not depend on the affine
  # scale.
  affine_scale = 1.0 / k0[0]
  k0, dk1, dk2 = k0 * affine_scale, dk1 * affine_scale, dk2 * affine_scale
  zeros = jnp.zeros(4)
  initial_ray = jnp.concatenate([obs_coords, k0])
  initial_state = jnp.concatenate([initial_ray, zeros, dk1, zeros, dk2])
  return initial_ray, initial_state


def _solve_bundle(
  metric_fn: Callable[[jnp.ndarray], jnp.ndarray],
  z_target: float,
  direction: jnp.ndarray,
  should_log: bool,
) -> tuple[jnp.ndarray, jnp.ndarray, diffrax.Solution]:
  """
  Integrates the ray bundle towards a sky direction (see
  bundle_initial_state) to where it stops (see _integrate_geodesic).

  Returns (initial_ray, initial_state, solution).
  """
  initial_ray, initial_state = bundle_initial_state(metric_fn, direction)
  sol = _integrate_geodesic(
    metric_fn,
    initial_state,
    L_MAX,
    jnp.asarray(z_target),
    should_log=should_log,
  )
  return initial_ray, initial_state, sol


def ray_ode_steps(
  metric_fn: Callable[[jnp.ndarray], jnp.ndarray],
  z_target: float,
  direction: jnp.ndarray,
) -> jnp.ndarray:
  """
  The number of steps the ODE solver takes along the ray that
  get_luminosity_distance traces towards a sky direction, the main cost of
  its ray trace.
  """
  *_, sol = _solve_bundle(metric_fn, z_target, direction, False)
  return sol.stats["num_steps"]


def _trace_bundle(
  metric_fn: Callable[[jnp.ndarray], jnp.ndarray],
  z_target: float,
  direction: jnp.ndarray,
  should_log: bool,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """
  Traces the ray towards a sky direction to where it stops (see
  _solve_bundle).

  Returns (state, reached, z, d_A) there. reached says the ray stopped at the
  source, where the redshift first reaches z_target: the stop condition's
  redshift term is the one at zero. Otherwise it stopped at the edge of the
  domain, where it failed, or at L_MAX, and z is the redshift it got to. A
  non-finite final state is replaced by the initial state, so z and d_A, and
  their gradients, stay finite.
  """
  initial_ray, initial_state, sol = _solve_bundle(
    metric_fn, z_target, direction, should_log
  )

  # diffrax types ys and event_mask as optional (None without a SaveAt or an
  # event); _integrate_geodesic always passes both.
  assert sol.ys is not None and sol.event_mask is not None
  final = sol.ys[-1]
  is_finite = jnp.all(jnp.isfinite(final))
  state = jnp.where(is_finite, final, initial_state)

  z = get_redshift(metric_fn, initial_ray, state[:8]) - 1.0
  at_source = z - z_target >= DOMAIN_EDGE_T - state[0]
  reached = sol.event_mask & is_finite & at_source
  return state, reached, z, area_distance(metric_fn, state)


def get_luminosity_distance(
  metric_fn: Callable[[jnp.ndarray], jnp.ndarray],
  z_target: float,
  direction: jnp.ndarray,
  should_log: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray]:
  """
  Calculates dL(z) by integrating null geodesics backwards from observer.

  Observer is placed at t=1.0 (today) in the normalized training domain.
  `direction` is a required 3-vector giving the source's position on the
  observer's sky. It has no default: every caller must say where it is
  looking.

  The ray stops at the source, the first point where its redshift reaches
  z_target, and the distance is the model's own luminosity distance there,
  dL = (1 + z)^2 d_A (Etherington reciprocity), with the area distance d_A
  from the focusing and shear of the ray bundle.

  Returns (dL_mpc, z_reached). A ray that reaches its source reports exactly
  z_target; the root finder places the stop within its bracket of it. A
  ray that does not reports the redshift it got to, and dL_mpc is
  meaningless: callers MUST check z_reached >= z_target.
  """
  _, reached, z, d_a = _trace_bundle(metric_fn, z_target, direction, should_log)
  z_reached = jnp.where(reached, z_target, z)

  if os.environ.get("LUMPY_DEBUG") == "1":
    jax.lax.cond(
      should_log,
      lambda: jax.debug.print(
        "\n--- dL Diagnostics ---\nz_target: {z}\nz_reached: {zr}",
        z=z_target,
        zr=z_reached,
      ),
      lambda: None,
    )

  # Reachability is reported separately from the distance, so the two
  # failure modes (wrong distances vs. insufficient redshift range) cannot
  # trade off inside one scalar.
  return jnp.square(1.0 + z) * d_a * L_UNIT, z_reached


def get_bao_distances(
  metric_fn: Callable[[jnp.ndarray], jnp.ndarray],
  z_target: float,
  should_log: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray]:
  """
  Calculates the BAO Transverse (D_M) and Radial (D_H) distances in Mpc.
  To account for anisotropy, it shoots rays along the 3 principal spatial axes
  and returns the angular average.
  """

  def shoot_ray(axis_idx):
    state, reached, z, d_a = _trace_bundle(
      metric_fn, z_target, jnp.eye(3)[axis_idx], should_log
    )

    # Transverse comoving distance D_M = (1 + z) d_A at the source.
    dm_unit = (1.0 + z) * d_a

    # Radial distance D_H at the source's time.
    coords_target = jnp.array([state[0], 0.0, 0.0, 0.0])
    # Directional expansion rate of the comoving matter, per unit proper
    # time.
    kinematics = comoving_kinematics(
      metric_fn(coords_target), jax.jacfwd(metric_fn)(coords_target)
    )
    h_dir = kinematics.h_dir[axis_idx]

    h_recip = 1.0 / (jnp.abs(h_dir) + 1e-9)
    dh_unit = jnp.minimum(h_recip, -L_MAX) + 0.01 * jnp.maximum(
      0.0, h_recip - (-L_MAX)
    )

    # Apply penalty if target z was unreachable
    penalty = jnp.where(reached, 0.0, 10 * jnp.maximum(0.0, z_target - z))

    return dm_unit + penalty, dh_unit + penalty

  # Shoot rays along the 3 principal axes
  dm_x, dh_x = shoot_ray(0)
  dm_y, dh_y = shoot_ray(1)
  dm_z, dh_z = shoot_ray(2)

  dm_mean = (dm_x + dm_y + dm_z) / 3.0
  dh_mean = (dh_x + dh_y + dh_z) / 3.0

  return dm_mean * L_UNIT, dh_mean * L_UNIT
