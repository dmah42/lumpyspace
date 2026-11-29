"""
Unit tests for the geodesic equations.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx
import pytest

from src.core.kinematics import comoving_four_velocity
from src.physics.geodesics import (
  DOMAIN_EDGE_T,
  L_UNIT,
  _BracketBisection,
  _trace_bundle,
  geodesic_system,
  get_bao_distances,
  get_luminosity_distance,
  make_null_direction,
  ray_ode_steps,
)


def test_minkowski_geodesic():
  """
  Verification of Geodesic Equations in Flat Spacetime.

  Physical Principle: In Minkowski space (flat spacetime), all Christoffel
  symbols are zero. Therefore, the geodesic equation dk^mu/dl = 0 implies
  that light travels in straight lines with constant four-momentum.

  Verification Ritual:
  1. Define a standard Minkowski metric.
  2. Provide an initial state at the origin moving in the x-direction.
  3. Calculate the derivative (flow) using the geodesic_system.

  Expected Outcome:
  - dx^mu/dl must exactly match the initial four-momentum k^mu.
  - dk^mu/dl must be zero within numerical precision (1e-6).
  """

  def minkowski_metric(coords):
    return jnp.diag(jnp.array([-1.0, 1.0, 1.0, 1.0]))

  # Initial state: origin, moving in x direction
  # [t, x, y, z, kt, kx, ky, kz]
  state = jnp.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0])

  args = (minkowski_metric, jax.jacfwd(minkowski_metric), None, None, False)
  derivative = geodesic_system(0.0, state, args)

  # dx/dl should be k
  assert jnp.allclose(derivative[:4], state[4:])

  # dk/dl should be 0
  assert jnp.allclose(derivative[4:], 0.0, atol=1e-6)


@pytest.mark.parametrize("m", [0.5, 1.0, 2.0])
def test_schwarzschild_geodesic_acceleration(m):
  """
  Verification of Geodesic Acceleration in Curved Spacetime.

  Physical Principle: In a Schwarzschild metric (spherical mass), the spacetime
  is curved. A photon moving radially must experience non-zero 'acceleration'
  in its coordinate four-momentum (dk^mu/dl != 0) due to the non-vanishing
  gravitational field (Christoffel symbols).

  Verification Ritual:
  1. Define a Schwarzschild metric for a given mass 'm'.
  2. Place a photon at r=5 moving radially.
  3. Calculate the geodesic flow.

  Expected Outcome:
  - The radial component of the momentum derivative (dk^r/dl) must be
    significantly non-zero (> 1e-4).
  - Angular components should remain zero for purely radial motion.
  """

  def schwarzschild_metric(coords):
    t, r, theta, phi = coords
    f = 1.0 - 2.0 * m / r
    return jnp.diag(jnp.array([-f, 1.0 / f, r**2, r**2 * jnp.sin(theta) ** 2]))

  # State: r=5, moving radially (kr != 0)
  state = jnp.array([0.0, 5.0, jnp.pi / 2, 0.0, 1.0, 1.0, 0.0, 0.0])

  args = (
    schwarzschild_metric,
    jax.jacfwd(schwarzschild_metric),
    None,
    None,
    False,
  )
  derivative = geodesic_system(0.0, state, args)

  # Non-zero acceleration
  assert jnp.abs(derivative[5]) > 1e-4
  assert jnp.allclose(derivative[6:], 0.0, atol=1e-6)


def test_null_constraint_conservation():
  """
  Verification of the Null Geodesic Constraint Conservation.

  Physical Principle: A null geodesic (light ray) must always satisfy the
  constraint g_uv k^u k^v = 0 along its entire path. This implies that the
  derivative of this constraint along the geodesic flow must be zero.

  Verification Ritual:
  1. Define a time-dependent curved metric.
  2. Calculate the geodesic flow at a specific state.
  3. Use automatic differentiation (jax.grad) to find the gradient of the
     null constraint function.
  4. Perform the dot product (directional derivative) of the gradient and flow.

  Expected Outcome:
  - The change in the null constraint along the flow must be zero.
  - Due to metric regularization (1e-6) added for PINN training stability,
    we expect a small numerical residual, so we verify conservation to
    within 1e-6.
  """

  def curved_metric(coords):
    # A fake time-dependent metric for testing
    t, x, y, z = coords
    return jnp.diag(jnp.array([-1.0, 1.0 + 0.1 * t, 1.0, 1.0]))

  state = jnp.array([0.5, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0])

  # Manual check of the derivative of the constraint
  def constraint(s):
    coords = s[:4]
    k = s[4:]
    g = curved_metric(coords)
    return jnp.einsum("uv,u,v", g, k, k)

  # Derivative of constraint along the flow
  args = (curved_metric, jax.jacfwd(curved_metric), None, None, False)
  flow = geodesic_system(0.0, state, args)

  # grad(constraint) dot flow
  grad_c = jax.grad(constraint)(state)
  change_in_constraint = jnp.dot(grad_c, flow)

  # Tolerance loosened from 1e-12 to 1e-6 due to metric regularization
  # for PINN stability
  assert jnp.abs(change_in_constraint) < 1e-6


def test_bao_isotropy_on_flrw_metric():
  """
  Verification of BAO Isotropic Distances in Flat FLRW.

  Physical Principle: In a standard isotropic expanding universe (FLRW),
  the expansion rate and spatial geometry are identical in all directions.
  Therefore, shooting light rays along the x, y, and z axes must yield
  the exact same averaged distances, and must match the theoretical D_H.

  Verification Ritual:
  1. Define a standard flat expanding FLRW metric.
  2. Run the get_bao_distances ray-tracer at z=0.5.
  3. Verify that the function executes without shape errors and
     returns valid physical constraints.
  """

  def flrw_metric(coords):
    t, x, y, z = coords
    # Standard flat FLRW metric: ds^2 = -dt^2 + a(t)^2 (dx^2 + dy^2 + dz^2)
    # Using a simple expanding scale factor a(t) = exp(0.5 * (t - 1.0))
    a = jnp.exp(0.5 * (t - 1.0))
    spatial = a**2 * jnp.eye(3)
    g = jnp.zeros((4, 4))
    g = g.at[0, 0].set(-1.0)
    g = g.at[1:4, 1:4].set(spatial)
    return g

  z_target = 0.5

  # Run the function
  dm, dh = get_bao_distances(flrw_metric, z_target, should_log=False)

  # Validate types and physical constraints
  assert not jnp.isnan(dm), "Transverse distance is NaN"
  assert not jnp.isnan(dh), "Radial distance is NaN"

  # Both distances must be strictly positive in an expanding universe
  assert dm > 0.0, f"Expected positive Transverse distance, got {dm}"
  assert dh > 0.0, f"Expected positive Radial distance, got {dh}"

  # We can also do a direct calculation of D_H at z_target to ensure math is
  # correct.
  # For a(t) = exp(0.5*(t-1)), H = a'/a = 0.5
  # So D_H = 1/H = 2.0 in code units.
  # In physical units: D_H = 2.0 * L_UNIT
  assert jnp.allclose(
    dh, 2.0 * L_UNIT, atol=1e-1
  ), f"Expected D_H ~ {2.0 * L_UNIT}, got {dh}"


# Flat FLRW with a(t) = exp(H (t - 1)), so a = 1 today. Its luminosity
# distance is dL = z (1 + z) / H.
_HUBBLE = 0.5


def _flat_flrw(coords):
  a = jnp.exp(_HUBBLE * (coords[0] - 1.0))
  return jnp.diag(jnp.array([-1.0, a**2, a**2, a**2]))


def _assert_flrw_luminosity_distance(metric_fn, direction):
  """
  Each ray stops at its source, reports exactly its target redshift, and
  gives the flat FLRW dL there.
  """
  z_targets = jnp.array([0.05, 0.5, 1.5, 2.3])
  dl, z_reached = jax.vmap(
    lambda z: get_luminosity_distance(metric_fn, z, direction)
  )(z_targets)

  assert jnp.array_equal(z_reached, z_targets)
  expected = z_targets * (1.0 + z_targets) / _HUBBLE * L_UNIT
  assert jnp.allclose(dl, expected, rtol=1e-4)


class _FlatFlrwModule(eqx.Module):
  """_flat_flrw with its expansion rate as a differentiable parameter."""

  hubble: jnp.ndarray

  def __call__(self, coords):
    a = jnp.exp(self.hubble * (coords[0] - 1.0))
    return jnp.diag(jnp.array([-1.0, a**2, a**2, a**2]))


def test_luminosity_distance_gradient_flows_through_the_stop_at_the_source():
  """
  In flat FLRW dL = z (1 + z) / H, so d dL / dH = -z (1 + z) / H^2. The ray's
  stopping point moves with H, and the gradient follows it.
  """
  z_target = 0.8
  direction = jnp.array([0.4, -0.7, 0.6])

  grad = jax.grad(
    lambda h: get_luminosity_distance(_FlatFlrwModule(h), z_target, direction)[
      0
    ]
  )(jnp.asarray(_HUBBLE))

  expected = -z_target * (1.0 + z_target) / _HUBBLE**2 * L_UNIT
  assert float(grad) == pytest.approx(expected, rel=1e-3)


def test_unreached_source_reports_the_redshift_the_ray_got_to():
  """
  Minkowski space has no redshift, so the ray never reaches its source. It
  stops at the edge of the domain and reports z = 0 with a finite distance.
  """

  def minkowski(coords):
    return jnp.diag(jnp.array([-1.0, 1.0, 1.0, 1.0]))

  direction = jnp.array([1.0, 0.0, 0.0])
  dl, z_reached = get_luminosity_distance(minkowski, 0.5, direction)
  state, reached, *_ = _trace_bundle(minkowski, 0.5, direction, False)

  assert float(z_reached) == pytest.approx(0.0, abs=1e-6)
  assert bool(jnp.isfinite(dl))
  assert not bool(reached)
  assert float(state[0]) == pytest.approx(DOMAIN_EDGE_T, abs=1e-5)


def test_stop_at_the_edge_of_the_domain_has_the_flrw_redshift_and_gradient():
  """
  A ray whose source lies beyond the edge of the domain stops at t =
  DOMAIN_EDGE_T. In flat FLRW, that is z = exp(H (1 - DOMAIN_EDGE_T)) - 1,
  with dL = z (1 + z) / H, and the stop moves with H so that
  dz/dH = (1 - DOMAIN_EDGE_T) exp(H (1 - DOMAIN_EDGE_T)).
  """
  hubble = 0.1
  span = 1.0 - DOMAIN_EDGE_T
  z_edge = float(jnp.exp(hubble * span)) - 1.0
  direction = jnp.array([0.4, -0.7, 0.6])

  def outputs(h):
    return get_luminosity_distance(_FlatFlrwModule(h), 5.0, direction)

  dl, z_reached = outputs(jnp.asarray(hubble))
  dz_dh = jax.grad(lambda h: outputs(h)[1])(jnp.asarray(hubble))
  ddl_dh = jax.grad(lambda h: outputs(h)[0])(jnp.asarray(hubble))

  assert float(z_reached) == pytest.approx(z_edge, rel=1e-4)
  assert float(dl) == pytest.approx(
    z_edge * (1.0 + z_edge) / hubble * L_UNIT, rel=1e-4
  )
  assert float(dz_dh) == pytest.approx(span * (1.0 + z_edge), rel=1e-3)
  assert bool(jnp.isfinite(ddl_dh))


def test_a_batch_of_rays_stopping_at_the_source_and_at_the_edge():
  """
  Under vmap, the stop's root find runs for every ray when any ray's
  condition changes sign, so a batch mixes rays that stop at their source,
  rays that stop at the edge of the domain, and their gradients.
  """
  hubble = 0.1
  z_edge = float(jnp.exp(hubble * (1.0 - DOMAIN_EDGE_T))) - 1.0
  z_targets = jnp.array([0.003, 0.05, 0.5, 2.0, 5.0])
  directions = jnp.array(
    [
      [1.0, 0.0, 0.0],
      [0.0, -1.0, 0.0],
      [0.4, -0.7, 0.6],
      [0.0, 0.0, 1.0],
      [-0.3, 0.5, 0.8],
    ]
  )

  def outputs(h):
    return jax.vmap(
      lambda z, d: get_luminosity_distance(_FlatFlrwModule(h), z, d)
    )(z_targets, directions)

  dl, z_reached = outputs(jnp.asarray(hubble))
  grads = [
    jax.grad(lambda h, i=i: jnp.sum(outputs(h)[i]))(jnp.asarray(hubble))
    for i in (0, 1)
  ]

  inside = z_targets < z_edge
  assert jnp.array_equal(z_reached[inside], z_targets[inside])
  assert jnp.allclose(z_reached[~inside], z_edge, rtol=1e-4)
  expected_z = jnp.where(inside, z_targets, z_edge)
  assert jnp.allclose(
    dl, expected_z * (1.0 + expected_z) / hubble * L_UNIT, rtol=1e-4
  )
  assert all(bool(jnp.isfinite(g)) for g in grads)


def test_bracket_bisection_closes_on_a_jump():
  """The bracket closes on a jump in the condition, where |f| never shrinks."""
  sol = optx.root_find(
    lambda t, _: jnp.where(t < -0.3, 1.0, -1.0),
    _BracketBisection(rtol=1e-6, atol=1e-7, flip=False),
    y0=jnp.asarray(-1.0),
    options={"lower": jnp.asarray(0.0), "upper": jnp.asarray(-1.0)},
  )

  assert float(sol.value) == pytest.approx(-0.3, abs=1e-6)


def test_bracket_bisection_closes_on_the_end_when_both_ends_read_negative():
  """
  A condition within rounding of zero at the end of the step can read
  negative there. The bracket then closes on the end of the step.
  """
  sol = optx.root_find(
    lambda t, _: -1e-9 + 0.0 * t,
    _BracketBisection(rtol=1e-6, atol=1e-7, flip=False),
    y0=jnp.asarray(-1.0),
    options={"lower": jnp.asarray(0.0), "upper": jnp.asarray(-1.0)},
  )

  assert float(sol.value) == pytest.approx(-1.0, abs=1e-6)


def test_null_direction_is_null_with_unit_frequency():
  """
  The observer's photon is null and has unit frequency for the comoving
  observer, with lapse, shift and anisotropy all present.
  """
  g = jnp.array(
    [
      [-1.2, 0.1, -0.05, 0.02],
      [0.1, 2.0, 0.3, 0.0],
      [-0.05, 0.3, 0.8, 0.1],
      [0.02, 0.0, 0.1, 1.4],
    ]
  )

  k = make_null_direction(g, jnp.array([0.3, -0.5, 0.8]))

  assert float(jnp.einsum("mn,m,n->", g, k, k)) == pytest.approx(0.0, abs=1e-6)
  u = comoving_four_velocity(g)
  assert float(-jnp.einsum("mn,m,n->", g, u, k)) == pytest.approx(1.0)


@pytest.mark.parametrize(
  "direction", [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.4, -0.7, 0.6]]
)
def test_luminosity_distance_matches_flat_flrw(direction):
  _assert_flrw_luminosity_distance(_flat_flrw, jnp.array(direction))


@pytest.mark.parametrize(
  "direction", [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.3, 0.5, 0.8]]
)
def test_luminosity_distance_ignores_a_linear_change_of_spatial_coordinates(
  direction,
):
  """
  x = A x' gives the observer an anisotropic, non-diagonal h. The spacetime
  is the same FLRW universe, so dL(z) is unchanged in every direction.
  """
  a_matrix = jnp.array([[1.3, 0.2, 0.0], [0.0, 0.8, 0.1], [0.1, 0.0, 1.1]])

  def transformed(coords):
    x = a_matrix @ coords[1:4]
    g = _flat_flrw(jnp.concatenate([coords[:1], x]))
    return g.at[1:4, 1:4].set(a_matrix.T @ g[1:4, 1:4] @ a_matrix)

  _assert_flrw_luminosity_distance(transformed, jnp.array(direction))


def test_ray_ode_steps_counts_the_steps_of_the_traced_ray():
  steps = ray_ode_steps(_flat_flrw, 2.3, jnp.array([0.4, -0.7, 0.6]))

  # The solver stops at max_steps = 4096, so a count below it is a ray that
  # ended on its own termination condition.
  assert 0 < int(steps) < 4096


@pytest.mark.parametrize("direction", [[1.0, 0.0, 0.0], [-0.6, 0.0, 0.8]])
def test_luminosity_distance_with_a_shift_from_reslicing(direction):
  """
  t = t' - c x keeps every comoving worldline and gives the metric a shift
  g_0x = c. The redshift and distance between the same observers are
  unchanged.
  """
  c = 0.1

  def resliced(coords):
    t = coords[0] - c * coords[1]
    g = _flat_flrw(jnp.concatenate([t[None], coords[1:4]]))
    g = g.at[0, 1].set(c).at[1, 0].set(c)
    return g.at[1, 1].add(-(c**2))

  _assert_flrw_luminosity_distance(resliced, jnp.array(direction))
