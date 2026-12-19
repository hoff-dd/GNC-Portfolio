"""
Orbit forces against published vectors and analytic results
"""

import numpy as np
from scipy.integrate import solve_ivp

from gnc.orbit.dynamics import EarthModel, gravity_eci_mps2
from gnc.sim.integrators import rk4_step


def test_published_two_body_vector():
    # Bryan Weber, Orbital Mechanics & Astrodynamics, Universal Lagrange
    # Coefficients example, eq. (275) and printed r/v at t=3600 s.
    # https://orbital-mechanics.space/time-since-periapsis-and-keplers-equation/universal-lagrange-coefficients-example.html
    # Printed position precision 0.001 km -> 0.5 m; velocity 0.001 km/s -> 0.5 m/s.
    earth = EarthModel(j2=0)
    state = np.array([7000e3, -12124e3, 0, 2667.9, 4621.0, 0])

    def rhs(t, y):
        return np.r_[y[3:], gravity_eci_mps2(y[:3], earth)]

    for t in np.arange(0, 3600, 2):
        state = rk4_step(rhs, float(t), state, 2.0)
    np.testing.assert_allclose(state[:3], [-3297797.0, 7413380.0, 0], rtol=0, atol=0.5)
    np.testing.assert_allclose(state[3:], [-8298.0, -964.0, 0], rtol=0, atol=0.5)


def test_j2_is_gradient_of_potential():
    # Curtis, 4th ed., ch. 12: degree-two zonal potential.
    # Independent finite-difference derivative of potential, not component acceleration.
    earth = EarthModel()
    position = np.array([6.8e6, 1e6, 2e6])

    def potential(r):
        radius = np.linalg.norm(r)
        return (
                earth.mu_m3ps2
                / radius
                * (1 - earth.j2 * (earth.radius_m / radius) ** 2 * (3 * (r[2] / radius) ** 2 - 1) / 2)
        )

    step_m = 10.0
    gradient = np.array(
        [
            (potential(position + step_m * axis) - potential(position - step_m * axis))
            / (2 * step_m)
            for axis in np.eye(3)
        ]
    )
    # Centered difference O((10m/7000km)^2), with cancellation roundoff ~1e-9 m/s^2.
    np.testing.assert_allclose(gravity_eci_mps2(position), gradient, rtol=0, atol=2e-9)


def test_circular_orbit_against_analysis_solver():
    # Circular Kepler solution r=a[cos(nt),sin(nt),0], n=sqrt(mu/a^3), Curtis ch. 2.
    # DOP853 (SciPy solve_ivp) is an explicitly analysis-only independent integrator.
    earth = EarthModel(j2=0)
    radius = 7e6
    speed = np.sqrt(earth.mu_m3ps2 / radius)
    period = 2 * np.pi * np.sqrt(radius**3 / earth.mu_m3ps2)
    initial = np.array([radius, 0, 0, 0, speed, 0])

    def rhs(t, y):
        return np.r_[y[3:], gravity_eci_mps2(y[:3], earth)]

    oracle = solve_ivp(rhs, (0, period), initial, method="DOP853", rtol=1e-12, atol=1e-10)
    state = initial.copy()
    step = period / 600
    for index in range(600):
        state = rk4_step(rhs, index * step, state, step)
    # 600 steps/revolution: position budget 5 cm, velocity budget 0.05 mm/s.
    np.testing.assert_allclose(state[:3], oracle.y[:3, -1], rtol=0, atol=0.05)
    np.testing.assert_allclose(state[3:], oracle.y[3:, -1], rtol=0, atol=5e-5)
