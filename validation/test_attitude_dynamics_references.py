"""
Rigid-body kinematics and dynamics against analytic results.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from gnc.attitude.dynamics import AttitudeState, attitude_derivative, torque_free_history
from gnc.attitude.quaternion import dcm_from_quat, normalize
from gnc.sim.integrators import rk4_step

IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])
ZERO = np.zeros(3)


def test_passive_kinematics_constant_rate():
    # Rdot_bi=-[omega_b]x R_bi, exact solution exp(-[omega]x*t).
    # Fitzpatrick Newtonian Dynamics eq. (502), rotating-frame transport theorem.
    omega = np.array([0.1, -0.2, 0.3])
    state = np.r_[IDENTITY, omega]

    def rhs(t, y):
        return attitude_derivative(AttitudeState(y[:4], y[4:]), np.eye(3), ZERO, ZERO, ZERO)

    for index in range(100):
        state = rk4_step(rhs, index * 0.01, state, 0.01)
        state[:4] = normalize(state[:4])
    np.testing.assert_allclose(
        dcm_from_quat(state[:4]), Rotation.from_rotvec(-omega).as_matrix(), atol=2e-13
    )


def test_torque_free_energy_and_inertial_momentum():
    # Fitzpatrick, Euler's Equations (501)-(506), and kinetic energy T=omega.I.omega/2.
    # https://farside.ph.utexas.edu/teaching/336k/lectures/node68.html
    # 20 s at 0.02 s step, |omega|~0.4 rad/s: fourth-order drift budget 1e-9 relative.
    inertia = np.diag([2.0, 3.0, 4.0])
    history = torque_free_history(
        AttitudeState(IDENTITY, np.array([0.3, -0.2, 0.1])), inertia, 20, 0.02
    )
    assert np.max(np.abs(history.energy_j / history.energy_j[0] - 1)) < 1e-9
    errors = np.linalg.norm(history.momentum_eci_nms - history.momentum_eci_nms[0], axis=1)
    assert errors.max() / np.linalg.norm(history.momentum_eci_nms[0]) < 1e-9


def test_axisymmetric_top_against_analytic_solution():
    # Fitzpatrick, same source, symmetric free top: omega_x+i omega_y
    # = (omega_x0+i omega_y0)*exp(i*(Iz-Ix)*omega_z/Ix*t).
    inertia = np.diag([2.0, 2.0, 3.0])
    state = np.r_[IDENTITY, [0.2, 0.0, 0.3]]

    def rhs(t, y):
        return attitude_derivative(AttitudeState(y[:4], y[4:]), inertia, ZERO, ZERO, ZERO)

    for index in range(100):
        state = rk4_step(rhs, index * 0.1, state, 0.1)
    expected = np.array([0.2 * np.cos(1.5), 0.2 * np.sin(1.5), 0.3])
    np.testing.assert_allclose(state[4:], expected, rtol=0, atol=2e-10)


def test_internal_wheel_exchange_preserves_total_inertial_momentum():
    # Angular momentum balance, Fitzpatrick eq. (503); internal motor torque cancels.
    inertia = np.diag([2.0, 3.0, 4.0])
    state = np.r_[IDENTITY, [0.1, 0.2, -0.1], [0.05, 0.01, -0.02]]
    wheel_rate = np.array([0.002, -0.003, 0.001])
    initial_h = inertia @ state[4:7] + state[7:]

    def rhs(t, y):
        return np.r_[
            attitude_derivative(AttitudeState(y[:4], y[4:7]), inertia, ZERO, y[7:], wheel_rate),
            wheel_rate,
        ]

    for index in range(100):
        state = rk4_step(rhs, index * 0.02, state, 0.02)
        state[:4] = normalize(state[:4])
    np.testing.assert_allclose(
        dcm_from_quat(state[:4]).T @ (inertia @ state[4:7] + state[7:]),
        initial_h,
        rtol=0,
        atol=1e-11,
        )
