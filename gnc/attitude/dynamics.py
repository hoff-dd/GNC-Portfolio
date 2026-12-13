"""
Passive quaternion kinematics and rigid-body dynamics with stored wheel momentum.
"""

from dataclasses import dataclass

import numpy as np

from gnc.validation import Array, inertia_tensor, positive, vector
from gnc.attitude.quaternion import dcm_from_quat, normalize, quat_multiply
from gnc.sim.integrators import rk4_step


@dataclass
class AttitudeState:
    q_b_from_i: Array
    omega_body_radps: Array

    def __post_init__(self) -> None:
        self.q_b_from_i = normalize(self.q_b_from_i)
        self.omega_body_radps = vector(self.omega_body_radps, 3, "omega_body_radps")


def attitude_derivative(state: AttitudeState, inertia_body_kgm2: Array, torque_external_body_nm: Array,
                        momentum_wheels_body_nms: Array, momentum_rate_wheels_body_nm: Array,) -> Array:

    inertia = inertia_tensor(inertia_body_kgm2)
    external = vector(torque_external_body_nm, 3, "torque_external_body_nm")
    wheel_h = vector(momentum_wheels_body_nms, 3, "momentum_wheels_body_nms")
    wheel_hdot = vector(momentum_rate_wheels_body_nm, 3, "momentum_rate_wheels_body_nm")
    omega = state.omega_body_radps
    qdot = -0.5 * quat_multiply(np.r_[omega, 0.0], state.q_b_from_i)
    omegadot = np.linalg.solve(
        inertia, external - wheel_hdot - np.cross(omega, inertia @ omega + wheel_h)
    )
    return np.concatenate((qdot, omegadot))


@dataclass
class TorqueFreeHistory:

    time_s: Array
    energy_j: Array
    momentum_eci_nms: Array

def torque_free_history(initial: AttitudeState, inertia_body_kgm2: Array, duration_s: float, dt_s: float,) -> TorqueFreeHistory:
    inertia = inertia_tensor(inertia_body_kgm2)
    positive(duration_s, "duration_s")
    positive(dt_s, "dt_s")
    time = np.r_[np.arange(0, duration_s, dt_s), duration_s]
    energy = np.empty(len(time))
    momentum = np.empty((len(time), 3))
    state = np.concatenate((initial.q_b_from_i, initial.omega_body_radps))
    zero = np.zeros(3)

    def rhs(_time_s: float, values: Array) -> Array:
        return attitude_derivative(AttitudeState(values[:4], values[4:]), inertia, zero, zero, zero)

    for index, current_time in enumerate(time):
        energy[index] = state[4:] @ inertia @ state[4:] / 2
        momentum[index] = dcm_from_quat(state[:4]).T @ inertia @ state[4:]
        if index < len(time) - 1:
            state = rk4_step(rhs, float(current_time), state, float(time[index + 1] - current_time))
            state[:4] = normalize(state[:4])
    return TorqueFreeHistory(time, energy, momentum)
