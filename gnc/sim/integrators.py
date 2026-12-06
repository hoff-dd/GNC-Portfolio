"""
Runge-Kutta integration
"""

from collections.abc import Callable

import numpy as np

from gnc.validation import Array, positive


def rk4_step(rhs: Callable[[float, Array], Array], time_s: float, state: Array, dt_s: float) -> Array:
    positive(dt_s, "dt_s")
    if not np.isfinite(time_s) or not np.all(np.isfinite(state)):
        raise ValueError("time and state must be finite")

    def evaluate(stage_time_s: float, stage_state: Array) -> Array:
        derivative = np.asarray(rhs(stage_time_s, stage_state), dtype=float)
        if derivative.shape != state.shape or not np.all(np.isfinite(derivative)):
            raise ValueError("rhs must return a finite derivative with the state shape")
        return derivative

    k1 = evaluate(time_s, state)
    k2 = evaluate(time_s + dt_s / 2, state + dt_s * k1 / 2)
    k3 = evaluate(time_s + dt_s / 2, state + dt_s * k2 / 2)
    k4 = evaluate(time_s + dt_s, state + dt_s * k3)
    result = state + dt_s * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    if result.shape != state.shape or not np.all(np.isfinite(result)):
        raise ValueError("integration produced an invalid state")
    return result
