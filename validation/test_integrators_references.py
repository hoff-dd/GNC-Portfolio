"""
RK4 against an analytic solution.
"""

import numpy as np

from gnc.sim.integrators import rk4_step

def test_rk4_fourth_order_against_exponential():
    errors = []
    for step in [0.1, 0.05]:
        value = np.ones(1)
        for t in np.arange(0, 1, step):
            value = rk4_step(lambda time, y: y, float(t), value, step)
        errors.append(abs(value[0] - np.e))
    assert 15 < errors[0] / errors[1] < 17