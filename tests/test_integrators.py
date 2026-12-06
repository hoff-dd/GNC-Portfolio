"""
Unit tests for gnc.sim.integrators. Step and derivative error paths.
"""

import numpy as np
import pytest

from gnc.sim.integrators import rk4_step


@pytest.mark.parametrize("bad", [0.0, -1.0, np.inf, np.nan])
def test_invalid_integration_step(bad):
    with pytest.raises(ValueError):
        rk4_step(lambda t, y: y, 0, np.ones(1), bad)


@pytest.mark.parametrize("derivative", [np.ones(1), np.full(3, np.nan)])
def test_invalid_derivative_shape_and_values(derivative):
    with pytest.raises(ValueError, match="derivative"):
        rk4_step(lambda t, y: derivative, 0, np.ones(3), 0.1)
