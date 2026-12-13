import numpy as np

from gnc.attitude.dynamics import AttitudeState, attitude_derivative

IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])
ZERO = np.zeros(3)

def test_wheel_reaction_sign():
    state = AttitudeState(IDENTITY, ZERO)
    derivative = attitude_derivative(state, np.eye(3), ZERO, ZERO, np.array([0, 0, 1.0]))
    np.testing.assert_array_equal(derivative[4:], [0, 0, -1])