import numpy as np
from scipy.spatial.transform import Rotation

from gnc.attitude.quaternion import dcm_from_quat, from_rotvec, quat_multiply


def test_quaternion_composition_against_documented_scipy_oracle():
    # SciPy Rotation.__mul__ API, Examples: p*q applies q then p.
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.__mul__.html
    left = from_rotvec(np.array([0.3, -0.8, 1.2]))
    right = from_rotvec(np.array([-0.6, 0.1, 0.4]))
    expected = (Rotation.from_quat(left) * Rotation.from_quat(right)).as_matrix()
    np.testing.assert_allclose(dcm_from_quat(quat_multiply(left, right)), expected, atol=1e-14)