"""
Unit tests for gnc.attitude.quaternion, with scipy as the oracle.
"""

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from gnc.attitude.quaternion import dcm_from_quat, normalize, quat_multiply

N_RANDOM = 50
ATOL = 1e-14

IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])


@pytest.fixture
def random_quats() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Two independent sets of uniformly distributed unit quaternions, shape (N_RANDOM, 4)."""
    rng = np.random.default_rng(20261004)
    return (
        Rotation.random(N_RANDOM, random_state=rng).as_quat(),
        Rotation.random(N_RANDOM, random_state=rng).as_quat(),
    )


def assert_same_rotation(q_actual: NDArray[np.float64], q_expected: NDArray[np.float64]) -> None:
    """q and -q are the same rotation; compare up to that sign."""
    sign = 1.0 if np.dot(q_actual, q_expected) >= 0.0 else -1.0
    np.testing.assert_allclose(sign * q_actual, q_expected, atol=ATOL)




@pytest.mark.parametrize(
    ("q_lhs", "q_rhs", "expected"),
    [
        # Hamilton basis products: ij = k, jk = i, ki = j, and ji = -k.
        ([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]),
        ([0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
        ([0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]),
        ([0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0]),
        # i^2 = -1
        ([1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, -1.0]),
    ],
)
def test_multiply_basis_elements(
        q_lhs: list[float], q_rhs: list[float], expected: list[float]
) -> None:
    # Exact sign matters here: this is what separates Hamilton from Shuster/JPL.
    np.testing.assert_allclose(quat_multiply(np.array(q_lhs), np.array(q_rhs)), expected, atol=ATOL)


def test_multiply_identity(random_quats: tuple[NDArray[np.float64], NDArray[np.float64]]) -> None:
    for q in random_quats[0]:
        np.testing.assert_allclose(quat_multiply(q, IDENTITY), q, atol=ATOL)
        np.testing.assert_allclose(quat_multiply(IDENTITY, q), q, atol=ATOL)


def test_multiply_matches_scipy(
        random_quats: tuple[NDArray[np.float64], NDArray[np.float64]],
) -> None:
    for q_lhs, q_rhs in zip(*random_quats, strict=True):
        expected = (Rotation.from_quat(q_lhs) * Rotation.from_quat(q_rhs)).as_quat()
        assert_same_rotation(quat_multiply(q_lhs, q_rhs), expected)


def test_multiply_preserves_unit_norm(
        random_quats: tuple[NDArray[np.float64], NDArray[np.float64]],
) -> None:
    for q_lhs, q_rhs in zip(*random_quats, strict=True):
        assert np.linalg.norm(quat_multiply(q_lhs, q_rhs)) == pytest.approx(1.0, abs=ATOL)


def test_multiply_is_associative(
        random_quats: tuple[NDArray[np.float64], NDArray[np.float64]],
) -> None:
    q_a, q_b = random_quats
    q_c = np.roll(q_a, 1, axis=0)
    for a, b, c in zip(q_a, q_b, q_c, strict=True):
        np.testing.assert_allclose(
            quat_multiply(quat_multiply(a, b), c),
            quat_multiply(a, quat_multiply(b, c)),
            atol=ATOL,
        )


def test_multiply_output_shape() -> None:
    assert quat_multiply(IDENTITY, IDENTITY).shape == (4,)


def test_dcm_identity() -> None:
    np.testing.assert_allclose(dcm_from_quat(IDENTITY), np.eye(3), atol=ATOL)


def test_dcm_matches_scipy(random_quats: tuple[NDArray[np.float64], NDArray[np.float64]]) -> None:
    for q_b_from_a in random_quats[0]:
        np.testing.assert_allclose(
            dcm_from_quat(q_b_from_a), Rotation.from_quat(q_b_from_a).as_matrix(), atol=ATOL
        )


def test_dcm_is_proper_orthogonal(
        random_quats: tuple[NDArray[np.float64], NDArray[np.float64]],
) -> None:
    for q_b_from_a in random_quats[0]:
        R_b_from_a = dcm_from_quat(q_b_from_a)
        np.testing.assert_allclose(R_b_from_a @ R_b_from_a.T, np.eye(3), atol=ATOL)
        assert np.linalg.det(R_b_from_a) == pytest.approx(1.0, abs=ATOL)


def test_dcm_sign_invariant(random_quats: tuple[NDArray[np.float64], NDArray[np.float64]]) -> None:
    for q_b_from_a in random_quats[0]:
        np.testing.assert_allclose(dcm_from_quat(-q_b_from_a), dcm_from_quat(q_b_from_a), atol=ATOL)


def test_dcm_known_rotation_about_z() -> None:
    # Frame b is frame a rotated +90 deg about z. The a-frame x axis, seen from b, lies along -y.
    half = np.sqrt(0.5)
    q_b_from_a = np.array([0.0, 0.0, -half, half])
    np.testing.assert_allclose(
        dcm_from_quat(q_b_from_a) @ np.array([1.0, 0.0, 0.0]), [0.0, -1.0, 0.0], atol=ATOL
    )


def test_dcm_composition_matches_quaternion_composition(
        random_quats: tuple[NDArray[np.float64], NDArray[np.float64]],
) -> None:
    # R_c_from_a = R_c_from_b @ R_b_from_a must agree with q_c_from_a = q_c_from_b (x) q_b_from_a.
    for q_c_from_b, q_b_from_a in zip(*random_quats, strict=True):
        np.testing.assert_allclose(
            dcm_from_quat(quat_multiply(q_c_from_b, q_b_from_a)),
            dcm_from_quat(q_c_from_b) @ dcm_from_quat(q_b_from_a),
            atol=ATOL,
            )

def test_dcm_output_shape() -> None:
    assert dcm_from_quat(IDENTITY).shape == (3, 3)

@pytest.mark.parametrize("bad", [np.zeros(4), np.ones(3), np.array([0, 0, np.nan, 1])])
def test_invalid_quaternion(bad):
    with pytest.raises(ValueError):
        normalize(bad)


def test_normalization_large_values():
    np.testing.assert_allclose(normalize(np.full(4, 1e300)), np.full(4, 0.5))
