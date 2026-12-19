import numpy as np
import pytest

from gnc.orbit.dynamics import (
    EarthModel,
    ExponentialAtmosphere,
    OrbitState,
    drag_force_eci_n,
    gravity_eci_mps2,
)

ZERO = np.zeros(3)


def test_orbit_force_boundaries():
    with pytest.raises(ValueError):
        gravity_eci_mps2(np.zeros(3))
    with pytest.raises(ValueError):
        ExponentialAtmosphere(scale_height_m=0)
    with pytest.raises(ValueError):
        ExponentialAtmosphere().density(-1)
    atmosphere = ExponentialAtmosphere()
    assert atmosphere.density(460000) / atmosphere.density(400000) == pytest.approx(np.exp(-1))
    earth = EarthModel()
    position = np.array([earth.radius_m + 400000, 0, 0])
    rotation_velocity = np.cross([0, 0, earth.rotation_radps], position)
    np.testing.assert_array_equal(
        drag_force_eci_n(OrbitState(position, rotation_velocity), 1, 2, atmosphere), ZERO
    )
    force = drag_force_eci_n(
        OrbitState(position, rotation_velocity + np.array([0, 7000, 0])), 1, 2, atmosphere
    )
    assert force[1] < 0
