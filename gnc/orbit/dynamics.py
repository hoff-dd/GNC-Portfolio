"""
Earth centered inertial orbit forces with an illustrative atmosphere.
"""

from dataclasses import dataclass

import numpy as np

from gnc.validation import Array, positive, vector

MU_EARTH_M3PS2 = 3.986004418e14
R_EARTH_M = 6378137.0
J2_EARTH = 1.08262668e-3
EARTH_RATE_RADPS = 7.292115e-5


@dataclass
class OrbitState:
    r_eci_m: Array
    v_eci_mps: Array

    def __post_init__(self) -> None:
        self.r_eci_m = vector(self.r_eci_m, 3, "r_eci_m")
        self.v_eci_mps = vector(self.v_eci_mps, 3, "v_eci_mps")
        positive(float(np.linalg.norm(self.r_eci_m)), "orbital radius")


@dataclass(frozen=True)
class EarthModel:
    mu_m3ps2: float = MU_EARTH_M3PS2
    radius_m: float = R_EARTH_M
    j2: float = J2_EARTH
    rotation_radps: float = EARTH_RATE_RADPS

    def __post_init__(self) -> None:
        positive(self.mu_m3ps2, "mu_m3ps2")
        positive(self.radius_m, "radius_m")
        if not np.all(np.isfinite([self.j2, self.rotation_radps])):
            raise ValueError("Earth coefficients must be finite")


@dataclass(frozen=True)
class ExponentialAtmosphere:
    density_ref_kgpm3: float = 3.0e-12
    altitude_ref_m: float = 400000.0
    scale_height_m: float = 60000.0

    def __post_init__(self) -> None:
        positive(self.density_ref_kgpm3, "density_ref_kgpm3", zero=True)
        positive(self.altitude_ref_m, "altitude_ref_m", zero=True)
        positive(self.scale_height_m, "scale_height_m")

    def density(self, alt_m: float) -> float:
        positive(alt_m, "alt_m", zero=True)
        return float(
            self.density_ref_kgpm3 * np.exp(-(alt_m - self.altitude_ref_m) / self.scale_height_m)
        )


DEFAULT_EARTH = EarthModel()


def gravity_eci_mps2(r_eci_m: Array, earth: EarthModel = DEFAULT_EARTH) -> Array:
    position = vector(r_eci_m, 3, "r_eci_m")
    radius = positive(float(np.linalg.norm(position)), "orbital radius")
    z_fraction = (position[2] / radius) ** 2
    correction = 1.5 * earth.j2 * earth.mu_m3ps2 * earth.radius_m**2 / radius**5
    return np.asarray(
        -earth.mu_m3ps2 * position / radius**3
        + correction
        * position
        * np.array([5 * z_fraction - 1, 5 * z_fraction - 1, 5 * z_fraction - 3]),
        dtype=float,
        )


def drag_force_eci_n(orbit: OrbitState, area_m2: float, cd: float, atmosphere: ExponentialAtmosphere,
                     earth: EarthModel = DEFAULT_EARTH,) -> Array:
    positive(area_m2, "area_m2", zero=True)
    positive(cd, "cd", zero=True)
    density = atmosphere.density(float(np.linalg.norm(orbit.r_eci_m)) - earth.radius_m)
    relative = orbit.v_eci_mps - np.cross([0, 0, earth.rotation_radps], orbit.r_eci_m)
    return -0.5 * density * cd * area_m2 * np.linalg.norm(relative) * relative
