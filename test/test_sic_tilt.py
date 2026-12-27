"""4H-SiC kinematic tilt about [1 -1 0], using three-index directions."""

import unittest
from collections.abc import Iterable, Iterator

import numpy as np
from numpy.testing import assert_allclose

from py4DSTEM.process.diffraction import Crystal


# Table 3.1, https://kyutech.repo.nii.ac.jp/record/5326/files/sei_k_297.pdf
# Lattice constants in Å, with ideal tetrahedral bilayers (unrelaxed).
A, C = 3.084, 10.089
K_MAX = 1.5
SIGMA = 0.01


def tilt_series(angles: Iterable[float]) -> Iterator[tuple[Crystal, np.ndarray]]:
    sites = []
    for i, (x, y) in enumerate([(0, 0), (1 / 3, 2 / 3), (0, 0), (2 / 3, 1 / 3)]):
        sites.extend([[x, y, i / 4], [x, y, i / 4 + 3 / 16]])
    crystal = Crystal(sites, [14, 6] * 4, [A, A, C, 90, 90, 120])
    crystal.setup_diffraction(300e3)
    crystal.calculate_structure_factors(k_max=K_MAX)
    for angle in angles:
        s, c = np.sin(np.radians(angle)), np.cos(np.radians(angle))
        # [110] has length a and [001] has length c. Tilt at uniform
        # angular increments in Cartesian space, not fractional coordinates.
        peaks = crystal.generate_diffraction_pattern(
            zone_axis_lattice=[s / A, s / A, c / C],
            proj_x_lattice=[1, -1, 0],
            sigma_excitation_error=SIGMA,
            tol_intensity=0,
            keep_qz=True,
        )
        yield crystal, peaks.data


def projected(hkl: np.ndarray, angle: float) -> np.ndarray:
    # Dual projections on orthogonal [1 -1 0], [110], [001] at zero tilt.
    h, k, l = hkl
    x, y, z = (h - k) / (np.sqrt(3) * A), (h + k) / A, l / C
    s, c = np.sin(np.radians(angle)), np.cos(np.radians(angle))
    return np.array([x, y * c - z * s, y * s + z * c])


class TestSiCTilt(unittest.TestCase):
    def test_indexed_series(self) -> None:
        angles = range(91)
        series = list(tilt_series(angles))
        self.assertEqual(len(series), len(angles))
        for angle, (crystal, data) in enumerate(series):
            with self.subTest(angle=angle):
                # Predict visibility independently of the orientation code,
                # using the existing structure-factor list and Ewald cutoff.
                q = projected(crystal.hkl, angle)
                k0 = 1 / crystal.wavelength
                radius_sq = np.sum((q - [[0], [0], [k0]]) ** 2, axis=0)
                sg = (k0**2 - radius_sq) / (2 * (k0 - q[2]))
                expected = crystal.hkl[:, np.abs(sg) <= 3 * SIGMA]
                indices = np.array([data[key] for key in "hkl"])
                self.assertCountEqual(map(tuple, indices.T), map(tuple, expected.T))
                self.assertIn((1, -1, 0), set(map(tuple, indices.T)))
                assert_allclose(
                    [data[key] for key in ("qx", "qy", "qz")],
                    projected(indices, angle),
                    atol=1e-12,
                    rtol=0,
                )
