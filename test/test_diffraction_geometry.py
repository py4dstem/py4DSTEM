"""Independent crystallographic references for diffraction and orientation matching."""

import unittest

import matplotlib.pyplot as plt
import numpy as np
from emdfile import PointList
from numpy.testing import assert_allclose

from py4DSTEM.process.diffraction import Crystal


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


# Direct basis vectors as rows, deliberately oblique in all three planes.
CELL = np.array([[3.1, 0, 0], [-0.8, 4.2, 0], [0.6, 1.1, 5.3]])


def crystal(cell: np.ndarray = CELL) -> Crystal:
    c = Crystal([[0, 0, 0]], 14, cell)
    c.setup_diffraction(300e3)
    c.calculate_structure_factors(k_max=1.05)
    return c


def reference() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # De Graef §1.8, b^T = a^-1. Compute b independently by cyclic products.
    a = CELL.T
    b = np.column_stack(
        [np.cross(a[:, i - 2], a[:, i - 1]) for i in range(3)]
    ) / np.linalg.det(a)
    z = unit(a @ [0, 1, 1])
    x = unit(b[:, 0])
    return a, b, np.column_stack((x, np.cross(z, x), z))


def spot(data: np.ndarray, hkl: list[int]) -> np.ndarray:
    (row,) = data[np.all(np.column_stack([data[k] for k in "hkl"]) == hkl, axis=1)]
    return np.array([row["qx"], row["qy"]])


class TestGeometry(unittest.TestCase):
    def test_structure_matrices(self) -> None:
        c = crystal()
        a, b, frame = reference()
        assert_allclose(c.lat_real.T, a)
        assert_allclose(c.lat_inv.T, b, atol=1e-14)
        u = np.array([0, 1, 1])
        h = np.array([1, -1, 1])
        assert_allclose(c.lattice_to_cartesian(u), unit(a @ u))
        assert_allclose(c.cartesian_to_lattice(a @ u), unit(u), atol=1e-14)
        assert_allclose(c.miller_to_cartesian(h), unit(b @ h))
        assert_allclose(c.cartesian_to_miller(b @ h), unit(h))
        assert_allclose(np.dot(a @ u, b @ h), 0, atol=1e-14)
        assert_allclose(
            c.parse_orientation(zone_axis_lattice=u, proj_x_cartesian=b[:, 0]),
            frame,
            atol=1e-14,
        )

    def test_inclined_hexagonal_zone(self) -> None:
        # Edington, Appendix 4, Fig. A4.4(d), [−1 2 −1 3].
        # Use the specified c/a, since the printed angle is approximate.
        c = Crystal(
            [[0, 0, 0], [2 / 3, 1 / 3, 0.5]], [12, 12], [3, 3, 3 * 1.633, 90, 90, 120]
        )
        c.setup_diffraction(300e3)
        c.calculate_structure_factors(k_max=1)
        data = c.generate_diffraction_pattern(
            zone_axis_lattice=[-1, 2, -1, 3], proj_x_lattice=[2, 1, 0]
        ).data
        A = spot(data, [1, 0, 0])
        B = spot(data, [1, -1, 1])
        assert_allclose(A, [2 / (3 * np.sqrt(3)), 0], atol=1e-12)
        assert_allclose(B, [A[0] / 2, -np.hypot(1 / 3, 1 / 4.899)], atol=1e-12)
        self.assertAlmostEqual(
            np.degrees(np.arccos(unit(A) @ unit(B))), 63.97, delta=0.2
        )

    def test_acom_independent_zone(self) -> None:
        c = crystal()
        _, b, frame = reference()
        z = frame[:, 2]
        # All zero-order reflections obey k + l = 0. No simulated peaks
        # or library orientations are used to construct the observation.
        rows = []
        for h in range(-4, 5):
            for k in range(-5, 6):
                q = frame.T @ b @ [h, k, -k]
                if 0 < np.linalg.norm(q) <= 1.05:
                    rows.append((q[0], q[1], 1.0))
        peaks = PointList(
            np.array(rows, dtype=[("qx", float), ("qy", float), ("intensity", float)])
        )
        c.orientation_plan(
            zone_axis_range=np.array([z, [0, 0, 1], [1, 0, 1]]),
            angle_step_zone_axis=5,
            angle_step_in_plane=1,
            sigma_excitation_error=0.01,
            corr_kernel_size=0.04,
            progress_bar=False,
        )
        match = c.match_single_pattern(peaks, inversion_symmetry=False)
        R = match.matrix[0]
        assert_allclose(R[:, 2], z, atol=1e-7)
        # Friedel pairs permit a 180 degree in-plane ambiguity.
        sign = np.sign(R[:, 0] @ frame[:, 0])
        assert_allclose(R[:, :2], sign * frame[:, :2], atol=0.015)
        data = c.generate_diffraction_pattern(orientation=match, tol_intensity=0).data
        for hkl in ([1, 0, 0], [1, -1, 1], [0, 2, -2]):
            assert_allclose(spot(data, hkl), (R.T @ b @ hkl)[:2], atol=1e-12)

    def test_two_beam_frame(self) -> None:
        from py4DSTEM.process.diffraction.crystal_bloch import _detector_frame

        c = crystal()
        _, b, frame = reference()
        x, y, z = frame.T
        q = np.linalg.norm(b[:, 0]) / np.sqrt(2)
        beams = PointList(
            np.array(
                [(0, 0, 0, 0, 0), (1, 0, 0, q, q)],
                dtype=[
                    ("h", int),
                    ("k", int),
                    ("l", int),
                    ("qx", float),
                    ("qy", float),
                ],
            )
        )
        expected = np.column_stack((unit(x - y), unit(x + y), z))
        assert_allclose(
            _detector_frame(c, beams, None, None, [0, 1, 1]), expected, atol=1e-14
        )

    def test_kikuchi_and_cbed(self) -> None:
        c = crystal()
        c.calculate_dynamical_structure_factors(
            200e3, method="Lobato-absorptive", k_max=1.2
        )
        _, b, frame = reference()
        z = frame[:, 2]
        beams = c.generate_diffraction_pattern(
            zone_axis_cartesian=z, proj_x_cartesian=b[:, 0], k_max=0.55, tol_intensity=0
        )
        args = dict(
            beams=beams,
            thickness=[10, 30],
            pixel_size_inv_A=0.04,
            zone_axis_cartesian=z,
            progress_bar=False,
        )
        pattern = c.generate_Kikuchi(**args, DP_size_pixels=3)
        self.assertEqual(pattern.shape, (2, 3, 3))
        self.assertTrue(np.isfinite(pattern).all())
        self.assertGreater(np.ptp(pattern[0]), 0)
        cbed = c.generate_CBED(**args, alpha_mrad=2, DP_size_inv_A=0.8)
        self.assertEqual(len(cbed), 2)
        self.assertTrue(np.isfinite(cbed).all())
        # Compare an asymmetric off-axis ray with a standalone Bloch solution.
        # This also tests angular pitch for a non-integral aperture radius.
        direction = z - 0.04 * c.wavelength * frame[:, 0]
        S, psi = c.generate_dynamical_diffraction_pattern(
            beams,
            thickness=[10, 30],
            zone_axis_cartesian=direction,
            foil_normal_cartesian=z,
            return_Smatrix=True,
        )
        direct = [abs(psi @ matrix @ psi) ** 2 for matrix in S]
        assert_allclose([dp[21, 20] for dp in cbed], direct, rtol=1e-6)
        absorption = [1 - np.linalg.norm(matrix @ psi) ** 2 for matrix in S]
        assert_allclose(pattern[:, 2, 1], absorption, rtol=1e-6)
        mapping = c.generate_Kikuchi_map(
            [10, 30],
            zone_axis_range=np.array([z, [0, 0, 1], [1, 0, 1]]),
            angle_step_zone_axis=20,
            k_max=0.55,
            sigma_excitation_error=0.01,
            progress_bar=False,
        )
        assert_allclose(c.orientation_vecs[0], z, atol=1e-12)
        assert_allclose(mapping[:, 0], pattern[:, 1, 1], rtol=1e-5)

    def test_kikuchi_zone_labels(self) -> None:
        c = crystal(4.0)
        c.calculate_dynamical_structure_factors(
            200e3, method="Lobato-absorptive", k_max=1.2
        )
        args = dict(
            thickness=100,
            zone_axis_range=np.array([[0, 1, 1], [1, 1, 1]]),
            angle_step_zone_axis=15,
            k_max=0.55,
            progress_bar=False,
        )
        figures = plt.get_fignums()
        values = c.generate_Kikuchi_map(**args)
        self.assertEqual(plt.get_fignums(), figures)
        annotated, fig, ax = c.generate_Kikuchi_map(
            **args, annotate=True, max_order=1, returnfig=True
        )
        self.addCleanup(plt.close, fig)
        self.assertIs(ax.figure, fig)
        assert_allclose(annotated, values)
        self.assertCountEqual(
            [s.get_text() for s in ax.texts], ["$[001]$", "$[011]$", "$[111]$"]
        )
        ax.clear()
        c.plot_Kikuchi_map(values, ax=ax, annotate=True, max_order=2)
        # Include primitive edge directions even between sampled orientations.
        self.assertCountEqual(
            [s.get_text() for s in ax.texts],
            [f"$[{s}]$" for s in ("001", "011", "111", "012", "112", "122")],
        )
        with self.assertRaisesRegex(ValueError, "max_order"):
            c.generate_Kikuchi_map(**args, annotate=True, max_order=0)

        series, fig, axes = c.generate_Kikuchi_map(
            **dict(args, thickness=[100, 200]), returnfig=True
        )
        self.addCleanup(plt.close, fig)
        self.assertEqual(axes.shape, (2,))
        assert_allclose(series[0], values[0])
        for axis, row in zip(axes, series):
            self.assertIs(axis.figure, fig)
            assert_allclose(axis.collections[0].get_array(), row)

    def test_hexagonal_zone_labels(self) -> None:
        c = crystal([3.2, 3.2, 5.2, 90, 90, 120])
        c.orientation_vecs = np.array([[0, 0, 1], [1, 0, 0], [np.sqrt(3) / 2, 0.5, 0]])
        ax = c.plot_Kikuchi_map(np.arange(3), annotate=True, max_order=2)
        self.addCleanup(plt.close, ax.figure)
        # These three labels must lie on the projected corners themselves.
        corner_labels = [
            "$[0001]$",
            r"$[2\overline{1}\overline{1}0]$",
            r"$[10\overline{1}0]$",
        ]
        xy = {s.get_text(): s.xy for s in ax.texts}
        corners = ax.collections[0].get_paths()[0].vertices[:3]
        for key in corner_labels:
            self.assertLess(np.linalg.norm(corners - xy[key], axis=1).min(), 1e-12)

    def test_kikuchi_origin_invariance(self) -> None:
        # Same HCP Mg crystal with the origin at an atom or an inversion center.
        sites = np.array([[0, 0, 0], [2 / 3, 1 / 3, 0.5]])
        maps = []
        for shift in (0, sites[1] / 2):
            c = Crystal(
                (sites - shift) % 1, [12, 12], [3.209, 3.209, 5.211, 90, 90, 120]
            )
            c.calculate_dynamical_structure_factors(
                100e3, method="Lobato-absorptive", k_max=2.2
            )
            maps.append(
                c.generate_Kikuchi_map(
                    [0, 500],
                    zone_axis_range=np.array([[1.0, 0, 0], [np.sqrt(3) / 2, 0.5, 0]]),
                    angle_step_zone_axis=10,
                    k_max=1.1,
                    sigma_excitation_error=0.02,
                    progress_bar=False,
                )
            )
        assert_allclose(maps[0], maps[1], atol=1e-10, rtol=0)
        assert_allclose(maps[0][0], 0, atol=1e-12)
        self.assertGreater(np.ptp(maps[0][1]), 0.01)

    def test_magnesium_kikuchi_band(self) -> None:
        """Scan normal to the (1 0 -1) band, away from major zone axes."""
        from py4DSTEM.process.diffraction.crystal_bloch import _kikuchi_absorption

        a, c = 3.209, 5.211
        mg = Crystal([[0, 0, 0], [2 / 3, 1 / 3, 0.5]], [12, 12], [a, a, c, 90, 90, 120])
        mg.calculate_dynamical_structure_factors(
            100e3, method="WK-CP", thermal_sigma=0.07, k_max=3.4
        )
        g = np.array([1 / a, 1 / (np.sqrt(3) * a), -1 / c])
        bragg = np.degrees(np.arcsin(mg.wavelength * np.linalg.norm(g) / 2))
        offsets = np.arange(-70, 71) * 0.01
        scans = []
        for phi in np.radians([12, 15, 20]):
            center = np.array([np.cos(phi), np.sin(phi), 0.0])
            center[2] = -(center @ g) / g[2]
            values = []
            for angle in np.radians(offsets):
                z = unit(center) * np.cos(angle) + unit(g) * np.sin(angle)
                beams = mg.generate_diffraction_pattern(
                    zone_axis_cartesian=z, sigma_excitation_error=0.014, k_max=1.7
                )
                values.append(_kikuchi_absorption(mg, beams, [500], z, z)[0])
            scans.append(values)
        # Allow for finite-thickness fringes and other bands crossing a scan.
        # Compare steepest outward drops, not intensity maxima, with Bragg edges.
        for sign in (-1, 1):
            mask = offsets * sign > 0.2
            slopes = -sign * np.gradient(scans, axis=1)[:, mask]
            edges = offsets[mask][slopes.argmax(axis=1)]
            self.assertAlmostEqual(np.median(edges), sign * bragg, delta=0.05)
        # At 0.01 degree spacing, isolated phase jumps dominate second differences.
        self.assertLess(np.percentile(abs(np.diff(scans, n=2, axis=1)), 99), 0.003)
