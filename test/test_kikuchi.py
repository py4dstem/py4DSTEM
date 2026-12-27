"""Numerical checks against Omoto et al., doi:10.1093/jmicro/51.1.67."""

import unittest

import numpy as np
from emdfile import PointList
from numpy.testing import assert_allclose

from py4DSTEM.process.diffraction import Crystal
from py4DSTEM.process.diffraction.WK_scattering_factors import compute_WK_factor


class TestKikuchi(unittest.TestCase):
    def setUp(self) -> None:
        self.sites = np.array([[0, 0, 0], [0.31, 0.23, 0.13]])
        self.sigma = {12: 0.065, 8: 0.074}
        self.crystal = self.make_crystal(self.sites)
        self.beams = PointList(
            np.array(
                [(1, 0, 0, 0.25, 0.0, 0.0), (0, 0, 0, 0.0, 0.0, 0.0)],
                dtype=[
                    ("h", int),
                    ("k", int),
                    ("l", int),
                    ("qx", float),
                    ("qy", float),
                    ("intensity", float),
                ],
            )
        )
        self.options = dict(
            beams=self.beams,
            zone_axis_lattice=[0, 0, 1],
            pixel_size_inv_A=0.05,
            DP_size_pixels=13,
            progress_bar=False,
            dtype=np.float64,
        )

    def make_crystal(self, sites: np.ndarray) -> Crystal:
        c = Crystal(sites, [12, 8], 4.0)
        c.calculate_dynamical_structure_factors(
            100e3, method="WK-P", thermal_sigma=self.sigma, k_max=1
        )
        return c

    def test_equation_39(self) -> None:
        """Independent, dense two-beam sum with analytical depth integration."""
        c = self.crystal
        k = 1 / c.wavelength
        G = np.array([0.25, 0.0])
        p = 0.05
        t = 700.0
        # Omoto Eq. 38, transfers along x. Keep the site phase complex.
        q = (p + G[:, None] - G[None, :]).ravel()
        dq = q[:, None] - q[None, :]
        T = np.zeros((4, 4), complex)
        for Z, site in zip([12, 8], self.sites):
            f = np.pi * compute_WK_factor(abs(q), Z, 100e3, 0, False, False).real
            w = 2 * np.pi**2 * self.sigma[Z] ** 2
            dw = np.exp(-w * q**2)
            T += (
                np.outer(f, f)
                * np.exp(-2j * np.pi * 4 * site[0] * dq)
                * (np.exp(-w * dq**2) - np.outer(dw, dw))
                / 64
            )

        def modes(offset: float) -> tuple[np.ndarray, np.ndarray]:
            # Omoto Eqs. 9, 10 and 21a for the two reciprocal points.
            U = c.Ug_dict
            D = 1j * U[0, 0, 0].imag
            return np.linalg.eig(
                np.array(
                    [[D - 0.25**2 - 2 * 0.25 * offset, U[-1, 0, 0]], [U[1, 0, 0], D]]
                )
                * np.pi
                * 1j
                / k
            )

        a, A = modes(0)
        b, B = modes(p)
        expected = 0j
        # Eq. 40 in the full basis. Eq. 39 integrates each exponential pair.
        for l, m, ll, mm in np.ndindex(2, 2, 2, 2):
            left = np.outer(
                B[0, l] * np.linalg.inv(B)[l], A[:, m] * np.linalg.inv(A)[m, 1]
            )
            right = np.outer(
                B[0, ll] * np.linalg.inv(B)[ll], A[:, mm] * np.linalg.inv(A)[mm, 1]
            )
            u = a[m] + a[mm].conj()
            v = b[l] + b[ll].conj()
            depth = (
                (np.exp(u * t) - np.exp(v * t)) / (u - v)
                if u != v
                else t * np.exp(t * u)
            )
            expected += depth * (left.ravel() @ T @ right.conj().ravel())
        result = c.generate_Kikuchi(
            **self.options, thickness=t, method="double-dynamical", tds_tolerance=1e-12
        )
        assert_allclose(result[12, 6], expected * (0.05 / k) ** 2, rtol=1e-9)

    def test_mixed_pattern(self) -> None:
        args = dict(**self.options, method="double-dynamical", thickness=[0, 300])
        diffuse = self.crystal.generate_Kikuchi(**args)
        mixed = self.crystal.generate_Kikuchi(**args, include_spots=True)
        self.assertEqual(mixed.shape, (2, 13, 13))
        assert_allclose(diffuse[0], 0)
        assert_allclose(mixed[0].sum(), 1)
        assert_allclose(mixed[0, 6, 6], 1)
        self.assertGreater((mixed - diffuse)[1, 11, 6], 0)
        assert_allclose(mixed[:, :, 7:], diffuse[:, :, 7:])
        other = self.make_crystal((self.sites + 0.19) % 1)
        assert_allclose(
            other.generate_Kikuchi(**args, include_spots=True), mixed, atol=1e-12
        )
        tilted = other.generate_Kikuchi(**args, incident_tilt=(0.125, 0))
        self.assertGreater(np.max(abs(tilted - diffuse)), 1e-10)

    def test_default_method(self) -> None:
        args = dict(self.options, DP_size_pixels=3, thickness=300)
        result = self.crystal.generate_Kikuchi(**args)
        assert_allclose(
            self.crystal.generate_Kikuchi(**args, method="single-dynamical"), result
        )
        with self.assertRaises(ValueError):
            self.crystal.generate_Kikuchi(**args, method="invalid")

    def test_thin_limit(self) -> None:
        # Omoto Eq. 41: I/t -> T(Q,Q) per steradian, independent of the
        # dynamical coupling. The x pixel here belongs to the 100 disk.
        q = 0.30
        t = 1e-6
        expected = 0.0
        for Z, sigma in self.sigma.items():
            f = (
                np.pi
                * compute_WK_factor(np.array([q]), Z, 100e3, 0.0, False, False)[0].real
            )
            expected += f**2 * (1 - np.exp(-((2 * np.pi * sigma * q) ** 2))) / 64
        intensity = self.crystal.generate_Kikuchi(
            **self.options, thickness=t, method="double-dynamical", tds_tolerance=1e-12
        )
        assert_allclose(
            intensity[12, 6] / (t * (0.05 * self.crystal.wavelength) ** 2),
            expected,
            rtol=1e-6,
        )

    def test_wk_elastic_factor(self) -> None:
        # Omoto Eq. 38 samples the continuous atomic factor between Bragg
        # reflections. A missing WK interval would cause abrupt downward steps.
        from py4DSTEM.process.diffraction.WK_scattering_factors import (
            WK_A_param,
            WK_B_param,
        )

        q = np.linspace(0.01, 4, 200)
        for Z in self.sigma:
            f = compute_WK_factor(q, Z, 100e3, 0.0, False, False).real
            s2 = (q / 2) ** 2
            exact = sum(
                A * (-np.expm1(-B * s2)) / s2
                for A, B in zip(WK_A_param[Z - 1], WK_B_param[Z - 1])
            )
            # Allow for the WK expansion at B*s² < 0.1.
            assert_allclose(f / f[0], exact / exact[0], rtol=0.002)

    def test_convergent_dose(self) -> None:
        """A 9-ray pupil carries one incident electron, including at zero thickness."""
        args = dict(
            self.options,
            DP_size_pixels=7,
            thickness=[0, 100],
            method="double-dynamical",
            depth_steps=8,
        )
        alpha = 2 * self.crystal.wavelength * 0.05 * 1000
        mixed = self.crystal.generate_Kikuchi(
            **args, alpha_mrad=alpha, include_spots=True
        )
        expected = np.zeros_like(mixed)
        # Independently render a larger image at each tilt, then translate
        # and crop. This includes diffuse flux that enters at detector edges.
        for x, y in np.ndindex(3, 3):
            ray = np.array([x - 1, y - 1])
            plane = self.crystal.generate_Kikuchi(
                **dict(args, DP_size_pixels=9),
                include_spots=True,
                incident_tilt=-0.05 * ray
            )
            expected += plane[:, 2 - x : 9 - x, 2 - y : 9 - y] / 9
        assert_allclose(mixed, expected, atol=1e-13)
        assert_allclose(mixed[0, 2:5, 2:5], 1 / 9, atol=1e-13)
        assert_allclose(mixed[0].sum(), 1, atol=1e-13)
        self.assertLess(mixed[1].sum(), 1)
        # Clip the pupil to one pixel. Do not renormalize the surviving ray.
        cropped = self.crystal.generate_Kikuchi(
            **dict(args, DP_size_pixels=1), alpha_mrad=alpha, include_spots=True
        )
        assert_allclose(cropped[0, 0, 0], 1 / 9, atol=1e-13)

    def test_mixed_requires_phonon_loss(self) -> None:
        self.crystal.calculate_dynamical_structure_factors(
            100e3,
            method="WK",
            thermal_sigma=self.sigma,
            k_max=1,
            recompute_kinematic_structure_factors=False,
        )
        with self.assertRaisesRegex(ValueError, "phonon absorption"):
            self.crystal.generate_Kikuchi(
                **self.options,
                thickness=100,
                method="double-dynamical",
                include_spots=True
            )

    def test_phonon_flux_thin_limit(self) -> None:
        # Omoto Eqs. 38, 41 and 45a: the single-event cross section integrated
        # over transverse momentum equals the normal absorption coefficient.
        from scipy.integrate import trapezoid

        c = self.crystal
        q = np.linspace(0, 100, 20001)
        tds = np.zeros_like(q)
        for Z, sigma in self.sigma.items():
            f = np.pi * compute_WK_factor(q, Z, c.accel_voltage, 0, False, False).real
            tds += (
                f**2
                * (-np.expm1(-((2 * np.pi * sigma * q) ** 2)))
                / abs(np.linalg.det(c.lat_real))
            )
        mu = 2 * np.pi * c.wavelength * c.Ug_dict[0, 0, 0].imag
        # Integrate in the model's paraxial plane. Allow for the omitted tail.
        assert_allclose(
            2 * np.pi * c.wavelength**2 * trapezoid(q * tds, q), mu, rtol=0.001
        )

    def test_cbed_overlapping_pixels(self) -> None:
        """Coarse binning must not discard colliding elastic intensities."""
        args = dict(beams=self.beams, thickness=150, zone_axis_lattice=[0, 0, 1])
        standalone = self.crystal.generate_dynamical_diffraction_pattern(**args)
        # Both 000 and 100 round to the central pixel on this coarse grid.
        image = self.crystal.generate_CBED(
            **args,
            alpha_mrad=1,
            pixel_size_inv_A=1,
            DP_size_inv_A=3,
            dtype=np.float64,
            progress_bar=False
        )
        assert_allclose(image[3, 3], standalone.data["intensity"].sum(), rtol=1e-12)

    def test_convergent_elastic_vs_cbed(self) -> None:
        """The elastic component should approach CBED at small inclinations."""
        args = dict(
            self.options,
            thickness=[0, 100],
            alpha_mrad=2 * self.crystal.wavelength * 0.05 * 1000,
        )
        # Pixel-aligned reflections avoid differences between bilinear and
        # nearest-pixel deposition. The standalone CBED sums unit-dose rays.
        n = args.pop("DP_size_pixels")
        cbed = self.crystal.generate_CBED(**args, DP_size_inv_A=n * 0.05 / 2)
        args.update(DP_size_pixels=n, method="double-dynamical", depth_steps=8)
        diffuse = self.crystal.generate_Kikuchi(**args)
        combined = self.crystal.generate_Kikuchi(**args, include_spots=True)
        # Omoto Eq. 9 uses a paraxial diagonal, whereas the standalone solver
        # uses the geometrical excitation error along the foil normal.
        assert_allclose(combined - diffuse, np.array(cbed) / 9, atol=1e-5, rtol=0)

    def test_conservation_without_thermal_motion(self) -> None:
        # Without phonon scattering, the only exit channel is elastic. All
        # beams (including their full disks) fit on this detector.
        self.crystal.calculate_dynamical_structure_factors(
            100e3,
            method="WK-P",
            thermal_sigma=0.0,
            k_max=1,
            recompute_kinematic_structure_factors=False,
        )
        for alpha in (0, 2 * self.crystal.wavelength * 0.05 * 1000):
            mixed = self.crystal.generate_Kikuchi(
                **self.options,
                method="double-dynamical",
                thickness=[0, 300, 700],
                include_spots=True,
                alpha_mrad=alpha
            )
            assert_allclose(mixed.sum(axis=(1, 2)), 1.0, atol=1e-12, rtol=0.0)

    def test_fine_disk_shape_and_dose(self) -> None:
        # Resolve the elastic pupil independently of the coarse TDS grid.
        alpha = 3.2 * 0.05 * self.crystal.wavelength * 1000
        args = dict(
            self.options,
            method="double-dynamical",
            alpha_mrad=alpha,
            thickness=[0, 100],
            DP_size_pixels=15,
            depth_steps=8,
            tds_stride=3,
        )
        fine = self.crystal.generate_Kikuchi(**args, include_spots=True)
        x, y = np.mgrid[-7:8, -7:8]
        pupil = x * x + y * y < 3.2**2
        assert_allclose(fine[0], pupil / pupil.sum(), atol=1e-13)
        tds = self.crystal.generate_Kikuchi(**args)
        coarse = self.crystal.generate_Kikuchi(
            **dict(args, tds_stride=1, DP_size_pixels=5, pixel_size_inv_A=0.15)
        )
        assert_allclose(tds.sum(axis=(1, 2)), coarse.sum(axis=(1, 2)), atol=1e-13)
        with self.assertRaisesRegex(ValueError, "tds_stride"):
            self.crystal.generate_Kikuchi(**dict(args, tds_stride=2))
