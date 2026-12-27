"""Single-event thermal diffuse scattering with dynamical diffraction on both sides.

Omoto et al., J. Electron Microscopy 51, 67–78 (2002), doi:10.1093/jmicro/51.1.67.
Reciprocal coordinates here are in cycles/Å, not the paper's radians/Å.
"""

from typing import TYPE_CHECKING
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from scipy.special import roots_legendre
from tqdm import tqdm
from emdfile import PointList

from .crystal_bloch import _aperture_pixels, _bloch_couplings, _bloch_modes
from .WK_scattering_factors import compute_WK_factor

if TYPE_CHECKING:
    from .crystal import Crystal


class _EinsteinKernel:
    """Omoto Eq. 38 on distinct transfers d = g - h, avoiding an N⁴ tensor."""

    def __init__(self, crystal: "Crystal", hkl: np.ndarray) -> None:
        self.crystal = crystal
        sigma = getattr(crystal, "_bloch_thermal_sigma", None)
        if sigma is None or not crystal._bloch_method.startswith("WK"):
            raise ValueError(
                "Double-dynamical TDS requires WK structure factors with thermal_sigma"
            )
        d, inverse = np.unique(
            (hkl[:, None] - hkl[None, :]).reshape(-1, 3), axis=0, return_inverse=True
        )
        self.index = inverse.reshape(len(hkl), len(hkl))
        self.transfer = d @ crystal.lat_inv
        self.species = []
        volume = abs(np.linalg.det(crystal.lat_real))
        for Z in np.unique(crystal.numbers):
            mask = crystal.numbers == Z
            rms = sigma[Z] if isinstance(sigma, dict) else sigma
            if not np.isfinite(rms) or rms < 0:
                raise ValueError("thermal_sigma must be nonnegative")
            # p cancels in Q-Q'. Keep the complex phase of every basis site.
            phase = np.exp(-2j * np.pi * (d @ crystal.positions[mask].T))
            phase *= np.sqrt(crystal.occupancy[mask] / volume)
            self.species.append((Z, 2 * np.pi**2 * rms**2, phase))

    def factors(self, p: np.ndarray, tolerance: float) -> np.ndarray:
        """Pivoted Cholesky T ≈ L L†, stopping at a relative diagonal residual."""
        q = self.transfer + p
        length = np.linalg.norm(q, axis=1)
        diagonal = np.zeros(len(q))
        terms = []
        for Z, w, phase in self.species:
            # Omoto Eqs. 35, 38: bare elastic f, with W(Q) = B |q|²/4.
            # WK returns the relativistic factor in U units (f / π).
            f = (
                np.pi
                * compute_WK_factor(
                    length,
                    Z,
                    self.crystal.accel_voltage,
                    thermal_sigma=0.0,
                    include_core=False,
                    include_phonon=False,
                ).real
            )
            dw = np.exp(-w * length**2)
            diagonal += f**2 * (1 - dw**2) * np.sum(abs(phase) ** 2, axis=1)
            terms.append((w, f, dw, phase))

        cutoff = tolerance * diagonal.max()
        columns = []
        while diagonal.max() > cutoff and len(columns) < len(q):
            j = diagonal.argmax()
            distance2 = np.sum((q - q[j]) ** 2, axis=1)
            column = np.zeros(len(q), complex)
            for w, f, dw, phase in terms:
                pair = np.exp(-w * distance2) - dw * dw[j]
                column += f * f[j] * pair * (phase @ phase[j].conj())
            for prev in columns:
                column -= prev * prev[j].conj()
            column /= np.sqrt(diagonal[j])
            columns.append(column)
            diagonal -= abs(column) ** 2
            diagonal[j] = 0
        return np.asarray(columns).reshape(-1, len(q))


def _propagation(gamma: np.ndarray, z: np.ndarray) -> np.ndarray:
    # Omoto Eqs. 18, 21a: our Bloch eigenvalues are in cycles/Å.
    return np.exp(2j * np.pi * gamma[:, None] * z)


class _Omoto:
    """Precompute the incident wave once for all detector directions."""

    def __init__(
        self,
        crystal: "Crystal",
        beams: PointList,
        frame: np.ndarray,
        thickness: np.ndarray,
        depth_steps: int,
        tolerance: float,
        incident_tilt: np.ndarray,
    ) -> None:
        if not 0 < tolerance < 1 or depth_steps < 1:
            raise ValueError("Require 0 < tds_tolerance < 1 and positive depth_steps")
        hkl = np.column_stack([beams.data[k] for k in "hkl"])
        origin = np.flatnonzero((hkl == 0).all(axis=1))
        if len(origin) != 1:
            raise ValueError("The beam set must include exactly one direct beam (000)")
        direct = origin.item()
        self.g = hkl @ crystal.lat_inv
        if not np.allclose(self.g @ frame[:, 2], 0, atol=1e-7):
            raise ValueError(
                "Use only zero-order Laue zone beams and specify tilt via incident_tilt"
            )
        self.qxy = self.g @ frame[:, :2]
        self.kernel = _EinsteinKernel(crystal, hkl)
        self.matrix = _bloch_couplings(crystal, hkl, None)
        self.k = 1 / crystal.wavelength
        self.tolerance = tolerance
        self.thickness = thickness
        self.frame = frame
        self.direct = direct
        self.absorption = crystal.Ug_dict[0, 0, 0].imag
        # Omoto Eq. 39 is the integral over event depth x in [0,t]. Integrate
        # numerically instead of forming four Bloch indices and divided differences.
        nodes, self.weights = roots_legendre(depth_steps)
        self.z = (thickness[:, None] * (nodes + 1) / 2).ravel()
        self.remaining = np.repeat(thickness, depth_steps) - self.z
        self.set_incidence(incident_tilt)

    def set_incidence(self, incident_tilt: np.ndarray) -> None:
        """Update the plane wave without rebuilding the coupling or TDS kernel."""
        # Omoto Eqs. 9–10, 21a. The incident wave points along -z; positive
        # tilt moves its tail along detector x,y. We retain the full complex
        # eigensystem rather than perturbing elastic eigenvalues to first order.
        tail = self.k * self.frame[:, 2] + self.frame[:, :2] @ incident_tilt
        self.diagonal = (
            2 * (self.g @ tail) - np.sum(self.g**2, axis=1) + 1j * self.absorption
        )
        np.fill_diagonal(self.matrix, self.diagonal)
        C, inv, gamma = _bloch_modes(self.matrix, 2 * self.k)
        self.elastic = (
            abs(C @ (inv[:, self.direct, None] * _propagation(gamma, self.thickness)))
            ** 2
        )
        self.incoming = C @ (inv[:, self.direct, None] * _propagation(gamma, self.z))

    def intensity(self, p: np.ndarray, indices: np.ndarray) -> np.ndarray:
        """Differential intensity per steradian at p + G for selected G."""
        np.fill_diagonal(self.matrix, self.diagonal - 2 * (self.g @ p))
        out, out_inv, out_gamma = _bloch_modes(self.matrix, 2 * self.k)
        propagation = _propagation(out_gamma, self.remaining)
        detector = out[indices]
        intensity = np.zeros((len(indices), len(self.remaining)))
        for factor in self.kernel.factors(p, self.tolerance):
            # Omoto Eq. 40: sum over h coherently before the event and over
            # g afterwards. Independent columns of Eq. 38 add in intensity.
            source = factor[self.kernel.index] @ self.incoming
            amplitude = detector @ (propagation * (out_inv @ source))
            intensity += abs(amplitude) ** 2
        integrated = (
            intensity.reshape(len(indices), len(self.thickness), -1) @ self.weights
        )
        return integrated.T * (self.thickness[:, None] / 2)


def double_dynamical(
    crystal: "Crystal",
    beams: PointList,
    frame: np.ndarray,
    thickness: np.ndarray,
    n: int,
    pixel: float,
    depth_steps: int,
    tolerance: float,
    progress_bar: bool,
    include_spots: bool,
    incident_tilt: np.ndarray,
    alpha_mrad: float,
    tds_stride: int,
) -> np.ndarray:
    """Average Omoto Eqs. 38–40 over incident plane waves (cf. Fig. 7)."""
    if include_spots and getattr(crystal, "_bloch_method", None) not in (
        "WK-P",
        "WK-CP",
    ):
        raise ValueError("Mixed TDS requires phonon absorption (WK-P or WK-CP)")
    if (
        not isinstance(tds_stride, (int, np.integer))
        or tds_stride < 1
        or (tds_stride > 1 and (n % 2 == 0 or n % tds_stride))
    ):
        raise ValueError(
            "tds_stride must be 1 or a positive divisor of an odd detector size"
        )
    size = n // tds_stride
    pitch = pixel * tds_stride
    _, rays = _aperture_pixels(alpha_mrad, crystal.wavelength, pitch)
    model = _Omoto(
        crystal,
        beams,
        frame,
        thickness,
        depth_steps,
        tolerance,
        incident_tilt - rays[0] * pitch,
    )
    tree = cKDTree(model.qxy)
    axis = (np.arange(size) - size // 2) * pitch
    pixels = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    image = np.zeros((len(thickness), size, size))
    # Omoto Fig. 7 averages selected incidences. Here every sampled pupil
    # point contributes the same fraction of the total incident dose.
    for i, ray in enumerate(tqdm(rays, disable=not progress_bar or len(rays) == 1)):
        # A positive detector displacement moves the wavevector tail in
        # the opposite direction. Evaluate the entire detector for each ray
        # so diffuse intensity can enter as well as leave at the edges.
        if i:
            model.set_incidence(incident_tilt - ray * pitch)
        _add_diffuse(
            image,
            model,
            tree,
            pixels - ray * pitch,
            pitch,
            progress_bar and len(rays) == 1,
        )
        if include_spots and tds_stride == 1:
            _add_spots(image, model.qxy / pixel + ray, model.elastic.T)
    image /= len(rays)
    if tds_stride > 1:
        # Align the central pixels. With nearest edge extension, each coarse
        # sample contributes stride² total weight, including at the boundary.
        coords = (np.arange(n) - n // 2) / tds_stride + size // 2
        grid = np.meshgrid(coords, coords, indexing="ij")
        image = (
            np.stack(
                [
                    map_coordinates(plane, grid, order=1, mode="nearest")
                    for plane in image
                ]
            )
            / tds_stride**2
        )
        if include_spots:
            _, fine_rays = _aperture_pixels(alpha_mrad, crystal.wavelength, pixel)
            for ray in tqdm(fine_rays, disable=not progress_bar):
                model.set_incidence(incident_tilt - ray * pixel)
                _add_spots(
                    image, model.qxy / pixel + ray, model.elastic.T / len(fine_rays)
                )
    return image


def _add_diffuse(
    image: np.ndarray,
    model: _Omoto,
    tree: cKDTree,
    pixels: np.ndarray,
    pixel: float,
    progress_bar: bool,
) -> None:
    # Omoto Eq. 29: detector position p+G. Fold onto the nearest included
    # reciprocal point; commensurate pixels share one outgoing eigensystem.
    indices = tree.query(pixels)[1]
    offsets, group = np.unique(
        np.round(pixels - model.qxy[indices], 12), axis=0, return_inverse=True
    )
    order = np.argsort(group.ravel())
    groups = np.split(order, np.cumsum(np.bincount(group.ravel()))[:-1])
    result = image.reshape(len(image), -1)
    for i in tqdm(range(len(offsets)), disable=not progress_bar):
        loc = groups[i]
        p = model.frame[:, :2] @ offsets[i]
        # Eq. 39 gives dI/dΩ. Integrate over one small-angle detector pixel.
        result[:, loc] += model.intensity(p, indices[loc]) * (pixel / model.k) ** 2


def _add_spots(
    image: np.ndarray, positions: np.ndarray, intensities: np.ndarray
) -> None:
    """Deposit elastic intensities with bilinear weights, clipping at the detector."""
    n = image.shape[-1]
    points = positions + n // 2
    base = np.floor(points).astype(int)
    for shift in ((0, 0), (1, 0), (0, 1), (1, 1)):
        ij = base + shift
        weights = np.prod(1 - abs(points - ij), axis=1)
        valid = ((ij >= 0) & (ij < n)).all(axis=1)
        for plane, values in zip(image, intensities):
            np.add.at(plane, tuple(ij[valid].T), (values * weights)[valid])
