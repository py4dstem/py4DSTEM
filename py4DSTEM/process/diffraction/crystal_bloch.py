import warnings
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy.lib.recfunctions as rfn
from scipy import linalg
from numpy.typing import ArrayLike, DTypeLike
from typing import Literal, TYPE_CHECKING, Union, Optional, Dict, Tuple, List
from time import time
from tqdm import tqdm
from dataclasses import dataclass

from emdfile import PointList
from py4DSTEM.process.utils import electron_wavelength_angstrom, single_atom_scatter
from py4DSTEM.process.diffraction.WK_scattering_factors import compute_WK_factor


if TYPE_CHECKING:
    from .crystal import Crystal


@dataclass
class DynamicalMatrixCache:
    has_valid_cache: bool = False
    cached_U_gmh: np.array = None


def calculate_dynamical_structure_factors(
    self,
    accelerating_voltage: float,
    method: str = "WK-CP",
    k_max: float = 2.0,
    thermal_sigma: Optional[Union[float, dict]] = None,
    tol_structure_factor: float = 0.0,
    recompute_kinematic_structure_factors=True,
    g_vec_precision=None,
):
    """
    Calculate and store the relativistic corrected structure factors used for Bloch computations
    in a dictionary for faster lookup.

    Args:
        accelerating_voltage (float):   accelerating voltage in eV
        method (str):                   Choose which parameterization of the structure factors to use:
            "Lobato": Uses the kinematic structure factors from crystal.py, using the parameterization from
                Lobato & Van Dyck, Acta Cryst A 70:6 (2014)
            "Lobato-absorptive": Lobato factors plus an imaginary part
                equal to 0.1•f, as a simple but inaccurate way to include absorption, per
                Hashimoto, Howie, & Whelan, Proc R Soc Lond A 269:80-103 (1962)
            "WK":   Uses the Weickenmeier-Kohl parameterization for
                    the elastic form factors, including Debye-Waller factor,
                    with no absorption, as described in
                    Weickenmeier & Kohl, Acta Cryst A 47:5 (1991)
            "WK-C": WK form factors plus the "core" contribution to absorption
                    following H. Rose, Optik 45:2 (1976)
            "WK-P": WK form factors plus the phonon/TDS absorptive contribution
            "WK-CP": WK form factors plus core and phonon absorption (default)

        k_max (float):                  max scattering length to compute structure factors to.
                                        Setting this to 2x the k_max used in generating the beamsn
                                        included in a simulation will retain all possible couplings
        thermal_sigma (float or dict{int->float}):  RMS atomic diplacement for attenuating form factors to account for thermal
                                        broadening of the potential, only used when a "WK" method is
                                        selected. Required when WK-P or WK-CP are selected.
                                        Units are Å. (This is often written as 〈u〉in papers)
                                        To specify different 〈u〉 for each element, pass a dictionary
                                        with Z as the key, mapping to the appropriate float value
        tol_structure_factor (float):   tolerance for removing low-valued structure factors. Reflections
                                        with structure factor below the tolerance will have zero coupling
                                        in the dynamical calculations (i.e. they are the ignored weak beams)
        recompute_kinematic_structure_factors (bool): When True, recomputes the kinematic structure
                                        factors using the same tol_structure_factor, and with k_max
                                        set to *half* the k_max for the dynamical factors. The factor
                                        of half ensures that every beam in a simulation can couple to
                                        every other beam (no high-angle couplings in the Bloch matrix
                                        are set to zero.)
        g_vec_precision (optional int): If specified, rounds |g| to this many decimal places so that
                                        automatic caching of the atomic form factors is not slowed
                                        down due to floating point errors. Setting this to 3 can give
                                        substantial speedup at the cost of some reduced accuracy

        See WK_scattering_factors.py for details on the Weickenmeier-Kohl form factors.
    """

    assert method in (
        "Lobato",
        "Lobato-absorptive",
        "WK",
        "WK-C",
        "WK-P",
        "WK-CP",
    ), "Invalid method specified."

    if "WK" in method:
        assert (
            thermal_sigma is not None
        ), "thermal_sigma must be specifed when using W-K potentials"

    # Calculate the reciprocal lattice points to include based on k_max

    k_max: np.ndarray = np.asarray(k_max)

    if recompute_kinematic_structure_factors:
        if hasattr(self, "struct_factors"):
            print("Warning: overriding existing structure factors...")
        self.calculate_structure_factors(
            k_max=k_max / 2.0,
            tol_structure_factor=tol_structure_factor,
            return_intensities=False,
        )

    # Inverse lattice vectors
    lat_inv = np.linalg.inv(self.lat_real)

    # Find shortest lattice vector direction
    k_test = np.vstack(
        [
            lat_inv[0, :],
            lat_inv[1, :],
            lat_inv[2, :],
            lat_inv[0, :] + lat_inv[1, :],
            lat_inv[0, :] + lat_inv[2, :],
            lat_inv[1, :] + lat_inv[2, :],
            lat_inv[0, :] + lat_inv[1, :] + lat_inv[2, :],
            lat_inv[0, :] - lat_inv[1, :] + lat_inv[2, :],
            lat_inv[0, :] + lat_inv[1, :] - lat_inv[2, :],
            lat_inv[0, :] - lat_inv[1, :] - lat_inv[2, :],
        ]
    )
    k_leng_min = np.min(np.linalg.norm(k_test, axis=1))

    # Tile lattice vectors
    num_tile = np.ceil(k_max / k_leng_min)
    ya, xa, za = np.meshgrid(
        np.arange(-num_tile, num_tile + 1),
        np.arange(-num_tile, num_tile + 1),
        np.arange(-num_tile, num_tile + 1),
    )
    hkl = np.vstack([xa.ravel(), ya.ravel(), za.ravel()])
    g_vec_all = lat_inv @ hkl

    # Delete lattice vectors outside of k_max
    keep = np.linalg.norm(g_vec_all, axis=0) <= k_max
    hkl = hkl[:, keep]
    g_vec_all = g_vec_all[:, keep]
    g_vec_leng = np.linalg.norm(g_vec_all, axis=0)

    lobato_lookup = single_atom_scatter()

    m0c2 = 5.109989461e5  # electron rest mass, in eV
    relativistic_factor = (m0c2 + accelerating_voltage) / m0c2

    def get_f_e(q, Z, thermal_sigma, method):
        if method == "Lobato":
            # Real lobato factors
            lobato_lookup.get_scattering_factor([Z], [1.0], q, units="A")
            return np.complex128(relativistic_factor / np.pi * lobato_lookup.fe)
        elif method == "Lobato-absorptive":
            # Fake absorptive Lobato factors
            lobato_lookup.get_scattering_factor([Z], [1.0], q, units="A")
            return np.complex128(
                relativistic_factor / np.pi * lobato_lookup.fe * (1.0 + 0.1j)
            )
        elif method == "WK":
            # Real WK factor
            return compute_WK_factor(
                q,
                Z,
                accelerating_voltage,
                thermal_sigma,
                include_core=False,
                include_phonon=False,
            )
        elif method == "WK-C":
            # WK, core only
            return compute_WK_factor(
                q,
                Z,
                accelerating_voltage,
                thermal_sigma,
                include_core=True,
                include_phonon=False,
            )
        elif method == "WK-P":
            # WK, phonon only
            return compute_WK_factor(
                q,
                Z,
                accelerating_voltage,
                thermal_sigma,
                include_core=False,
                include_phonon=True,
            )
        elif method == "WK-CP":
            # WK, core + phonon
            return compute_WK_factor(
                q,
                Z,
                accelerating_voltage,
                thermal_sigma,
                include_core=True,
                include_phonon=True,
            )

    # find unique values of Z and |g| for computing atomic form factors
    Z_unique, Z_inverse = np.unique(self.numbers, return_inverse=True)
    g_unique, g_inverse = np.unique(
        np.round(g_vec_leng, g_vec_precision) if g_vec_precision else g_vec_leng,
        return_inverse=True,
    )

    f_e_uniq = np.zeros((Z_unique.size, g_unique.size), dtype=np.complex128)

    for idx, Z in enumerate(Z_unique):
        # get element-specific thermal displacements, if given
        sigma = thermal_sigma[Z] if isinstance(thermal_sigma, dict) else thermal_sigma
        f_e_uniq[idx, :] = get_f_e(g_unique, Z, sigma, method)

    # flesh out the dense array of atomic scattering factors
    f_e = f_e_uniq[np.ix_(Z_inverse, g_inverse)]

    # Calculate structure factors
    struct_factors = np.sum(
        f_e
        * self.occupancy[:, None]
        * np.exp(2.0j * np.pi * np.squeeze(self.positions[:, None, :] @ hkl)),
        axis=0,
    )

    # Divide by unit cell volume
    unit_cell_volume = np.abs(np.linalg.det(self.lat_real))
    struct_factors /= unit_cell_volume

    # Remove structure factors below tolerance level
    keep = np.abs(struct_factors) >= tol_structure_factor
    hkl = hkl[:, keep]

    g_vec_all = g_vec_all[:, keep]
    g_vec_leng = g_vec_leng[keep]
    struct_factors = struct_factors[keep]

    # Store relativistic corrected structure factors in a dictionary for faster lookup in the Bloch code

    self.accel_voltage = accelerating_voltage
    self.wavelength = electron_wavelength_angstrom(self.accel_voltage)

    # Keep the same atomic displacements for the diffuse scattering kernel.
    self._bloch_thermal_sigma = (
        thermal_sigma.copy() if isinstance(thermal_sigma, dict) else thermal_sigma
    )
    self._bloch_method = method
    self.Ug_dict = {
        (hkl[0, i], hkl[1, i], hkl[2, i]): struct_factors[i]
        for i in range(hkl.shape[1])
    }


def _bloch_couplings(
    crystal: "Crystal", hkl: np.ndarray, cache: DynamicalMatrixCache | None
) -> np.ndarray:
    """Build the orientation-independent part of the Bloch matrix."""
    if cache is not None and cache.has_valid_cache:
        return cache.cached_U_gmh

    # Ug_dict uses positive Fourier phases, so lookup h - g for row g,
    # column h to obtain De Graef's U_(g-h) (also Omoto et al., Eq. 10).
    differences = hkl[None, :, :] - hkl[:, None, :]
    matrix = np.array(
        [crystal.Ug_dict.get(tuple(d), 0j) for d in differences.reshape(-1, 3)],
        dtype=np.complex128,
    ).reshape(len(hkl), len(hkl))
    if cache is not None:
        cache.cached_U_gmh = matrix
        cache.has_valid_cache = True
    return matrix


def _bloch_modes(
    matrix: np.ndarray, gamma_fac: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """De Graef Eq. 5.52, retaining complex eigenvalues and eigenvectors."""
    values, C = linalg.eig(matrix)
    return C, np.linalg.inv(C), values / gamma_fac


def generate_dynamical_diffraction_pattern(
    self,
    beams: PointList,
    thickness: Union[float, list, tuple, np.ndarray],
    zone_axis_lattice: np.ndarray = None,
    zone_axis_cartesian: np.ndarray = None,
    foil_normal_lattice: np.ndarray = None,
    foil_normal_cartesian: np.ndarray = None,
    verbose: bool = False,
    always_return_list: bool = False,
    dynamical_matrix_cache: Optional[DynamicalMatrixCache] = None,
    return_complex: bool = False,
    return_eigenvectors: bool = False,
    return_Smatrix: bool = False,
) -> Union[PointList, List[PointList]]:
    """
    Generate a dynamical diffraction pattern (or thickness series of patterns)
    using the Bloch wave method.

    The beams to be included in the Bloch calculation must be pre-calculated
    and passed as a PointList containing at least (qx, qy, h, k, l) fields.

    If ``thickness`` is a single value, one new PointList will be returned.
    If ``thickness`` is a sequence of values, a list of PointLists will be returned,
        corresponding to each thickness value in the input.

    Frequent reference will be made to "Introduction to conventional transmission electron microscopy"
        by DeGraef, whose overall approach we follow here.

    Args:
        beams (PointList):              PointList from the kinematical diffraction generator
                                        which will define the beams included in the Bloch calculation
        thickness (float or list/array) thickness in Ångström to evaluate diffraction patterns at.
                                        The main Bloch calculation can be reused for multiple thicknesses
                                        without much overhead.
        zone_axis & foil_normal         Incident beam orientation and foil normal direction.
                                        Each can be specified in the Cartesian or crystallographic basis,
                                        using e.g. zone_axis_lattice or zone_axis_cartesian. These are
                                        internally parsed by Crystal.parse_orientation

    Less commonly used args:
        always_return_list (bool):      When True, the return is always a list of PointLists,
                                        even for a single thickness
        dynamical_matrix_cache:         (DyanmicalMatrixCache) Dataclass used for caching of the
                                        dynamical matrix. If the cached matrix does not exist, it is
                                        computed and stored. Subsequent calls will use the cached matrix
                                        for the off-diagonal components of the A matrix and overwrite
                                        the diagonal elements. This is used for CBED calculations.
        return_complex (bool):          When True, returns both the complex amplitude and intensity. Defaults to (False)
    Returns:
        bragg_peaks (PointList):         Bragg peaks with fields [qx, qy, intensity, h, k, l]
            or
        [bragg_peaks,...] (PointList):   If thickness is a list/array, or always_return_list is True,
                                        a list of PointLists is returned.
        if return_complex = True:
            bragg_peaks (PointList):         Bragg peaks with fields [qx, qy, intensity, amplitude, h, k, l]
                or
            [bragg_peaks,...] (PointList):   If thickness is a list/array, or always_return_list is True,
                                            a list of PointLists is returned.
        if return_Smatrix = True:
            [S_matrix, ...], psi_0:     Returns a list of S-matrices for each thickness (this is always a list),
                                        and the vector representing the incident plane wave. The beams of the
                                        S-matrix have the same order as in the input `beams`.

    """
    t0 = time()  # start timer for matrix setup

    n_beams = beams.data.shape[0]

    # Parse input orientations:
    zone_axis_rotation_matrix = self.parse_orientation(
        zone_axis_lattice=zone_axis_lattice, zone_axis_cartesian=zone_axis_cartesian
    )
    if foil_normal_lattice is not None or foil_normal_cartesian is not None:
        foil_normal = self.parse_orientation(
            zone_axis_lattice=foil_normal_lattice,
            zone_axis_cartesian=foil_normal_cartesian,
        )
    else:
        foil_normal = zone_axis_rotation_matrix

    foil_normal = foil_normal[:, 2]

    # Note the difference in notation versus kinematic function:
    # k0 is the scalar magnitude of the wavevector, rather than
    # a vector along the zone axis.
    k0 = 1.0 / electron_wavelength_angstrom(self.accel_voltage)

    ################################################################
    # Compute the reduced structure matrix \bar{A} in DeGraef 5.52 #
    ################################################################

    hkl = np.vstack((beams.data["h"], beams.data["k"], beams.data["l"])).T

    U_gmh = _bloch_couplings(self, hkl, dynamical_matrix_cache)

    if verbose:
        print(f"Bloch matrix has size {U_gmh.shape}")

    # Compute the diagonal entries of \hat{A}: 2 k_0 s_g [5.51]
    g = (hkl @ self.lat_inv) @ zone_axis_rotation_matrix
    sg = self.excitation_errors(
        g.T, foil_normal=-foil_normal @ zone_axis_rotation_matrix
    )

    # Fill in the diagonal, completing the structure mattrx
    np.fill_diagonal(U_gmh, 2 * k0 * sg + 1.0j * np.imag(self.Ug_dict[(0, 0, 0)]))

    if verbose:
        print(f"Constructing the A matrix took {(time()-t0)*1000.:.3f} ms.")

    #############################################################################################
    # Compute eigen-decomposition of \hat{A} to yield C (the matrix containing the eigenvectors #
    # as its columns) and gamma (the reduced eigenvalues), as in DeGraef 5.52                   #
    #############################################################################################

    t0 = time()  # start timer for eigendecomposition

    gamma_fac = 2.0 * k0 * zone_axis_rotation_matrix[:, 2] @ foil_normal
    C, C_inv, gamma = _bloch_modes(U_gmh, gamma_fac)

    if verbose:
        print(f"Decomposing the A matrix took {(time()-t0)*1000.:.3f} ms.")

    ##############################################################################################
    # Compute diffraction intensities by calculating exit wave \Psi in DeGraef 5.60, and collect #
    # values into PointLists                                                                     #
    ##############################################################################################

    t0 = time()

    psi_0 = np.zeros((n_beams,))
    psi_0[np.flatnonzero((hkl == 0).all(axis=1)).item()] = 1.0

    # calculate the diffraction intensities (and amplitudes) for each thichness matrix
    # I = |psi|^2 ; psi = C @ E(z) @ C^-1 @ psi_0, where E(z) is the thickness matrix
    if return_Smatrix:
        Smatrices = [
            C @ np.diag(np.exp(2.0j * np.pi * z * gamma)) @ C_inv
            for z in np.atleast_1d(thickness)
        ]
        return (
            (Smatrices, psi_0, (C, C_inv, gamma, gamma_fac))
            if return_eigenvectors
            else (Smatrices, psi_0)
        )
    elif return_complex:
        # calculate the amplitudes
        amplitudes = [
            C @ (np.exp(2.0j * np.pi * z * gamma) * (C_inv @ psi_0))
            for z in np.atleast_1d(thickness)
        ]

        # Do this first to avoid handling structured array
        intensities = np.abs(amplitudes) ** 2

        # convert amplitudes as a structured array
        # do we want complex64 or complex 32.
        amplitudes = np.array(amplitudes, dtype=([("amplitude", "<c16")]))
    else:
        intensities = [
            np.abs(C @ (np.exp(2.0j * np.pi * z * gamma) * (C_inv @ psi_0))) ** 2
            for z in np.atleast_1d(thickness)
        ]

    # make new pointlists for each thickness case and copy intensities
    pls = []
    for i in range(len(intensities)):
        newpl = beams.copy()
        if return_complex:
            # overwrite the kinematical intensities with the dynamical intensities
            newpl.data["intensity"] = intensities[i]
            # merge amplitudes into the list
            newpl.data = rfn.merge_arrays(
                (newpl.data, amplitudes[i]), asrecarray=False, flatten=True
            )
        else:
            newpl.data["intensity"] = intensities[i]
        pls.append(newpl)

    if verbose:
        print(f"Assembling outputs took {1000*(time()-t0):.3f} ms.")

    if len(pls) == 1 and not always_return_list:
        return pls[0] if not return_eigenvectors else (pls[0], gamma, C)
    else:
        return pls if not return_eigenvectors else (pls, gamma, C)


def _aperture_pixels(
    alpha_mrad: float, wavelength: float, pixel_size_inv_A: float
) -> tuple[int, np.ndarray]:
    """Sample the same uniform circular pupil for CBED and mixed patterns."""
    if not np.isfinite(alpha_mrad) or alpha_mrad < 0:
        raise ValueError("alpha_mrad must be finite and nonnegative")
    # Round only the allocation size. Rounding the actual cutoff can drop
    # an entire ring of rays. A subpixel pupil still contains the axial ray.
    cutoff = round(alpha_mrad / 1000 / wavelength / pixel_size_inv_A, 12)
    radius = max(1, int(np.ceil(cutoff)))
    axis = np.arange(1 - radius, radius)
    x, y = np.meshgrid(axis, axis)
    inside = x**2 + y**2 < max(1.0, cutoff**2)
    return radius, np.column_stack((x[inside], y[inside]))


def generate_CBED(
    self,
    beams: PointList,
    thickness: Union[float, list, tuple, np.ndarray],
    alpha_mrad: float,
    pixel_size_inv_A: float,
    DP_size_inv_A: Optional[float] = None,
    zone_axis_lattice: np.ndarray = None,
    zone_axis_cartesian: np.ndarray = None,
    foil_normal_lattice: np.ndarray = None,
    foil_normal_cartesian: np.ndarray = None,
    LACBED: bool = False,
    dtype: np.dtype = np.float32,
    verbose: bool = False,
    progress_bar: bool = True,
    return_mask: bool = False,
    two_beam_zone_axis_lattice: np.ndarray = None,
    return_probe: bool = False,
) -> Union[np.ndarray, List[np.ndarray], Dict[Tuple[int], np.ndarray]]:
    """
    Generate a dynamical CBED pattern using the Bloch wave method.

    Args:
        beams (PointList):              PointList from the kinematical diffraction generator
                                        which will define the beams included in the Bloch calculation
        thickness (float or list/array) thickness in Ångström to evaluate diffraction patterns at.
                                        The main Bloch calculation can be reused for multiple thicknesses
                                        without much overhead.
        alpha_mrad (float):             Convergence angle for CBED pattern. Note that if disks in the calculation
                                        overlap, they will be added incoherently, and the resulting CBED will
                                        thus represent the average over the unit cell (i.e. a PACBED pattern,
                                        as described in LeBeau et al., Ultramicroscopy 110(2): 2010.)
        pixel_size_inv_A (float):       CBED pixel size in 1/Å.
        DP_size_inv_A (optional float): If specified, defines the extents of the diffraction pattern.
                                        If left unspecified, the DP will be automatically scaled to
                                        fit all of the beams present in the input plus some small buffer.
        zone_axis (np float vector):    3 element projection direction for sim pattern
                                        Can also be a 3x3 orientation matrix (zone axis 3rd column)
        foil_normal:                    3 element foil normal - set to None to use zone_axis
        LACBED (bool)                   Return each diffraction disk as a separate image, in a dictionary
                                        keyed by tuples of (h,k,l).
        proj_x_axis (np float vector):   3 element vector defining image x axis (vertical)
        two_beam_zone_axis_lattice      When only two beams are present in the "beams" PointList,
                                        the computation of the projected crystallographic directions
                                        becomes ambiguous. In this case, you must specify the indices of
                                        the zone axis used to generate the beams.
        return_probe (bool):            If True, the probe (np.ndarray) will be returned in additon to the CBED

    Returns:
        If thickness is a scalar: CBED pattern as np.ndarray
        If thickness is a sequence: CBED patterns for each thickness value as a list of np.ndarrays
        If LACBED is True and thickness is scalar: Dictionary with tuples of ints (h,k,l) as keys, mapping to np.ndarray.
        If LACBED is True and thickness is a sequence: List of dictionaries, structured as above.
        If return_probe is True: will return a tuple (<CBED/LACBED object>, Probe)
    """

    proj_x, proj_y, ZA = _detector_frame(
        self, beams, zone_axis_lattice, zone_axis_cartesian, two_beam_zone_axis_lattice
    ).T
    if foil_normal_lattice is None and foil_normal_cartesian is None:
        foil_normal_cartesian = ZA

    alpha_pix, rays = _aperture_pixels(alpha_mrad, self.wavelength, pixel_size_inv_A)
    tx_pixels, ty_pixels = rays.T

    # Rounding the aperture radius must not rescale the angular pixel pitch.
    tx_rad = tx_pixels * pixel_size_inv_A * self.wavelength
    ty_rad = ty_pixels * pixel_size_inv_A * self.wavelength

    # calculate plane waves as zone axes using small angle approximation for tilting
    tZA = ZA - (tx_rad[:, None] * proj_x) - (ty_rad[:, None] * proj_y)

    if LACBED:
        # In LACBED mode, the default DP size is the same as one diffraction disk (2ɑ)
        if DP_size_inv_A is None:
            DP_size = [int(2 * alpha_pix), int(2 * alpha_pix)]
        else:
            DP_size = [
                int(2 * DP_size_inv_A / pixel_size_inv_A),
                int(2 * DP_size_inv_A / pixel_size_inv_A),
            ]
    else:
        # determine DP size based on beams present, plus a little extra
        qx_max = np.max(np.abs(beams.data["qx"])) / pixel_size_inv_A
        qy_max = np.max(np.abs(beams.data["qy"])) / pixel_size_inv_A

        if DP_size_inv_A is None:
            DP_size = [
                int(2 * (qx_max + 2 * alpha_pix)),
                int(2 * (qy_max + 2 * alpha_pix)),
            ]
        else:
            DP_size = [
                int(2 * DP_size_inv_A / pixel_size_inv_A),
                int(2 * DP_size_inv_A / pixel_size_inv_A),
            ]

    qx0 = DP_size[0] // 2
    qy0 = DP_size[1] // 2

    thickness = np.atleast_1d(thickness)

    if LACBED:
        # In LACBED mode, the DP classes is a list of dicts mapping tuples of ints to numpy arrays
        DP = [
            {
                (d["h"], d["k"], d["l"]): np.zeros(DP_size, dtype=dtype)
                for d in beams.data
            }
            for _ in range(len(thickness))
        ]
    else:
        # In CBED mode, the DP classes is a list of arrays
        DP = [np.zeros(DP_size, dtype=dtype) for _ in range(len(thickness))]

    if return_probe:
        probe = np.zeros(DP_size, dtype=dtype)

    mask = np.zeros(DP_size, dtype=np.bool_)

    Ugmh_cache = DynamicalMatrixCache()

    for i in tqdm(range(len(tZA)), disable=not progress_bar):
        bloch = self.generate_dynamical_diffraction_pattern(
            beams,
            thickness=thickness,
            zone_axis_cartesian=tZA[i],
            foil_normal_cartesian=foil_normal_cartesian,
            foil_normal_lattice=foil_normal_lattice,
            always_return_list=True,
            dynamical_matrix_cache=Ugmh_cache,
        )
        if return_probe:
            probe[tx_pixels[i] + qx0, ty_pixels[i] + qy0] = 1

        if LACBED:
            # loop over each thickness
            for patt, sim in zip(DP, bloch):
                # loop over each beam
                for refl in sim.data:
                    patt[(refl["h"], refl["k"], refl["l"])][
                        qx0 + tx_pixels[i], qy0 + ty_pixels[i]
                    ] = refl["intensity"]
        else:
            xpix = np.round(
                bloch[0].data["qx"] / pixel_size_inv_A + tx_pixels[i] + qx0
            ).astype(np.intp)
            ypix = np.round(
                bloch[0].data["qy"] / pixel_size_inv_A + ty_pixels[i] + qy0
            ).astype(np.intp)

            keep_mask = np.logical_and.reduce(
                (xpix >= 0, ypix >= 0, xpix < DP_size[0], ypix < DP_size[1])
            )

            xpix = xpix[keep_mask]
            ypix = ypix[keep_mask]

            mask[xpix, ypix] = True

            for patt, sim in zip(DP, bloch):
                # Several reflections can land in the same detector pixel.
                np.add.at(patt, (xpix, ypix), sim.data["intensity"][keep_mask])

    if not return_probe:
        if return_mask:
            return (DP[0], mask) if len(thickness) == 1 else (DP, mask)
        else:
            return DP[0] if len(thickness) == 1 else DP
    else:
        if return_mask:
            return (DP[0], probe, mask) if len(thickness) == 1 else (DP, probe, mask)
        else:
            return (DP[0], probe) if len(thickness) == 1 else (DP, probe)


def _detector_frame(
    crystal: "Crystal",
    beams: PointList,
    zone_axis_lattice: ArrayLike | None,
    zone_axis_cartesian: ArrayLike | None,
    two_beam_zone_axis_lattice: ArrayLike | None,
) -> np.ndarray:
    """Recover detector axes in crystal Cartesian coordinates from indexed spots."""
    if zone_axis_lattice is None and zone_axis_cartesian is None:
        zone_axis_lattice = two_beam_zone_axis_lattice
    z = crystal.parse_orientation(
        zone_axis_lattice=zone_axis_lattice, zone_axis_cartesian=zone_axis_cartesian
    )[:, 2]
    hkl = np.column_stack([beams.data[key] for key in "hkl"])
    # De Graef's reciprocal structure matrix b converts indices to Cartesian g.
    b = crystal.lat_inv.T
    g = hkl @ b.T
    g -= np.outer(g @ z, z)
    # For g = qx*x + qy*y, qx*g - qy*(z cross g) = |q|²*x.
    # Summing fits the azimuth even with only one nonzero reflection.
    x = beams.data["qx"] @ g - beams.data["qy"] @ np.cross(z, g)
    if np.linalg.norm(x) == 0:
        raise ValueError("Detector azimuth requires a nonzero indexed reflection")
    return crystal.parse_orientation(zone_axis_cartesian=z, proj_x_cartesian=x)


def _kikuchi_absorption(
    crystal: "Crystal",
    beams: PointList,
    thickness: ArrayLike,
    direction: np.ndarray,
    normal: np.ndarray,
    cache: DynamicalMatrixCache | None = None,
) -> np.ndarray:
    """Fraction of the incident beam lost to absorption at each thickness."""
    patterns = crystal.generate_dynamical_diffraction_pattern(
        beams=beams,
        thickness=thickness,
        zone_axis_cartesian=direction,
        foil_normal_cartesian=normal,
        always_return_list=True,
        dynamical_matrix_cache=cache,
    )
    # Sum diffracted intensities after coherent propagation (De Graef 5.60).
    # Squaring complex eigenmode coefficients directly depends on their phases.
    return np.array([1.0 - p.data["intensity"].sum() for p in patterns])


def generate_Kikuchi(
    self: "Crystal",
    beams: PointList,
    thickness: ArrayLike,
    pixel_size_inv_A: float,
    DP_size_inv_A: float | None = None,
    DP_size_pixels: int | None = None,
    zone_axis_lattice: ArrayLike | None = None,
    zone_axis_cartesian: ArrayLike | None = None,
    foil_normal_lattice: ArrayLike | None = None,
    foil_normal_cartesian: ArrayLike | None = None,
    dtype: DTypeLike = np.float32,
    progress_bar: bool = True,
    two_beam_zone_axis_lattice: ArrayLike | None = None,
    *,
    method: Literal["single-dynamical", "double-dynamical"] = "single-dynamical",
    incident_tilt: ArrayLike | None = None,
    include_spots: bool = False,
    alpha_mrad: float = 0.0,
    depth_steps: int = 128,
    tds_tolerance: float = 1e-5,
    tds_stride: int = 1,
) -> np.ndarray:
    """Simulate small-angle Kikuchi contrast or a mixed Bragg and diffuse pattern.

    Supply indexed beams and dynamical structure factors as for generate_CBED.
    DP_size_pixels is the side length, or DP_size_inv_A the half-width in Å⁻¹.
    The incident direction is centered at pixel N//2 on each axis.
    Returns (qx, qy) for one thickness in Å or (thickness, qx, qy) for several.

    method="single-dynamical" (default) returns the fraction of coherent flux
    lost at each incident direction. This is an absorption contrast proxy.

    method="double-dynamical" returns pixel-integrated single-event thermal
    diffuse scattering (TDS) per incident electron, following Omoto et al. (2002),
    Eqs. 38–40, doi:10.1093/jmicro/51.1.67. Use zero-order Laue zone beams,
    including the direct beam and a margin beyond the detector. Compute WK
    dynamical structure factors out to twice the beam cutoff with isotropic
    thermal_sigma in Å (sqrt(B/(8π²))); WK-P includes phonon absorption.
    Use a pixel pitch commensurate with the reciprocal lattice for speed.

    Options for double-dynamical only:
        incident_tilt: (qx, qy) of the incident wavevector tail in Å⁻¹ relative
            to the zone axis (Omoto Fig. 4). The transmitted spot stays centered.
        include_spots: Add integrated elastic Bloch intensities, including 000,
            to TDS without rescaling either component (cf. Omoto Fig. 5a).
        alpha_mrad: Convergence semi-angle. Zero gives a plane wave. Positive
            values average TDS and, with include_spots=True, elastic CBED over
            the same discrete aperture as generate_CBED. Rays add incoherently.
            The cost scales with the number of aperture pixels.
        tds_stride: Optional odd integer dividing an odd detector side length.
            Use a coarser grid for both TDS detection and TDS aperture sampling,
            keeping elastic disks at full resolution. Interpolation preserves
            the coarse TDS sum. Default 1 uses identical grids. Ensure that the
            coarse grid resolves the bands and samples the incident aperture.
        depth_steps: Gauss–Legendre points per thickness for the scattering
            depth integral in Omoto Eq. 39 (default 128). Typical values are
            64–256. Use 64 for previews and try 256 or more for thick specimens
            or large beam sets. Check convergence by doubling the order.
            Depth integration time scales roughly linearly with depth_steps.
            Bloch matrix diagonalization costs the same at any order.
        tds_tolerance: Relative residual diagonal cutoff for factoring Eq. 38.

    The image is not renormalized to the detector. Finite angular coverage,
    beam truncation and loss after the first event can reduce its sum below
    one. Use WK-P for a consistent phonon loss term; purely elastic WK plus
    TDS double-counts intensity.
    """
    if pixel_size_inv_A <= 0:
        raise ValueError("pixel_size_inv_A must be positive")
    if DP_size_pixels is None:
        if DP_size_inv_A is None:
            raise ValueError("Specify DP_size_inv_A or DP_size_pixels")
        DP_size_pixels = int(2 * DP_size_inv_A / pixel_size_inv_A)
    n = DP_size_pixels
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("Pattern size must be a positive integer")
    x, y, z = _detector_frame(
        self, beams, zone_axis_lattice, zone_axis_cartesian, two_beam_zone_axis_lattice
    ).T
    normal = z
    if foil_normal_lattice is not None or foil_normal_cartesian is not None:
        normal = self.parse_orientation(
            zone_axis_lattice=foil_normal_lattice,
            zone_axis_cartesian=foil_normal_cartesian,
        )[:, 2]
    thickness = np.atleast_1d(thickness)
    if method == "double-dynamical":
        from .kikuchi import double_dynamical

        if not np.allclose(normal, z):
            raise ValueError(
                "Omoto's ZOLZ model assumes the foil normal is the zone axis"
            )
        tilt = (
            np.zeros(2)
            if incident_tilt is None
            else np.asarray(incident_tilt, dtype=float)
        )
        if tilt.shape != (2,) or not np.isfinite(tilt).all():
            raise ValueError("incident_tilt must contain two finite components in Å⁻¹")
        if (
            thickness.ndim != 1
            or not thickness.size
            or not np.isfinite(thickness).all()
            or np.any(thickness < 0)
        ):
            raise ValueError("Use a scalar or vector of finite nonnegative thicknesses")
        result = double_dynamical(
            self,
            beams,
            np.column_stack((x, y, z)),
            thickness,
            n,
            pixel_size_inv_A,
            depth_steps=depth_steps,
            tolerance=tds_tolerance,
            progress_bar=progress_bar,
            include_spots=include_spots,
            incident_tilt=tilt,
            alpha_mrad=alpha_mrad,
            tds_stride=tds_stride,
        ).astype(dtype, copy=False)
        return result[0] if len(thickness) == 1 else result
    if method != "single-dynamical":
        raise ValueError("method must be 'single-dynamical' or 'double-dynamical'")
    if include_spots or incident_tilt is not None or alpha_mrad != 0 or tds_stride != 1:
        raise ValueError(
            "include_spots, alpha_mrad, tds_stride and incident_tilt require method='double-dynamical'"
        )
    result = np.empty((len(thickness), n, n), dtype=dtype)
    tilt = (np.arange(n) - n // 2) * pixel_size_inv_A * self.wavelength
    cache = DynamicalMatrixCache()
    for i in tqdm(range(n), disable=not progress_bar):
        for j in range(n):
            direction = z - tilt[i] * x - tilt[j] * y
            result[:, i, j] = _kikuchi_absorption(
                self, beams, thickness, direction, normal, cache
            )
    return result[0] if len(thickness) == 1 else result


def generate_Kikuchi_map(
    self: "Crystal",
    thickness: ArrayLike,
    zone_axis_range: str | np.ndarray = "auto",
    angle_step_zone_axis: float = 0.5,
    k_max: float = 2.5,
    sigma_excitation_error: float = 0.05,
    progress_bar: bool = True,
    *,
    plot: bool = False,
    annotate: bool = False,
    max_order: int = 2,
    returnfig: bool = False,
) -> np.ndarray | tuple[np.ndarray, Figure, Axes | np.ndarray]:
    """Return absorption by thickness (Å) and Cartesian orientation_vecs index.

    Replaces the current orientation plan. As in orientation_plan, the automatic
    zone-axis range requires pymatgen.

    Set plot=True to draw a stereographic map for each thickness. Setting
    annotate=True also enables plotting and marks primitive zone axes up to
    max_order, the largest absolute direction index (four indices for hexagonal
    cells). For example, max_order=1 includes [111] but excludes [112].

    By default, return only the (thickness, direction) array. With returnfig=True,
    create the plot and return (result, fig, ax). For multiple thicknesses, ax
    is a one-dimensional array of axes in thickness order. To change labels
    without recomputing the map, call plot_Kikuchi_map(result[0], annotate=True).
    """
    if annotate:
        from .crystal_viz import _validate_zone_order

        _validate_zone_order(max_order)
    self.orientation_plan(
        zone_axis_range=zone_axis_range,
        angle_step_zone_axis=angle_step_zone_axis,
        accel_voltage=self.accel_voltage,
        calculate_correlation_array=False,
        progress_bar=progress_bar,
    )
    thickness = np.atleast_1d(thickness)
    result = np.empty((len(thickness), len(self.orientation_vecs)))
    for i, z in enumerate(tqdm(self.orientation_vecs, disable=not progress_bar)):
        beams = self.generate_diffraction_pattern(
            zone_axis_cartesian=z,
            sigma_excitation_error=sigma_excitation_error,
            k_max=k_max,
        )
        result[:, i] = _kikuchi_absorption(self, beams, thickness, z, z)
    if plot or annotate or returnfig:
        count = len(thickness)
        fig, axes = plt.subplots(
            1, count, figsize=(7 * count, 7), constrained_layout=True
        )
        for ax, t, values in zip(np.atleast_1d(axes), thickness, result):
            self.plot_Kikuchi_map(values, annotate=annotate, max_order=max_order, ax=ax)
            ax.set_title(f"Kikuchi map · {t:g} Å")
        if returnfig:
            return result, fig, axes
    return result
