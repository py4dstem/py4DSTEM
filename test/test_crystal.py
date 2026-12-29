import numpy as np
import pytest
from pymatgen.core import Lattice, Structure
from pymatgen.symmetry.groups import SpaceGroup

from py4DSTEM.process.diffraction import Crystal
from py4DSTEM.process.diffraction.utils import Orientation

# from py4DSTEM.classes import (
#    Crystal
# )


class TestCrystal:
    def setup_cls(self):
        pass

    def teardown_cls(self):
        pass

    def setup_method(self):
        pass

    def teardown_method(self):
        pass

    def test_Crystal(self):
        # crystal = Crystal( **args )
        # assert(isinstance(crystal,Crystal))

        pass


def make_crystal(space_group, lattice, species, positions, primitive=False):
    structure = Structure.from_spacegroup(space_group, lattice, species, positions)
    if primitive:
        structure = structure.get_primitive_structure()
    return Crystal.from_pymatgen_structure(
        structure, conventional_standard_structure=False
    )


def laue_operators(crystal):
    """Cartesian point group operations of the crystal, plus inversion."""
    ops = crystal.pointgroup.get_point_group_operations(cartesian=True)
    ops = np.array([op.rotation_matrix for op in ops])
    return np.concatenate((ops, -ops))


class TestAutoZoneAxisRange:
    """The zone axes from orientation_plan(zone_axis_range="auto") must cover the
    full sphere once the crystal symmetry and Friedel's law are applied."""

    lattices = {
        "triclinic": Lattice.from_parameters(7, 8, 9, 81, 95, 103),
        "monoclinic": Lattice.monoclinic(7, 8, 9, 104),
        "orthorhombic": Lattice.orthorhombic(7, 8, 9),
        "tetragonal": Lattice.tetragonal(7, 9),
        "trigonal": Lattice.hexagonal(7, 9),
        "hexagonal": Lattice.hexagonal(7, 9),
        "cubic": Lattice.cubic(8),
    }

    # All 32 point groups. Those which have more than one setting relative to the
    # unit cell vectors are repeated.
    # fmt: off
    space_groups = [
        "P1", "P-1", "P2", "Pm", "P2/m",
        "P222", "Pmm2", "Pca2_1", "P2mm", "Pm2m", "Pmmm",
        "P4", "P-4", "P4/m", "P422", "P4mm", "P-42m", "P-4m2", "P4/mmm",
        "P3", "P-3", "P321", "P312", "P3m1", "P31m", "P-3m1", "P-31m", "R-3m",
        "P6", "P-6", "P6/m", "P622", "P6mm", "P-6m2", "P-62m", "P6/mmm",
        "P23", "Pm-3", "P432", "P-43m", "Pm-3m",
    ]
    # fmt: on

    def check_coverage(self, space_group, primitive=False):
        # Atoms on general positions, so that the space group is kept
        crystal = make_crystal(
            space_group,
            self.lattices[SpaceGroup(space_group).crystal_system],
            ["Fe", "O"],
            [[0.13, 0.21, 0.34], [0.37, 0.08, 0.17]],
            primitive=primitive,
        )
        step = 5.0
        crystal.orientation_plan(
            zone_axis_range="auto",
            angle_step_zone_axis=step,
            angle_step_in_plane=30.0,
            calculate_correlation_array=False,
            progress_bar=False,
        )

        # Angle from random directions to the closest symmetry-equivalent zone axis
        directions = np.random.default_rng(0).normal(size=(500, 3))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        equivalent = directions @ laue_operators(crystal)
        cos_angle = np.max(equivalent @ crystal.orientation_vecs.T, axis=(0, 2))
        angle = np.rad2deg(np.arccos(np.clip(cos_angle, -1, 1)))

        assert np.mean(angle > step) == 0, "zone axes are missing from the plan"

    @pytest.mark.parametrize("space_group", space_groups)
    def test_full_coverage(self, space_group):
        self.check_coverage(space_group)

    def test_full_coverage_primitive_cell(self):
        # The 1st unit cell vector lies between the mirror planes
        self.check_coverage("Cmm2", primitive=True)

    @pytest.mark.parametrize("azimuth", [0.0, 30.0])
    def test_match_wurtzite(self, azimuth):
        # GaN along the a axis (azimuth = 0) and the m axis (azimuth = 30)
        crystal = make_crystal(
            "P6_3mc",
            Lattice.hexagonal(3.189, 5.185),
            ["Ga", "N"],
            [[1 / 3, 2 / 3, 0], [1 / 3, 2 / 3, 0.377]],
        )
        crystal.calculate_structure_factors(1.5)
        crystal.orientation_plan(
            zone_axis_range="auto",
            angle_step_zone_axis=3.0,
            angle_step_in_plane=5.0,
            progress_bar=False,
        )

        azimuth = np.deg2rad(azimuth)
        zone_axis = np.array([np.cos(azimuth), np.sin(azimuth), 0])
        pattern = crystal.generate_diffraction_pattern(zone_axis_cartesian=zone_axis)
        orientation = crystal.match_single_pattern(pattern, verbose=False)

        equivalent = zone_axis @ laue_operators(crystal)
        cos_angle = np.max(equivalent @ orientation.matrix[0, :, 2])
        assert np.rad2deg(np.arccos(np.clip(cos_angle, -1, 1))) < 5.0


@pytest.mark.parametrize(
    "fiber_angles, edges", [([90, 60], [-30, 30]), ([90, 60, 10], [10, 70])]
)
def test_fiber_angles_start(fiber_angles, edges):
    crystal = make_crystal("P6mm", Lattice.hexagonal(3, 5), ["Fe"], [[0, 0, 0]])
    crystal.orientation_plan(
        zone_axis_range="fiber",
        fiber_axis=[0, 0, 1],
        fiber_angles=fiber_angles,
        calculate_correlation_array=False,
        progress_bar=False,
    )
    x, y, _ = crystal.orientation_zone_axis_range[1:].T
    assert np.allclose(np.rad2deg(np.arctan2(y, x)), edges)


@pytest.mark.parametrize("space_group", ["P4mm", "P6mm", "P4/mmm"])
def test_symmetry_reduce_wedge_edges(space_group):
    """Directions on the edges of the wedge must be reduced, despite rounding errors."""
    crystal = make_crystal(
        space_group,
        Lattice.hexagonal(7, 9) if "6" in space_group else Lattice.tetragonal(7, 9),
        ["Fe"],
        [[0.13, 0.21, 0.34]],
    )
    crystal.orientation_plan(
        zone_axis_range="auto",
        angle_step_zone_axis=5.0,
        angle_step_in_plane=30.0,
        calculate_correlation_array=False,
        progress_bar=False,
    )

    # The templates include all zone axes along the edges
    orientation = Orientation(num_matches=crystal.orientation_num_zones)
    orientation.matrix = crystal.orientation_rotation_matrices
    for match_ind in range(orientation.num_matches):
        crystal.symmetry_reduce_directions(orientation, match_ind=match_ind)

    # Weights of the two in-plane corners of the wedge
    family = orientation.family.transpose(0, 2, 1)
    weights = family @ np.linalg.inv(crystal.orientation_zone_axis_range)
    assert np.all(weights[:, :, 1:] > -1e-6)
