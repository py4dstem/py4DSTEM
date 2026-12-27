import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import matplotlib.tri as mtri
from mpl_toolkits.mplot3d import Axes3D, art3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from scipy.signal import medfilt
from scipy.spatial import ConvexHull
from scipy.ndimage import gaussian_filter
from scipy.ndimage import distance_transform_edt
from skimage.morphology import dilation, erosion
from scipy.optimize import nnls

import warnings
import numpy as np
from typing import Union, Optional

from emdfile import tqdmnd, PointList, PointListArray
from py4DSTEM.process.diffraction.utils import calc_1D_profile


def plot_structure(
    self,
    orientation_matrix: Optional[np.ndarray] = None,
    zone_axis_lattice: Optional[np.ndarray] = None,
    proj_x_lattice: Optional[np.ndarray] = None,
    zone_axis_cartesian: Optional[np.ndarray] = None,
    proj_x_cartesian: Optional[np.ndarray] = None,
    size_marker: float = 400,
    tol_distance: float = 0.001,
    plot_limit: Optional[np.ndarray] = None,
    camera_dist: Optional[float] = None,
    show_axes: bool = False,
    perspective_axes: bool = True,
    figsize: tuple = (8, 8),
    returnfig: bool = False,
):
    """
    Quick 3D plot of the unit cell/atomic structure.

    Args:
        orientation_matrix (array):  (3,3) orientation matrix, where columns represent projection directions.
        zone_axis_lattice (array):    (3,) projection direction in lattice indices
        proj_x_lattice (array):       (3,) x-axis direction in lattice indices
        zone_axis_cartesian (array): (3,) cartesian projection direction
        proj_x_cartesian (array):    (3,) cartesian projection direction
        size_marker (float):         Size scaling for markers
        tol_distance (float):        Tolerance for repeating atoms on edges on cell boundaries.
        plot_limit (float):          (2,3) numpy array containing x y z plot min and max in columns.
                                     Default is 1.1* unit cell dimensions.
        camera_dist (float):         Move camera closer to the plot (relative to matplotlib default of 10)
        show_axes (bool):            Whether to plot axes or not.
        perspective_axes (bool):     Select either perspective (true) or orthogonal (false) axes
        figsize (2 element float):   Size scaling of figure axes.
        returnfig (bool):            Return figure and axes handles.

    Returns:
        fig, ax                     (optional) figure and axes handles
    """

    # projection directions
    if orientation_matrix is None:
        orientation_matrix = self.parse_orientation(
            zone_axis_lattice, proj_x_lattice, zone_axis_cartesian, proj_x_cartesian
        )

    # matplotlib camera orientation
    if np.abs(abs(orientation_matrix[2, 2]) - 1) < 1e-6:
        el = 90.0 * np.sign(orientation_matrix[2, 2])
    else:
        el = np.rad2deg(
            np.arctan(
                orientation_matrix[2, 2]
                / np.sqrt(orientation_matrix[0, 2] ** 2 + orientation_matrix[1, 2] ** 2)
            )
        )
    az = np.rad2deg(np.arctan2(orientation_matrix[0, 2], orientation_matrix[1, 2]))
    # TODO roll is not yet implemented in matplot version 3.4.3
    # matplotlib x projection direction (i.e. estimate the roll angle)
    # init_y = np.cross(proj_z,np.array([0,1e-6,0]))
    # init_x = np.cross(init_y,proj_z)
    # init_x = init_x / np.linalg.norm(init_x)
    # init_y = init_y / np.linalg.norm(init_y)
    # beta = np.vstack((init_x,init_y)) @ proj_x[:,None]
    # alpha = np.rad2deg(np.arctan2(beta[1], beta[0]))

    # unit cell vectors
    u = self.lat_real[0, :]
    v = self.lat_real[1, :]
    w = self.lat_real[2, :]

    # atomic identities
    ID = self.numbers

    # Fractional atomic coordinates
    pos = self.positions
    occ = self.occupancy

    # x tile
    sub = pos[:, 0] < tol_distance
    pos = np.vstack([pos, pos[sub, :] + np.array([1, 0, 0])])
    ID = np.hstack([ID, ID[sub]])
    occ = np.hstack([occ, occ[sub]])
    # y tile
    sub = pos[:, 1] < tol_distance
    pos = np.vstack([pos, pos[sub, :] + np.array([0, 1, 0])])
    ID = np.hstack([ID, ID[sub]])
    occ = np.hstack([occ, occ[sub]])
    # z tile
    sub = pos[:, 2] < tol_distance
    pos = np.vstack([pos, pos[sub, :] + np.array([0, 0, 1])])
    ID = np.hstack([ID, ID[sub]])
    occ = np.hstack([occ, occ[sub]])

    # Cartesian atomic positions
    xyz = pos @ self.lat_real

    # 3D plotting
    fig = plt.figure(figsize=figsize)
    if perspective_axes:
        ax = fig.add_subplot(projection="3d", elev=el, azim=az)
    else:
        ax = fig.add_subplot(projection="3d", elev=el, azim=az, proj_type="ortho")

    # unit cell
    p = np.vstack([[0, 0, 0], u, u + v, v, w, u + w, u + v + w, v + w])
    p = p[:, [1, 0, 2]]  # Reorder cell boundaries

    f = np.array(
        [
            [0, 1, 2, 3],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [2, 3, 7, 6],
            [0, 3, 7, 4],
            [1, 2, 6, 5],
        ]
    )

    # ax.plot3D(xline, yline, zline, 'gray')
    pc = art3d.Poly3DCollection(
        p[f],
        facecolors=[0, 0.7, 1],
        edgecolor=[0, 0, 0],
        linewidth=2,
        alpha=0.2,
    )
    ax.add_collection(pc)

    # atoms
    ID_all = np.unique(ID)
    if np.all(occ == 1.0):
        for ID_plot in ID_all:
            sub = ID == ID_plot
            ax.scatter(
                xs=xyz[sub, 1],  # + d[0],
                ys=xyz[sub, 0],  # + d[1],
                zs=xyz[sub, 2],  # + d[2],
                s=size_marker,
                linewidth=2,
                facecolors=atomic_colors(ID_plot),
                edgecolor=[0, 0, 0],
            )
    else:
        # init
        tol = 1e-4
        num_seg = 180
        radius = size_marker / 800
        zp = np.zeros(num_seg + 1)

        mark = np.ones(xyz.shape[0], dtype="bool")
        for a0 in range(xyz.shape[0]):
            if mark[a0]:
                xyz_plot = xyz[a0, :]
                inds = np.argwhere(np.sum((xyz - xyz_plot) ** 2, axis=1) < tol)
                occ_plot = occ[inds]
                mark[inds] = False
                ID_plot = ID[inds]

                if np.sum(occ_plot) < 1.0:
                    occ_plot = np.append(occ_plot, 1 - np.sum(occ_plot))
                    ID_plot = np.append(ID_plot, -1)
                else:
                    occ_plot = occ_plot[0]
                    ID_plot = ID_plot[0]

                # Plot site as series of filled arcs
                theta0 = 0
                for a1 in range(occ_plot.shape[0]):
                    theta1 = theta0 + occ_plot[a1] * 2.0 * np.pi
                    theta = np.linspace(theta0, theta1, num_seg + 1)
                    xp = np.cos(theta) * radius
                    yp = np.sin(theta) * radius

                    # Rotate towards camera
                    xyz_rot = np.vstack((xp.ravel(), yp.ravel(), zp.ravel()))
                    if occ_plot[a1] < 1.0:
                        xyz_rot = np.append(
                            xyz_rot, np.array((0, 0, 0))[:, None], axis=1
                        )
                    xyz_rot = orientation_matrix @ xyz_rot

                    # add to plot
                    verts = [
                        list(
                            zip(
                                xyz_rot[1, :] + xyz_plot[1],
                                xyz_rot[0, :] + xyz_plot[0],
                                xyz_rot[2, :] + xyz_plot[2],
                            )
                        )
                    ]
                    # ax.add_collection3d(
                    #     Poly3DCollection(
                    #         verts
                    #     )
                    # )
                    collection = Poly3DCollection(
                        verts,
                        linewidths=2.0,
                        alpha=1.0,
                        edgecolors="k",
                    )
                    face_color = [
                        0.5,
                        0.5,
                        1,
                    ]  # alternative: matplotlib.colors.rgb2hex([0.5, 0.5, 1])
                    if ID_plot[a1] == -1:
                        collection.set_facecolor((1.0, 1.0, 1.0))
                    else:
                        collection.set_facecolor(atomic_colors(ID_plot[a1]))
                    ax.add_collection3d(collection)

                    # update start point
                    if a1 < occ_plot.size:
                        theta0 = theta1

        # for ID_plot in ID_all:
        #     sub = ID == ID_plot
        #     ax.scatter(
        #         xs=xyz[sub, 1],  # + d[0],
        #         ys=xyz[sub, 0],  # + d[1],
        #         zs=xyz[sub, 2],  # + d[2],
        #         s=size_marker,
        #         linewidth=2,
        #         facecolors='none',
        #         edgecolor=[0, 0, 0],
        #     )
        # poly = PolyCollection(
        #     verts,
        #     facecolors=['r', 'g', 'b', 'y'],
        #     alpha = 0.6)
        # ax.add_collection3d(poly, zs=zs, zdir='y')

    # plot limit
    if plot_limit is None:
        plot_limit = np.array(
            [
                [np.min(p[:, 0]), np.min(p[:, 1]), np.min(p[:, 2])],
                [np.max(p[:, 0]), np.max(p[:, 1]), np.max(p[:, 2])],
            ]
        )
        plot_limit = (plot_limit - np.mean(plot_limit, axis=0)) * 1.1 + np.mean(
            plot_limit, axis=0
        )

    # appearance
    ax.invert_yaxis()
    if show_axes is False:
        ax.set_axis_off()
    ax.axes.set_xlim3d(left=plot_limit[0, 1], right=plot_limit[1, 1])
    ax.axes.set_ylim3d(bottom=plot_limit[0, 0], top=plot_limit[1, 0])
    ax.axes.set_zlim3d(bottom=plot_limit[0, 2], top=plot_limit[1, 2])
    # ax.set_box_aspect((1, 1, 1))
    axisEqual3D(ax)

    if camera_dist is not None:
        ax.dist = camera_dist

    plt.show()

    if returnfig:
        return fig, ax


def plot_structure_factors(
    self,
    orientation_matrix: Optional[np.ndarray] = None,
    zone_axis_lattice: Optional[np.ndarray] = None,
    proj_x_lattice: Optional[np.ndarray] = None,
    zone_axis_cartesian: Optional[np.ndarray] = None,
    proj_x_cartesian: Optional[np.ndarray] = None,
    scale_markers: float = 1e3,
    plot_limit: Optional[Union[list, tuple, np.ndarray]] = None,
    camera_dist: Optional[float] = None,
    show_axes: bool = True,
    perspective_axes: bool = True,
    figsize: Union[list, tuple, np.ndarray] = (8, 8),
    returnfig: bool = False,
):
    """
    3D scatter plot of the structure factors using magnitude^2, i.e. intensity.

    Args:
        orientation_matrix (array):  (3,3) orientation matrix, where columns represent projection directions.
        zone_axis_lattice (array):    (3,) projection direction in lattice indices
        proj_x_lattice (array):       (3,) x-axis direction in lattice indices
        zone_axis_cartesian (array): (3,) cartesian projection direction
        proj_x_cartesian (array):    (3,) cartesian projection direction
        scale_markers (float):       size scaling for markers
        plot_limit (float):          x y z plot limits, default is [-1 1]*self.k_max
        camera_dist (float):         Move camera closer to the plot (relative to matplotlib default of 10)
        show_axes (bool):            Whether to plot axes or not.
        perspective_axes (bool):     Select either perspective (true) or orthogonal (false) axes
        figsize (2 element float):   size scaling of figure axes
        returnfig (bool):            set to True to return figure and axes handles

    Returns:
        fig, ax                     (optional) figure and axes handles
    """

    # projection directions
    if orientation_matrix is None:
        orientation_matrix = self.parse_orientation(
            zone_axis_lattice, proj_x_lattice, zone_axis_cartesian, proj_x_cartesian
        )

    # matplotlib camera orientation
    if np.abs(abs(orientation_matrix[2, 2]) - 1) < 1e-6:
        el = 90.0 * np.sign(orientation_matrix[2, 2])
    else:
        el = np.rad2deg(
            np.arctan(
                orientation_matrix[2, 2]
                / np.sqrt(orientation_matrix[0, 2] ** 2 + orientation_matrix[1, 2] ** 2)
            )
        )
    az = np.rad2deg(np.arctan2(orientation_matrix[0, 2], orientation_matrix[1, 2]))

    # TODO roll is not yet implemented in matplot version 3.4.3
    # matplotlib x projection direction (i.e. estimate the roll angle)
    # init_y = np.cross(proj_z,np.array([0,1e-6,0]))
    # init_x = np.cross(init_y,proj_z)
    # init_x = init_x / np.linalg.norm(init_x)
    # init_y = init_y / np.linalg.norm(init_y)
    # beta = np.vstack((init_x,init_y)) @ proj_x[:,None]
    # alpha = np.rad2deg(np.arctan2(beta[1], beta[0]))

    # 3D plotting
    fig = plt.figure(figsize=figsize)
    if perspective_axes:
        ax = fig.add_subplot(projection="3d", elev=el, azim=az)
    else:
        ax = fig.add_subplot(projection="3d", elev=el, azim=az, proj_type="ortho")

    # plot all structure factor points
    ax.scatter(
        xs=self.g_vec_all[1, :],
        ys=self.g_vec_all[0, :],
        zs=self.g_vec_all[2, :],
        s=scale_markers * self.struct_factors_int,
    )

    # axes limits
    if plot_limit is None:
        plot_limit = self.k_max * 1.05

    # appearance
    ax.invert_yaxis()
    if show_axes is False:
        ax.set_axis_off()
    ax.axes.set_xlim3d(left=-plot_limit, right=plot_limit)
    ax.axes.set_ylim3d(bottom=-plot_limit, top=plot_limit)
    ax.axes.set_zlim3d(bottom=-plot_limit, top=plot_limit)
    axisEqual3D(ax)

    if camera_dist is not None:
        ax.dist = camera_dist

    plt.show()

    if returnfig:
        return fig, ax


def plot_scattering_intensity(
    self,
    k_min=0.0,
    k_max=None,
    k_step=0.001,
    k_broadening=0.0,
    k_power_scale=0.0,
    int_power_scale=1.0,
    int_scale=1.0,
    remove_origin=True,
    bragg_peaks=None,
    bragg_k_power=0.0,
    bragg_intensity_power=1.0,
    bragg_k_broadening=0.005,
    figsize: Union[list, tuple, np.ndarray] = (10, 4),
    returnfig: bool = False,
):
    """
    1D plot of the structure factors

    Parameters
    --------

    k_min: float
        min k value for profile range.
    k_max: float
        max k value for profile range.
    k_step: float
        Step size of k in profile range.
    k_broadening: float
        Broadening of simulated pattern.
    k_power_scale: float
        Scale SF intensities by k**k_power_scale.
    int_power_scale: float
        Scale SF intensities**int_power_scale.
    int_scale: float
        Scale output profile by this value.
    remove_origin: bool
        Remove origin from plot.
    bragg_peaks: BraggVectors
        Passed in bragg_peaks for comparison with simulated pattern.
    bragg_k_power: float
        bragg_peaks scaled by k**bragg_k_power.
    bragg_intensity_power: float
        bragg_peaks scaled by intensities**bragg_intensity_power.
    bragg_k_broadening: float
        Broadening applied to bragg_peaks.
    figsize: list, tuple, np.ndarray
        Figure size for plot.
    returnfig (bool):
        Return figure and axes handles if this is True.

    Returns
    --------
    fig, ax (optional)
        figure and axes handles
    """

    # k coordinates
    if k_max is None:
        k_max = self.k_max
    k = np.arange(k_min, k_max + k_step, k_step)
    k_num = k.shape[0]

    # get discrete plot from structure factor amplitudes
    int_sf_plot = calc_1D_profile(
        k,
        self.g_vec_leng,
        (self.struct_factors_int**int_power_scale) * (self.g_vec_leng**k_power_scale),
        remove_origin=True,
        k_broadening=k_broadening,
        int_scale=int_scale,
    )

    # If Bragg peaks are passed in, compute 1D integral
    if bragg_peaks is not None:
        # set rotate and ellipse based on their availability
        rotate = bragg_peaks.calibration.get_QR_rotation_degrees()
        ellipse = bragg_peaks.calibration.get_ellipse()
        rotate = False if rotate is None else True
        ellipse = False if ellipse is None else True

        # concatenate all peaks
        bigpl = np.concatenate(
            [
                bragg_peaks.get_vectors(
                    rx,
                    ry,
                    center=True,
                    ellipse=ellipse,
                    pixel=True,
                    rotate=rotate,
                ).data
                for rx in range(bragg_peaks.shape[0])
                for ry in range(bragg_peaks.shape[1])
            ]
        )

        # get radial positions and intensity
        qr = np.sqrt(bigpl["qx"] ** 2 + bigpl["qy"] ** 2)
        int_meas = bigpl["intensity"]

        # get discrete plot from structure factor amplitudes
        int_exp = np.zeros_like(k)
        k_px = (qr - k_min) / k_step
        kf = np.floor(k_px).astype("int")
        dk = k_px - kf

        sub = np.logical_and(kf >= 0, kf < k_num)
        int_exp = np.bincount(
            np.floor(k_px[sub]).astype("int"),
            weights=(1 - dk[sub]) * int_meas[sub],
            minlength=k_num,
        )
        sub = np.logical_and(k_px >= -1, k_px < k_num - 1)
        int_exp += np.bincount(
            np.floor(k_px[sub] + 1).astype("int"),
            weights=dk[sub] * int_meas[sub],
            minlength=k_num,
        )

        if bragg_k_broadening > 0.0:
            int_exp = gaussian_filter(
                int_exp, bragg_k_broadening / k_step, mode="constant"
            )

        int_exp_plot = (int_exp**bragg_intensity_power) * (k**bragg_k_power)
        int_exp_plot /= np.max(int_exp_plot)

    # Plotting
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    if bragg_peaks is not None:
        ax.fill_between(k, int_exp_plot, facecolor=(1.0, 0.0, 0.0, 0.2))
        ax.plot(k, int_exp_plot, c=(1.0, 0.0, 0.0, 0.8), linewidth=2)
    ax.fill_between(k, int_sf_plot, facecolor=(0.0, 0.0, 0.0, 0.2))
    ax.plot(k, int_sf_plot, c=(0.0, 0.0, 0.0, 0.8), linewidth=2)
    # Appearance
    ax.set_xlabel("Scattering Vector k [1/A]", fontsize=14)
    ax.set_yticks([])
    ax.set_ylabel("Magnitude", fontsize=14)

    if returnfig:
        return fig, ax


def _validate_zone_order(max_order: int) -> None:
    if (
        not isinstance(max_order, (int, np.integer))
        or isinstance(max_order, bool)
        or max_order < 1
    ):
        raise ValueError("max_order must be a positive integer")


def _zone_axes(
    lattice: np.ndarray, hexagonal: bool, max_order: int
) -> tuple[np.ndarray, np.ndarray]:
    """Enumerate primitive direct-lattice directions and their unit vectors."""
    _validate_zone_order(max_order)
    r = np.arange(-int(max_order), int(max_order) + 1)
    indices = np.stack(np.meshgrid(r, r, r), axis=-1).reshape(-1, 3)
    indices = indices[np.gcd.reduce(indices, axis=1) == 1]
    if hexagonal:
        u, v, w = indices.T
        t = -u - v
        keep = np.abs(t) <= max_order
        indices = np.column_stack((u, v, t, w))[keep]
        uvw = np.column_stack((u - t, v - t, w))[keep]
    else:
        uvw = indices
    vectors = uvw @ np.asarray(lattice, dtype=float)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return indices, vectors


def _label_zone_axes(ax: Axes, points: np.ndarray, labels: np.ndarray) -> None:
    """Keep markers at exact directions and stagger nearby labels in points."""
    ax.scatter(*points.T, s=20, c="#006753", edgecolors="white", zorder=3)
    ax.apply_aspect()
    positions = ax.transData.transform(points) * 72 / ax.figure.dpi
    placed = []
    # Give lower-order axes first choice of the space around their marker.
    for j in np.argsort(np.max(abs(labels), axis=1)):
        x, y = positions[j]
        digits = [str(i) if i >= 0 else rf"\overline{{{-i}}}" for i in labels[j]]
        label = (r"\," if np.max(abs(labels[j])) >= 10 else "").join(digits)
        width = 10 + 7 * sum(len(str(abs(i))) for i in labels[j])
        sign = 1 if points[j, 1] >= 0 else -1
        dy = sign * 11
        while any(
            abs(x - a) < (width + w) / 2 and abs(y + dy - b) < 15 for a, b, w in placed
        ):
            dy += sign * 16
        placed.append((x, y + dy, width))
        ax.annotate(
            f"$[{label}]$",
            points[j],
            xytext=(0, dy),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=10,
            color="#00483b",
            bbox=dict(facecolor="white", edgecolor="none", pad=1, alpha=0.88),
            arrowprops=(
                dict(arrowstyle="-", color="#006753", lw=0.7, shrinkB=3)
                if abs(dy) > 11
                else None
            ),
        )


def plot_Kikuchi_map(
    self,
    intensity: np.ndarray,
    *,
    annotate: bool = False,
    max_order: int = 2,
    ax: Optional[Axes] = None,
) -> Axes:
    """Plot one thickness from generate_Kikuchi_map on the current orientation plan.

    Pass a row of the returned array, or the whole array for one thickness.
    With annotate=True, mark exact zone directions whose reduced [uvw] or
    hexagonal [uvtw] indices all have absolute value at most max_order.
    The returned Matplotlib axes can be used to customize or save the plot.
    """
    vectors = self.orientation_vecs
    values = np.asarray(intensity).squeeze()
    if values.shape != (len(vectors),) or len(vectors) < 3:
        raise ValueError("Plot one thickness with at least three orientation samples")
    if annotate:
        hexagonal = np.allclose(self.cell[3:], [90, 90, 120]) and np.isclose(
            self.cell[0], self.cell[1]
        )
        labels, directions = _zone_axes(self.lat_real, hexagonal, max_order)
    center = vectors.mean(axis=0)
    if np.linalg.norm(center) < 1e-10:
        raise ValueError(
            "Choose a hemisphere or smaller range for stereographic plotting"
        )
    center /= np.linalg.norm(center)
    x = np.cross([0, 1, 0], center)
    if np.linalg.norm(x) < 1e-10:
        x = np.cross([0, 0, 1], center)
    x /= np.linalg.norm(x)
    basis = np.column_stack((x, np.cross(center, x)))

    def project(v: np.ndarray) -> np.ndarray:
        return (v @ basis) / (1 + v @ center)[:, None]

    xy = project(vectors)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7), constrained_layout=True)
    low, high = np.percentile(values, [5, 99])
    ax.tripcolor(*xy.T, values, shading="gouraud", cmap="gray", vmin=low, vmax=high)
    ax.set_aspect("equal")
    # Leave room for leader lines above and below narrow symmetry wedges.
    width, height = np.ptp(xy, axis=0)
    ax.margins(x=0.1, y=max(0.1, 0.16 * width / height) if annotate else 0.1)
    ax.set_axis_off()
    if annotate:
        # Test against great-circle edges in 3D. A straight chord in the
        # projection would exclude unsampled directions on a curved edge.
        boundary = vectors[ConvexHull(xy).vertices]
        normals = np.cross(boundary, np.roll(boundary, -1, axis=0))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        edges = np.unique(normals.round(10), axis=0)
        inside = np.all(directions @ edges.T >= -1e-9, axis=1)
        _label_zone_axes(ax, project(directions[inside]), labels[inside])
    return ax


def plot_orientation_zones(
    self,
    azim_elev: Optional[Union[list, tuple, np.ndarray]] = None,
    proj_dir_lattice: Optional[Union[list, tuple, np.ndarray]] = None,
    proj_dir_cartesian: Optional[Union[list, tuple, np.ndarray]] = None,
    tol_den=10,
    marker_size: float = 20,
    plot_zone_axis_labels: bool = True,
    plot_limit: Union[list, tuple, np.ndarray] = np.array([-1.1, 1.1]),
    figsize: Union[list, tuple, np.ndarray] = (8, 8),
    returnfig: bool = False,
):
    """
    3D scatter plot of the structure factors using magnitude^2, i.e. intensity.

    Args:
        azim_elev (array):           az and el angles for plot
        proj_dir_lattice (array):    (3,) projection direction in lattice
        proj_dir_cartesian: (array): (3,) projection direction in cartesian
        tol_den (int):               tolerance for rational index denominator
        dir_proj (float):            projection direction, either [elev azim] or normal vector
                                     Default is mean vector of self.orientation_zone_axis_range rows
        marker_size (float):         size of markers
        plot_zone_axis_labels (bool): plot the zone axis labels
        plot_limit (float):          x y z plot limits, default is [0, 1.05]
        figsize (2 element float):   size scaling of figure axes
        returnfig (bool):            set to True to return figure and axes handles

    Returns:
        fig, ax                     (optional) figure and axes handles
    """

    if azim_elev is not None:
        proj_dir = azim_elev
    elif proj_dir_lattice is not None:
        proj_dir = self.lattice_to_cartesian(proj_dir_lattice)
    elif proj_dir_cartesian is not None:
        proj_dir = proj_dir_cartesian
    else:
        proj_dir = np.mean(self.orientation_zone_axis_range, axis=0)

    if np.size(proj_dir) == 2:
        el = proj_dir[0]
        az = proj_dir[1]
    elif np.size(proj_dir) == 3:
        if proj_dir[0] == 0 and proj_dir[1] == 0:
            el = 90 * np.sign(proj_dir[2])
        else:
            el = (
                np.arctan(proj_dir[2] / np.sqrt(proj_dir[0] ** 2 + proj_dir[1] ** 2))
                * 180
                / np.pi
            )
        az = np.arctan2(proj_dir[1], proj_dir[0]) * 180 / np.pi
    else:
        raise Exception(
            "Projection direction cannot contain " + np.size(proj_dir) + " elements"
        )

    # 3D plotting
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(projection="3d", elev=el, azim=90 - az)

    # Sphere
    # Make data
    u = np.linspace(0, 2 * np.pi, 100)
    v = np.linspace(0, np.pi, 100)
    r = 0.95
    x = r * np.outer(np.cos(u), np.sin(v))
    y = r * np.outer(np.sin(u), np.sin(v))
    z = r * np.outer(np.ones(np.size(u)), np.cos(v))
    # Plot the surface
    ax.plot_surface(
        x,
        y,
        z,
        edgecolor=None,
        color=np.array([1.0, 0.8, 0.0]),
        alpha=0.4,
        antialiased=True,
    )

    # Lines
    r = 0.951
    t = np.linspace(0, 2 * np.pi, 181)
    t0 = np.zeros((181,))
    # z = np.linspace(-2, 2, 100)
    # r = z**2 + 1
    # x = r * np.sin(theta)
    # y = r * np.cos(theta)

    warnings.filterwarnings("ignore", module=r"matplotlib\..*")
    line_params = {"linewidth": 2, "alpha": 0.1, "c": "k"}
    for phi in np.arange(0, 180, 5):
        ax.plot3D(
            np.sin(phi * np.pi / 180) * np.cos(t) * r,
            np.sin(phi * np.pi / 180) * np.sin(t) * r,
            np.cos(phi * np.pi / 180) * r,
            **line_params,
        )

    # plot zone axes
    ax.scatter(
        xs=self.orientation_vecs[:, 1],
        ys=self.orientation_vecs[:, 0],
        zs=self.orientation_vecs[:, 2],
        s=marker_size,
    )

    # zone axis range labels
    if np.abs(self.cell[5] - 120.0) < 1e-6:
        label_0 = self.rational_ind(
            self.lattice_to_hexagonal(
                self.cartesian_to_lattice(self.orientation_zone_axis_range[0, :])
            ),
            tol_den=tol_den,
        )
        label_1 = self.rational_ind(
            self.lattice_to_hexagonal(
                self.cartesian_to_lattice(self.orientation_zone_axis_range[1, :])
            ),
            tol_den=tol_den,
        )
        label_2 = self.rational_ind(
            self.lattice_to_hexagonal(
                self.cartesian_to_lattice(self.orientation_zone_axis_range[2, :])
            ),
            tol_den=tol_den,
        )
    else:
        label_0 = self.rational_ind(
            self.cartesian_to_lattice(self.orientation_zone_axis_range[0, :]),
            tol_den=tol_den,
        )
        label_1 = self.rational_ind(
            self.cartesian_to_lattice(self.orientation_zone_axis_range[1, :]),
            tol_den=tol_den,
        )
        label_2 = self.rational_ind(
            self.cartesian_to_lattice(self.orientation_zone_axis_range[2, :]),
            tol_den=tol_den,
        )

    # # label_0 = self.cartesian_to_crystal(self.orientation_zone_axis_range[0, :])
    # # if self.cartesian_directions:
    # label_0 = self.orientation_zone_axis_range[0, :]
    # # else:
    # #     label_0 = self.cartesian_to_crystal(self.orientation_zone_axis_range[0, :])
    # label_0 = np.round(label_0, decimals=3)
    # label_0 = label_0 / np.min(np.abs(label_0[np.abs(label_0) > 0]))
    # label_0 = np.round(label_0, decimals=3)

    if self.orientation_full is False and self.orientation_half is False:
        # # label_1 = self.cartesian_to_crystal(
        # #     self.orientation_zone_axis_range[1, :]
        # #     )
        # # if self.cartesian_directions:
        # label_1 = self.orientation_zone_axis_range[1, :]
        # # else:
        # #     label_1 = self.cartesian_to_crystal(self.orientation_zone_axis_range[1, :])
        # label_1 = np.round(label_1 * 1e3) * 1e-3
        # label_1 = label_1 / np.min(np.abs(label_1[np.abs(label_1) > 0]))
        # label_1 = np.round(label_1 * 1e3) * 1e-3

        # # label_2 = self.cartesian_to_crystal(
        # #     self.orientation_zone_axis_range[2, :]
        # # )
        # # if self.cartesian_directions:
        # label_2 = self.orientation_zone_axis_range[2, :]
        # # else:
        # #     label_2 = self.cartesian_to_crystal(self.orientation_zone_axis_range[2, :])

        # label_2 = np.round(label_2 * 1e3) * 1e-3
        # label_2 = label_2 / np.min(np.abs(label_2[np.abs(label_2) > 0]))
        # label_2 = np.round(label_2 * 1e3) * 1e-3

        inds = np.array(
            [
                0,
                self.orientation_num_zones - self.orientation_zone_axis_steps - 1,
                self.orientation_num_zones - 1,
            ]
        )
    else:
        inds = np.array([0])

    ax.scatter(
        xs=self.orientation_vecs[inds, 1] * 1.02,
        ys=self.orientation_vecs[inds, 0] * 1.02,
        zs=self.orientation_vecs[inds, 2] * 1.02,
        s=marker_size * 8,
        linewidth=2,
        marker="o",
        edgecolors="r",
        alpha=1,
        zorder=10,
    )

    if plot_zone_axis_labels:
        text_scale_pos = 1.2
        text_params = {
            "va": "center",
            "family": "sans-serif",
            "fontweight": "normal",
            "color": "k",
            "size": 16,
        }
        # 'ha': 'center',
        ax.text(
            self.orientation_vecs[inds[0], 1] * text_scale_pos,
            self.orientation_vecs[inds[0], 0] * text_scale_pos,
            self.orientation_vecs[inds[0], 2] * text_scale_pos,
            label_0,
            None,
            zorder=11,
            ha="center",
            **text_params,
        )
        if self.orientation_full is False and self.orientation_half is False:
            ax.text(
                self.orientation_vecs[inds[1], 1] * text_scale_pos,
                self.orientation_vecs[inds[1], 0] * text_scale_pos,
                self.orientation_vecs[inds[1], 2] * text_scale_pos,
                label_1,
                None,
                zorder=12,
                ha="center",
                **text_params,
            )
            ax.text(
                self.orientation_vecs[inds[2], 1] * text_scale_pos,
                self.orientation_vecs[inds[2], 0] * text_scale_pos,
                self.orientation_vecs[inds[2], 2] * text_scale_pos,
                label_2,
                None,
                zorder=13,
                ha="center",
                **text_params,
            )

    # ax.scatter(
    #     xs=self.g_vec_all[0,:],
    #     ys=self.g_vec_all[1,:],
    #     zs=self.g_vec_all[2,:],
    #     s=scale_markers*self.struct_factors_int)

    # axes limits
    ax.axes.set_xlim3d(left=plot_limit[0], right=plot_limit[1])
    ax.axes.set_ylim3d(bottom=plot_limit[0], top=plot_limit[1])
    ax.axes.set_zlim3d(bottom=plot_limit[0], top=plot_limit[1])
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    # ax.setxticklabels([])
    # fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    # plt.gca().invert_yaxis()
    ax.view_init(elev=el, azim=90 - az)

    plt.show()

    if returnfig:
        return fig, ax


def plot_orientation_plan(
    self,
    index_plot: int = 0,
    zone_axis_lattice: Optional[np.ndarray] = None,
    zone_axis_cartesian: Optional[np.ndarray] = None,
    figsize: Union[list, tuple, np.ndarray] = (14, 6),
    returnfig: bool = False,
):
    """
    3D scatter plot of the structure factors using magnitude^2,
    i.e. intensity.

    Args:
        index_plot (int):           which index slice to plot
        zone_axis_plot (3 element float): which zone axis slice to plot
        figsize (2 element float):  size scaling of figure axes
        returnfig (bool):           set to True to return figure and axes handles

    Returns:
        fig, ax                     (optional) figure and axes handles
    """

    # Determine which index to plot if zone_axis_plot is specified
    if zone_axis_lattice is not None or zone_axis_cartesian is not None:
        orientation_matrix = self.parse_orientation(
            zone_axis_lattice=zone_axis_lattice,
            proj_x_lattice=None,
            zone_axis_cartesian=zone_axis_cartesian,
            proj_x_cartesian=None,
        )
        index_plot = np.argmin(
            np.sum(np.abs(self.orientation_vecs - orientation_matrix[:, 2]), axis=1)
        )

    # if zone_axis_plot is not None:
    #     zone_axis_plot = np.array(zone_axis_plot, dtype="float")
    #     zone_axis_plot = zone_axis_plot / np.linalg.norm(zone_axis_plot)

    #     if not self.cartesian_directions:
    #         print(np.round(zone_axis_plot,decimals=6))
    #         zone_axis_plot = self.crystal_to_cartesian(zone_axis_plot)
    #         print(np.round(zone_axis_plot,decimals=6))

    #     index_plot = np.argmin(
    #         np.sum((self.orientation_vecs - zone_axis_plot) ** 2, axis=1)
    #     )
    #     print("Orientation plan index " + str(index_plot))

    # initialize figure
    fig, ax = plt.subplots(1, 2, figsize=figsize)

    # Generate and plot diffraction pattern
    k_x_y_range = np.array([1, 1]) * self.k_max * 1.2
    bragg_peaks = self.generate_diffraction_pattern(
        orientation_matrix=self.orientation_rotation_matrices[index_plot, :],
        sigma_excitation_error=self.orientation_kernel_size / 3,
        precession_angle_degrees=self.orientation_precession_angle_degrees,
    )

    plot_diffraction_pattern(
        bragg_peaks,
        figsize=(figsize[1], figsize[1]),
        plot_range_kx_ky=k_x_y_range,
        # scale_markers=10,
        # shift_labels=0.10,
        input_fig_handle=[fig, ax],
    )

    # Plot orientation plan
    # if self.orientation_corr_2D_method:
    #     im_plot = np.vstack((
    #         np.real(np.fft.ifft(self.orientation_ref[index_plot, :, :], axis=1)
    #     ).astype("float"),
    #         np.real(np.fft.ifft(self.orientation_ref_perp[index_plot, :, :], axis=1)
    #     ).astype("float"))) / self.orientation_ref_max

    #     # im_plot = np.vstack((
    #     #     np.real(np.fft.ifft(self.orientation_ref[index_plot, :, :], axis=1)
    #     # ).astype("float"),
    #     #     self.orientation_ref_perp[index_plot, :, :])) / self.orientation_ref_max
    # else:
    # im_plot = self.orientation_ref[index_plot, :, :] / self.orientation_ref_max
    if self.CUDA:
        im_plot = (
            np.real(
                np.fft.ifft(self.orientation_ref[index_plot, :, :].get(), axis=1)
            ).astype("float")
            / self.orientation_ref_max
        )
    else:
        im_plot = (
            np.real(np.fft.ifft(self.orientation_ref[index_plot, :, :], axis=1)).astype(
                "float"
            )
            / self.orientation_ref_max
        )

    # coordinates
    x = self.orientation_gamma * 180 / np.pi
    # if self.orientation_corr_2D_method:
    #     y = np.arange(2*np.size(self.orientation_shell_radii))
    # else:
    y = np.arange(np.size(self.orientation_shell_radii))
    dx = (x[1] - x[0]) / 2.0
    dy = (y[1] - y[0]) / 2.0
    extent = [x[0] - dx, x[-1] + dx, y[-1] + dy, y[0] - dy]

    im = ax[1].imshow(
        im_plot,
        cmap="inferno",
        vmin=0.0,
        vmax=0.5,
        extent=extent,
        aspect="auto",
        interpolation="none",
    )
    fig.colorbar(im)
    ax[1].xaxis.tick_top()
    ax[1].set_xticks(np.arange(0, 360 + 90, 90))
    ax[1].set_ylabel("Radial Index", size=20)
    # if self.orientation_corr_2D_method:
    #     t0 = np.arange(0,np.size(self.orientation_shell_radii),10)
    #     t1 = t0 + np.size(self.orientation_shell_radii)
    #     ax[1].set_yticks(np.hstack((t0,t1)))
    #     ax[1].set_yticklabels(np.hstack((t0,t0)))

    # Add text label
    zone_axis_fit = self.orientation_vecs[index_plot, :]
    zone_axis_fit = zone_axis_fit / np.linalg.norm(zone_axis_fit)
    sub = np.abs(zone_axis_fit) > 0
    scale = np.min(np.abs(zone_axis_fit[sub]))
    if scale > 0.14:
        zone_axis_fit = zone_axis_fit / scale

    temp = np.round(zone_axis_fit, decimals=2)
    ax[0].text(
        -k_x_y_range[0] * 0.95,
        -k_x_y_range[1] * 0.95,
        "[" + str(temp[0]) + ", " + str(temp[1]) + ", " + str(temp[2]) + "]",
        size=18,
        va="top",
    )

    # plt.tight_layout()
    plt.show()

    if returnfig:
        return fig, ax


def plot_diffraction_pattern(
    bragg_peaks: PointList,
    bragg_peaks_compare: PointList = None,
    scale_markers: float = 500,
    scale_markers_compare: Optional[float] = None,
    power_markers: float = 1,
    power_markers_compare: float = 1,
    color=(0.0, 0.0, 0.0),
    color_compare=None,
    facecolor=None,
    facecolor_compare=(0.0, 0.7, 1.0),
    edgecolor=None,
    edgecolor_compare=None,
    linewidth=1,
    linewidth_compare=1,
    marker="+",
    marker_compare="o",
    plot_range_kx_ky: Optional[Union[list, tuple, np.ndarray]] = None,
    add_labels: bool = True,
    shift_labels: float = 0.08,
    shift_marker: float = 0.005,
    min_marker_size: float = 1e-6,
    max_marker_size: float = 1000,
    show_axes: bool = True,
    figsize: Union[list, tuple, np.ndarray] = (12, 6),
    returnfig: bool = False,
    input_fig_handle=None,
):
    """
    2D scatter plot of the Bragg peaks

    Args:
        bragg_peaks (PointList):        numpy array containing ('qx', 'qy', 'intensity', 'h', 'k', 'l')
        bragg_peaks_compare(PointList): numpy array containing ('qx', 'qy', 'intensity')
        scale_markers (float):          size scaling for markers
        scale_markers_compare (float):  size scaling for markers of comparison
        power_markers (float):          power law scaling for marks (default is 1, i.e. amplitude)
        plot_range_kx_ky (float):       2 element numpy vector giving the plot range
        add_labels (bool):              flag to add hkl labels to peaks
        min_marker_size (float):        minimum marker size for the comparison peaks
        max_marker_size (float):        maximum marker size for the comparison peaks
        figsize (2 element float):      size scaling of figure axes
        returnfig (bool):               set to True to return figure and axes handles
        input_fig_handle (fig,ax)       Tuple containing a figure / axes handle for the plot.
    """

    # 2D plotting
    if input_fig_handle is None:
        # fig = plt.figure(figsize=figsize)
        # ax = fig.add_subplot()
        fig, ax = plt.subplots(1, 1, figsize=figsize)
    else:
        fig = input_fig_handle[0]
        ax_parent = input_fig_handle[1]
        ax = ax_parent[0]

    if power_markers == 2:
        marker_size = scale_markers * bragg_peaks.data["intensity"]
    else:
        marker_size = scale_markers * (bragg_peaks.data["intensity"] ** power_markers)

    # Apply marker size limits to primary plot
    marker_size = np.clip(marker_size, min_marker_size, max_marker_size)

    if bragg_peaks_compare is None:
        ax.scatter(
            bragg_peaks.data["qy"], bragg_peaks.data["qx"], s=marker_size, facecolor="k"
        )
    else:
        if scale_markers_compare is None:
            scale_markers_compare = scale_markers

        if power_markers == 2:
            marker_size_compare = np.clip(
                scale_markers_compare * bragg_peaks_compare.data["intensity"],
                min_marker_size,
                max_marker_size,
            )
        else:
            marker_size_compare = np.clip(
                scale_markers_compare
                * (bragg_peaks_compare.data["intensity"] ** power_markers),
                min_marker_size,
                max_marker_size,
            )

        ax.scatter(
            bragg_peaks_compare.data["qy"],
            bragg_peaks_compare.data["qx"],
            s=marker_size_compare,
            marker=marker_compare,
            facecolor=facecolor_compare,
            edgecolor=edgecolor_compare,
            color=color_compare,
            linewidth=linewidth_compare,
        )
        ax.scatter(
            bragg_peaks.data["qy"],
            bragg_peaks.data["qx"],
            s=marker_size,
            marker=marker,
            facecolor=facecolor,
            edgecolor=edgecolor,
            color=color,
            linewidth=linewidth,
        )

    if show_axes:
        ax.set_xlabel("$q_y$ [Å$^{-1}$]")
        ax.set_ylabel("$q_x$ [Å$^{-1}$]")
    else:
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)

    if plot_range_kx_ky is not None:
        plot_range_kx_ky = np.array(plot_range_kx_ky)
        if plot_range_kx_ky.ndim == 0:
            plot_range_kx_ky = np.array((plot_range_kx_ky, plot_range_kx_ky))
        ax.set_xlim((-plot_range_kx_ky[0], plot_range_kx_ky[0]))
        ax.set_ylim((-plot_range_kx_ky[1], plot_range_kx_ky[1]))
    else:
        k_range = 1.05 * np.sqrt(
            np.max(bragg_peaks.data["qx"] ** 2 + bragg_peaks.data["qy"] ** 2)
        )
        ax.set_xlim((-k_range, k_range))
        ax.set_ylim((-k_range, k_range))

    ax.invert_yaxis()
    ax.set_box_aspect(1)
    ax.xaxis.tick_top()

    # Labels for all peaks
    if add_labels is True:
        text_params = {
            "ha": "center",
            "va": "center",
            "family": "sans-serif",
            "fontweight": "normal",
            "color": "r",
            "size": 10,
        }

        def overline(x):
            return str(x) if x >= 0 else (r"\overline{" + str(np.abs(x)) + "}")

        for a0 in range(bragg_peaks.data.shape[0]):
            h = bragg_peaks.data["h"][a0]
            k = bragg_peaks.data["k"][a0]
            l = bragg_peaks.data["l"][a0]

            ax.text(
                bragg_peaks.data["qy"][a0],
                bragg_peaks.data["qx"][a0]
                - shift_labels
                - shift_marker * np.sqrt(marker_size[a0]),
                "$" + overline(h) + overline(k) + overline(l) + "$",
                **text_params,
            )

    # Force plot to have 1:1 aspect ratio
    ax.set_aspect("equal")

    if input_fig_handle is None:
        plt.show()

    if returnfig:
        return fig, ax


def plot_orientation_maps(
    self,
    orientation_map=None,
    orientation_ind: int = 0,
    mask=None,
    dir_in_plane_degrees: float = 0.0,
    corr_range: np.ndarray = np.array([0, 5]),
    corr_normalize: bool = True,
    show_legend: bool = True,
    scale_legend: bool = None,
    legend_hist: bool = False,
    scale_hist: float = 2,
    figsize: Union[list, tuple, np.ndarray] = (16, 5),
    figbound: Union[list, tuple, np.ndarray] = (0.01, 0.005),
    show_axes: bool = True,
    camera_dist=None,
    plot_limit=None,
    plot_layout=0,
    swap_axes_xy_limits=False,
    crop_range=None,
    figax=None,
    returnfig: bool = False,
    progress_bar=False,
):
    """
    Plot the orientation maps.

    Args:
        orientation_map (OrientationMap):   Class containing orientation matrices, correlation values, etc.
                                            Optional - can reference internally stored OrientationMap.
        orientation_ind (int):              Which orientation match to plot if num_matches > 1
        mask (np.array):                    Manually apply a mask
        dir_in_plane_degrees (float):       In-plane angle to plot in degrees.  Default is 0 / x-axis / vertical down.
        corr_range (np.ndarray):            Correlation intensity range for the plot
        corr_normalize (bool):              If true, set mean correlation to 1.
        show_legend (bool):                 Show the legend
        scale_legend (float):               2 elements, x and y scaling of legend panel
        legend_hist(bool):                  If True, adds histogram of detected orientations to legend
        scale_hist (float):                 Amount to scale histogram values by
        figsize (array):                    2 elements defining figure size
        figbound (array):                   2 elements defining figure boundary
        show_axes (bool):                   Flag setting whether orienation map axes are visible.
        camera_dist (float):                distance of camera from legend
        plot_limit (array):                 2x3 array defining plot boundaries of legend
        plot_layout (int):                  subplot layout: 0 - 1 row, 3 col
                                                            1 - 3 row, 1 col
        swap_axes_xy_limits (bool):         swap x and y boundaries for legend (not sure why we need this in some cases)
        crop_range (4-tuple):               region to crop for making orientation maps
        figax (matplotlib figure):          figure and axes for plotting (3 axes needed)
        returnfig (bool):                   set to True to return figure and axes handles
        progress_bar (bool):                Enable progressbar when calculating orientation images.

    Returns:
        images_orientation (int):       RGB images
        fig, axs (handles):             Figure and axes handes for the

    NOTE:
        Currently, no symmetry reduction.  Therefore the x and y orientations
        are going to be correct only for [001][011][111] orientation triangle.

    """

    # Inputs
    if orientation_map is None:
        orientation_map = self.orientation_map

    # Legend size
    leg_size = np.array([300, 300], dtype="int")

    # Color of the 3 corners
    color_basis = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.7, 0.0],
            [0.0, 0.3, 1.0],
        ]
    )

    # Generate reflection operators for symmetry reduction
    A_ref = np.zeros((3, 3, 3))
    # A_ref[0] = np.array([
    #     [-1, 0, 0],
    #     [ 0,-1. 0],
    #     [ 0, 0,-1]])
    for a0 in range(3):
        if a0 == 0:
            v = np.cross(
                self.orientation_zone_axis_range[1, :],
                self.orientation_zone_axis_range[0, :],
            )
        elif a0 == 1:
            v = np.cross(
                self.orientation_zone_axis_range[2, :],
                self.orientation_zone_axis_range[1, :],
            )
        elif a0 == 2:
            v = np.cross(
                self.orientation_zone_axis_range[0, :],
                self.orientation_zone_axis_range[2, :],
            )
        v = v / np.linalg.norm(v)

        A_ref[a0] = np.array(
            [
                [1 - 2 * v[0] ** 2, -2 * v[0] * v[1], -2 * v[0] * v[2]],
                [-2 * v[0] * v[1], 1 - 2 * v[1] ** 2, -2 * v[1] * v[2]],
                [-2 * v[0] * v[2], -2 * v[1] * v[2], 1 - 2 * v[2] ** 2],
            ]
        )

    # init
    dir_in_plane = np.deg2rad(dir_in_plane_degrees)
    ct = np.cos(dir_in_plane)
    st = np.sin(dir_in_plane)

    rgb_x = np.zeros((orientation_map.num_x, orientation_map.num_y, 3))
    rgb_z = np.zeros((orientation_map.num_x, orientation_map.num_y, 3))

    if self.pointgroup.get_crystal_system() == "monoclinic":
        basis_x = np.zeros((orientation_map.num_x, orientation_map.num_y, 6))
        # basis_y = np.zeros((orientation_map.num_x, orientation_map.num_y, 4))
        basis_z = np.zeros((orientation_map.num_x, orientation_map.num_y, 6))
        # Basis for fitting orientation projections
        A = np.linalg.inv(self.orientation_zone_axis_range).T
        A = np.hstack((A, -A))

        # Testing
        # print(np.round(self.orientation_zone_axis_range))
        # print()
        # d = np.array((-1,0,0))
        # s = nnls(A,d)[0]
        # print(np.round(s,3))

    else:
        basis_x = np.zeros((orientation_map.num_x, orientation_map.num_y, 3))
        basis_y = np.zeros((orientation_map.num_x, orientation_map.num_y, 3))
        basis_z = np.zeros((orientation_map.num_x, orientation_map.num_y, 3))
        # Basis for fitting orientation projections
        A = np.linalg.inv(self.orientation_zone_axis_range).T

    # Correlation or manual masking
    if mask is None:
        corr = orientation_map.corr[:, :, orientation_ind]
        if corr_normalize:
            corr = corr / np.mean(corr)
        mask = (corr - corr_range[0]) / (corr_range[1] - corr_range[0])
        mask = np.clip(mask, 0, 1)

    self.mask_corr = mask

    # Generate images
    for rx, ry in tqdmnd(
        orientation_map.num_x,
        orientation_map.num_y,
        desc="Generating orientation maps",
        unit=" PointList",
        disable=not progress_bar,
    ):
        if self.pointgroup.get_crystal_system() == "monoclinic":
            dir_x = (
                orientation_map.matrix[rx, ry, orientation_ind, :, 0] * ct
                + orientation_map.matrix[rx, ry, orientation_ind, :, 1] * st
            )
            dir_z = orientation_map.matrix[rx, ry, orientation_ind, :, 2]
            basis_x[rx, ry, :] = nnls(A, dir_x)[0]
            basis_z[rx, ry, :] = nnls(A, dir_z)[0]

        else:
            if self.pymatgen_available:
                basis_x[rx, ry, :] = (
                    A @ orientation_map.family[rx, ry, orientation_ind, :, 0]
                )
                basis_y[rx, ry, :] = (
                    A @ orientation_map.family[rx, ry, orientation_ind, :, 1]
                )
                basis_x[rx, ry, :] = basis_x[rx, ry, :] * ct + basis_y[rx, ry, :] * st

                basis_z[rx, ry, :] = (
                    A @ orientation_map.family[rx, ry, orientation_ind, :, 2]
                )
            else:
                basis_z[rx, ry, :] = (
                    A @ orientation_map.matrix[rx, ry, orientation_ind, :, 2]
                )
    basis_x = np.clip(basis_x, 0, 1)
    basis_z = np.clip(basis_z, 0, 1)
    self.basis_z = basis_z
    self.A = A

    # Convert to RGB images
    basis_x_max = np.max(basis_x, axis=2)
    sub = basis_x_max > 0
    basis_x_scale = basis_x * mask[:, :, None]
    basis_x_scale_binary = basis_x * (mask > 0)[:, :, None]
    if self.pointgroup.get_crystal_system() == "monoclinic":
        rgb_x = (
            basis_x_scale[:, :, 0][:, :, None] * np.array((1, 1, 1))[None, None, :]
            + basis_x_scale[:, :, 1][:, :, None] * color_basis[2, :][None, None, :]
            + basis_x_scale[:, :, 2][:, :, None] * color_basis[1, :][None, None, :]
            + basis_x_scale[:, :, 3][:, :, None] * np.array((1, 1, 1))[None, None, :]
            + basis_x_scale[:, :, 4][:, :, None] * color_basis[2, :][None, None, :]
            + basis_x_scale[:, :, 5][:, :, None] * color_basis[0, :][None, None, :]
        )
    else:
        for a0 in range(3):
            basis_x_scale[:, :, a0][sub] /= basis_x_max[sub]
            basis_x_scale[:, :, a0][np.logical_not(sub)] = 0
            basis_x_scale_binary[:, :, a0][sub] /= basis_x_max[sub]
            basis_x_scale_binary[:, :, a0][np.logical_not(sub)] = 0
        rgb_x = (
            basis_x_scale[:, :, 0][:, :, None] * color_basis[0, :][None, None, :]
            + basis_x_scale[:, :, 1][:, :, None] * color_basis[1, :][None, None, :]
            + basis_x_scale[:, :, 2][:, :, None] * color_basis[2, :][None, None, :]
        )

    basis_z_max = np.max(basis_z, axis=2)
    sub = basis_z_max > 0
    basis_z_scale = basis_z * mask[:, :, None]
    basis_z_scale_binary = basis_z * (mask > 0)[:, :, None]
    if self.pointgroup.get_crystal_system() == "monoclinic":
        rgb_z = (
            basis_z_scale[:, :, 0][:, :, None] * np.array((1, 1, 1))[None, None, :]
            + basis_z_scale[:, :, 1][:, :, None] * color_basis[2, :][None, None, :]
            + basis_z_scale[:, :, 2][:, :, None] * color_basis[1, :][None, None, :]
            + basis_z_scale[:, :, 3][:, :, None] * np.array((1, 1, 1))[None, None, :]
            + basis_z_scale[:, :, 4][:, :, None] * color_basis[2, :][None, None, :]
            + basis_z_scale[:, :, 5][:, :, None] * color_basis[0, :][None, None, :]
        )
    else:
        for a0 in range(3):
            basis_z_scale[:, :, a0][sub] /= basis_z_max[sub]
            basis_z_scale[:, :, a0][np.logical_not(sub)] = 0
            basis_z_scale_binary[:, :, a0][sub] /= basis_z_max[sub]
            basis_z_scale_binary[:, :, a0][np.logical_not(sub)] = 0
        rgb_z = (
            basis_z_scale[:, :, 0][:, :, None] * color_basis[0, :][None, None, :]
            + basis_z_scale[:, :, 1][:, :, None] * color_basis[1, :][None, None, :]
            + basis_z_scale[:, :, 2][:, :, None] * color_basis[2, :][None, None, :]
        )

    rgb_x = np.clip(rgb_x, 0, 1)
    rgb_z = np.clip(rgb_z, 0, 1)
    self.basis_z_scale = basis_z_scale

    # if np.abs(self.cell[4] - 120.0) < 1e-6 or np.abs(self.cell[5] - 120.0) or np.abs(self.cell[6] - 120.0):
    #     label_0 = self.rational_ind(
    #         self.lattice_to_hexagonal(
    #             self.cartesian_to_lattice(self.orientation_zone_axis_range[0, :])
    #         )
    #     )
    #     label_1 = self.rational_ind(
    #         self.lattice_to_hexagonal(
    #             self.cartesian_to_lattice(self.orientation_zone_axis_range[1, :])
    #         )
    #     )
    #     label_2 = self.rational_ind(
    #         self.lattice_to_hexagonal(
    #             self.cartesian_to_lattice(self.orientation_zone_axis_range[2, :])
    #         )
    #     )
    # else:
    #     label_0 = self.rational_ind(
    #         self.cartesian_to_lattice(self.orientation_zone_axis_range[0, :])
    #     )
    #     label_1 = self.rational_ind(
    #         self.cartesian_to_lattice(self.orientation_zone_axis_range[1, :])
    #     )
    #     label_2 = self.rational_ind(
    #         self.cartesian_to_lattice(self.orientation_zone_axis_range[2, :])
    #     )
    # inds_legend = np.array(
    #     [
    #         0,
    #         self.orientation_num_zones - self.orientation_zone_axis_steps - 1,
    #         self.orientation_num_zones - 1,
    #     ]
    # )
    # print(label_0)
    # print(label_1)
    # print(label_2)

    # Legend coordinates
    # TODO - potentially replace approx. coordinates with stereographic projection
    power_radial = 0.9
    num_points = 90 + 1
    r = np.linspace(0, 1, num_points)
    xa, ya = np.meshgrid(np.flip(r), r, indexing="ij")
    if self.pointgroup.get_crystal_system() == "monoclinic":
        xa = np.hstack((xa, xa[:, 1:]))
        ya = np.hstack((ya - 1, ya[:, 1:]))
    ra = np.sqrt(xa**2 + ya**2)
    rmask = np.clip(
        (1 - ra) / (r[1] - r[0]) + 0.5,
        0,
        1,
    )
    # angular range to span - assume zone axis range vectors are normalized
    ta = np.arctan2(xa, ya)  # Note theta direction is opposite from standard
    if self.pointgroup.get_crystal_system() == "monoclinic":
        tspan = np.pi / 2
        tmask = np.ones_like(rmask)
    else:
        tspan = np.arccos(
            np.clip(
                self.orientation_zone_axis_range[1]
                @ self.orientation_zone_axis_range[2],
                0,
                1,
            )
        )
        tmask = np.clip(
            (tspan - ta) / (r[1] - r[0]) + 0.5,
            0,
            1,
        )
    # rscale = 1 - np.clip(1-ra,0,1)**power_radial
    rscale = ra**power_radial
    mask_leg = tmask * rmask

    if self.pointgroup.get_crystal_system() == "monoclinic":
        scale = 1.5

        # Right side coloring
        weight_0 = np.clip(1 - rscale, 0, 1)
        weight_1 = np.clip(ya, 0, 1)
        weight_2 = np.clip(xa, 0, 1)
        weight_total = np.maximum(weight_0 + weight_1 + weight_2, 0) + 1e-8
        weight_0 /= weight_total
        weight_1 /= weight_total
        weight_2 /= weight_total
        weight_0 = np.minimum(weight_0, 1)
        weight_1 = np.minimum(weight_1, 1)
        weight_2 = np.minimum(weight_2, 1)
        weight_max = (weight_0**scale + weight_1**scale + weight_2**scale) ** (
            1 / scale
        ) + 1e-8
        weight_0 /= weight_max
        weight_1 /= weight_max
        weight_2 /= weight_max
        rgb_leg_right = (
            weight_0[:, :, None] * np.array((1.0, 1.0, 1.0))[None, None, :]
            + weight_1[:, :, None] * color_basis[1, :][None, None, :]
            + weight_2[:, :, None] * color_basis[2, :][None, None, :]
        )

        # left side coloring
        weight_0 = np.clip(1 - rscale, 0, 1)
        weight_1 = np.clip(rscale * (ta - tspan) / tspan, 0, 1)
        weight_2 = np.clip(xa, 0, 1)
        weight_total = np.maximum(weight_0 + weight_1 + weight_2, 0) + 1e-8
        weight_0 /= weight_total
        weight_1 /= weight_total
        weight_2 /= weight_total
        weight_0 = np.minimum(weight_0, 1)
        weight_1 = np.minimum(weight_1, 1)
        weight_2 = np.minimum(weight_2, 1)
        weight_max = (weight_0**scale + weight_1**scale + weight_2**scale) ** (
            1 / scale
        ) + 1e-8
        weight_0 /= weight_max
        weight_1 /= weight_max
        weight_2 /= weight_max
        rgb_leg_left = (
            weight_0[:, :, None] * np.array((1.0, 1.0, 1.0))[None, None, :]
            + weight_1[:, :, None] * color_basis[0, :][None, None, :]
            + weight_2[:, :, None] * color_basis[2, :][None, None, :]
        )

        # combined legend
        rgb_leg = np.zeros((num_points, 2 * num_points - 1, 3))
        sub_right = ya >= 0
        sub_left = np.logical_not(sub_right)
        for a0 in range(3):
            rgb_leg[:, :, a0][sub_right] = rgb_leg_right[:, :, a0][sub_right]
            rgb_leg[:, :, a0][sub_left] = rgb_leg_left[:, :, a0][sub_left]

    else:
        weight_0 = np.maximum(1 - rscale, 0)
        weight_1 = np.maximum(rscale * (tspan - ta) / tspan, 0)
        weight_2 = np.maximum(rscale * ta / tspan, 0)
        weight_total = np.maximum(weight_0 + weight_1 + weight_2, 0) + 1e-8
        weight_0 /= weight_total
        weight_1 /= weight_total
        weight_2 /= weight_total
        weight_0 = np.minimum(weight_0, 1)
        weight_1 = np.minimum(weight_1, 1)
        weight_2 = np.minimum(weight_2, 1)

        # Generate rgb legend image
        hkl = (
            weight_0[:, :, None] * self.orientation_zone_axis_range[0][None, None]
            + weight_1[:, :, None] * self.orientation_zone_axis_range[1][None, None]
            + weight_2[:, :, None] * self.orientation_zone_axis_range[2][None, None]
        )
        hkl /= np.linalg.norm(hkl, axis=2)[:, :, None]
        basis_leg = np.zeros((num_points, num_points, 3))
        for rx in range(num_points):
            for ry in range(num_points):
                basis_leg[rx, ry, :] = A @ hkl[rx, ry, :]
        basis_leg_max = np.max(basis_leg, axis=2)
        basis_leg_scale = basis_leg
        for a0 in range(3):
            basis_leg_scale[:, :, a0] /= basis_leg_max
        rgb_leg = (
            basis_leg_scale[:, :, 0][:, :, None] * color_basis[0, :][None, None, :]
            + basis_leg_scale[:, :, 1][:, :, None] * color_basis[1, :][None, None, :]
            + basis_leg_scale[:, :, 2][:, :, None] * color_basis[2, :][None, None, :]
        )

    rgb_leg = np.clip(
        rgb_leg * mask_leg[:, :, None] + (1 - mask_leg[:, :, None]),
        0,
        1,
    )

    # rgb_leg = weight_0
    # w_scale = np.maximum(np.maximum(weight_0, w1), w2)
    # w_scale = 1 - np.exp(-w_scale)
    # w0 = w0 / w_scale
    # w1 = w1 / w_scale
    # w2 = w2 / w_scale
    # im_leg = weight_0[:,:,None] * color_basis[0, :][None,None,:] \
    #     + weight_1[:,:,None] * color_basis[1, :][None,None,:] \
    #     + weight_2[:,:,None] * color_basis[2, :][None,None,:]

    # fig,ax = plt.subplots(1,4,figsize=(12,4))
    # ax[0].imshow(basis_leg[:,:,0])
    # ax[1].imshow(basis_leg[:,:,1])
    # ax[2].imshow(basis_leg[:,:,2])
    # ax[3].imshow(rgb_leg)

    # ax[0].imshow(weight_0)
    # ax[1].imshow(weight_1)
    # ax[2].imshow(weight_2)
    # ax[3].imshow(im_leg)

    # # projection vector
    # cam_dir = np.mean(self.orientation_zone_axis_range, axis=0)
    # cam_dir = cam_dir / np.linalg.norm(cam_dir)
    # az = np.rad2deg(np.arctan2(cam_dir[0], cam_dir[1]))
    # # el = np.rad2deg(np.arccos(cam_dir[2]))
    # el = np.rad2deg(np.arcsin(cam_dir[2]))
    # coloring
    # wx = self.orientation_inds[:, 0] / self.orientation_zone_axis_steps
    # wy = self.orientation_inds[:, 1] / self.orientation_zone_axis_steps
    # w0 = 1 - wx - 0.5 * wy
    # w1 = wx - wy
    # w2 = wy
    # # w0 = 1 - w1/2 - w2/2
    # w_scale = np.maximum(np.maximum(w0, w1), w2)
    # w_scale = 1 - np.exp(-w_scale)
    # w0 = w0 / w_scale
    # w1 = w1 / w_scale
    # w2 = w2 / w_scale
    # rgb_legend = np.clip(
    #     w0[:, None] * color_basis[0, :]
    #     + w1[:, None] * color_basis[1, :]
    #     + w2[:, None] * color_basis[2, :],
    #     0,
    #     1,
    # )

    # plotting frame
    # fig, ax = plt.subplots(1, 3, figsize=figsize)
    if figax is None:
        fig = plt.figure(figsize=figsize)
        if plot_layout == 0:
            ax_x = fig.add_axes([0.0 + figbound[0], 0.0, 0.4 - 2 * +figbound[0], 1.0])
            ax_z = fig.add_axes([0.4 + figbound[0], 0.0, 0.4 - 2 * +figbound[0], 1.0])
            ax_l = fig.add_axes(
                [0.8 + figbound[0], 0.0, 0.2 - 2 * +figbound[0], 1.0],
                # projection="3d",
                # elev=el,
                # azim=az,
            )
        elif plot_layout == 1:
            ax_x = fig.add_axes([0.0, 0.0 + figbound[0], 1.0, 0.4 - 2 * +figbound[0]])
            ax_z = fig.add_axes([0.0, 0.4 + figbound[0], 1.0, 0.4 - 2 * +figbound[0]])
            ax_l = fig.add_axes(
                [0.0, 0.8 + figbound[0], 1.0, 0.2 - 2 * +figbound[0]],
                # projection="3d",
                # elev=el,
                # azim=az,
            )
    else:
        fig = figax[0]
        ax_x = figax[1]
        ax_z = figax[2]
        ax_l = figax[3]

    if crop_range is not None:
        rgb_x = rgb_x[crop_range[0] : crop_range[1], crop_range[2] : crop_range[3]]
        rgb_z = rgb_z[crop_range[0] : crop_range[1], crop_range[2] : crop_range[3]]
    # orientation images
    if self.pymatgen_available:
        ax_x.imshow(rgb_x)
    else:
        ax_x.imshow(np.ones_like(rgb_z))
        ax_x.text(
            rgb_z.shape[1] / 2,
            rgb_z.shape[0] / 2 - 10,
            "in-plane orientation",
            fontsize=14,
            horizontalalignment="center",
        )
        ax_x.text(
            rgb_z.shape[1] / 2,
            rgb_z.shape[0] / 2 + 0,
            "for this crystal system",
            fontsize=14,
            horizontalalignment="center",
        )
        ax_x.text(
            rgb_z.shape[1] / 2,
            rgb_z.shape[0] / 2 + 10,
            "requires pymatgen",
            fontsize=14,
            horizontalalignment="center",
        )
    ax_z.imshow(rgb_z)

    # Labels for orientation images
    ax_x.set_title("In-Plane Orientation", size=20)
    ax_z.set_title("Out-of-Plane Orientation", size=20)
    if show_axes is False:
        ax_x.axis("off")
        ax_z.axis("off")

    # Legend
    if show_legend:
        if legend_hist is True:
            A = np.array([0, 0])
            B = np.array([1, 0])
            C = np.array([0.5, np.sqrt(3) / 2])
            vertices = np.array([A, B, C])
            ax_l.scatter(vertices[:, 0], vertices[:, 1], c=color_basis)
            points = []
            colors = []

            for a0 in range(basis_z_scale.shape[0]):
                for a1 in range(basis_z_scale.shape[1]):
                    if mask[a0, a1] > 0:
                        w = basis_z_scale_binary[a0, a1]
                        rgb_z = (
                            w * color_basis[0, :]
                            + w * color_basis[1, :]
                            + w * color_basis[2, :]
                        )
                        colors.append(rgb_z)
                        w = w / np.sum(w)
                        pt = w[0] * A + w[1] * B + w[2] * C
                        points.append(pt)

            points = np.asarray(points)
            colors = np.asarray(colors)

            points_and_colors = np.hstack([points, colors])
            points_and_colors_unique, counts = np.unique(
                points_and_colors, axis=0, return_counts=True
            )

            ax_l.scatter(
                points_and_colors_unique[:, 0],
                points_and_colors_unique[:, 1],
                c=points_and_colors_unique[:, 2:],
                s=counts * scale_hist,
            )

            v0 = self.orientation_zone_axis_range[0, :].copy()
            v0 /= np.max(np.abs(v0))
            v0 = np.round(v0, 2)

            v1 = self.orientation_zone_axis_range[1, :].copy()
            v1 /= np.max(np.abs(v1))
            v1 = np.round(v1, 2)

            v2 = self.orientation_zone_axis_range[2, :].copy()
            v2 /= np.max(np.abs(v2))
            v2 = np.round(v2, 2)

            text_params = {
                "va": "center",
                "family": "sans-serif",
                "fontweight": "normal",
                "color": "k",
                "size": 12,
            }
            shift = 0.15
            ax_l.text(
                A[0],
                A[1] - shift,
                v0,
                ha="center",
                **text_params,
            )

            ax_l.text(
                B[0],
                B[1] - shift,
                v1,
                ha="center",
                **text_params,
            )

            ax_l.text(
                C[0] + shift * 2,
                C[1],
                v2,
                ha="center",
                **text_params,
            )

            ax_l.text(
                C[0],
                C[1] + 0.1,
                "out-of-plane orientation",
                ha="center",
                **text_params,
            )

            A = np.array([0, 1.5])
            B = np.array([1, 1.5])
            C = np.array([0.5, np.sqrt(3) / 2 + 1.5])
            vertices = np.array([A, B, C])
            points = []
            colors = []
            ax_l.scatter(vertices[:, 0], vertices[:, 1], c=color_basis)

            for a0 in range(basis_x_scale_binary.shape[0]):
                for a1 in range(basis_x_scale_binary.shape[1]):
                    if mask[a0, a1] > 0:
                        w = basis_x_scale_binary[a0, a1]
                        rgb_z = (
                            w * color_basis[0, :]
                            + w * color_basis[1, :]
                            + w * color_basis[2, :]
                        )
                        colors.append(rgb_z)
                        w = w / np.sum(w)
                        pt = w[0] * A + w[1] * B + w[2] * C
                        points.append(pt)

            points = np.asarray(points)
            colors = np.asarray(colors)

            points_and_colors = np.hstack([points, colors])
            points_and_colors_unique, counts = np.unique(
                points_and_colors, axis=0, return_counts=True
            )

            ax_l.scatter(
                points_and_colors_unique[:, 0],
                points_and_colors_unique[:, 1],
                c=points_and_colors_unique[:, 2:],
                s=counts * scale_hist,
            )

            v0 = self.orientation_zone_axis_range[0, :].copy()
            v0 /= np.max(np.abs(v0))
            v0 = np.round(v0, 2)

            v1 = self.orientation_zone_axis_range[1, :].copy()
            v1 /= np.max(np.abs(v1))
            v1 = np.round(v1, 2)

            v2 = self.orientation_zone_axis_range[2, :].copy()
            v2 /= np.max(np.abs(v2))
            v2 = np.round(v2, 2)

            text_params = {
                "va": "center",
                "family": "sans-serif",
                "fontweight": "normal",
                "color": "k",
                "size": 12,
            }
            ax_l.text(
                A[0],
                A[1] - shift,
                v0,
                ha="center",
                **text_params,
            )

            ax_l.text(
                B[0],
                B[1] - shift,
                v1,
                ha="center",
                **text_params,
            )

            ax_l.text(
                C[0] + shift * 2,
                C[1],
                v2,
                ha="center",
                **text_params,
            )

            ax_l.text(
                C[0],
                C[1] + 0.1,
                "in-plane orientation",
                ha="center",
                **text_params,
            )

            ax_l.set_aspect("equal")
            ax_l.axis("off")

            ax_l.set_xlim([-0.3, 1.3])
            # ax_l.set_ylim([-0.3, C[1] + 0.3])

        else:
            ax_l.imshow(rgb_leg)

            # Add text labels
            text_scale_pos = 0.1
            text_params = {
                "va": "center",
                "family": "sans-serif",
                "fontweight": "normal",
                "color": "k",
                "size": 12,
            }
            format_labels = "{0:.2g}"

            bound = num_points * 0.25
            shift = num_points * 0.10
            if self.pointgroup.get_crystal_system() == "monoclinic":
                p0 = np.array((1, 1)) * num_points
                p1 = np.array((0, 1)) * num_points
                p2 = np.array((1, 2)) * num_points
                p3 = np.array((1, 0)) * num_points
            else:
                p0 = np.array((1, 0)) * num_points
                p1 = np.array((1, 1)) * num_points
                p2 = (
                    np.array((1 - np.cos(np.pi / 2 - tspan), np.sin(np.pi / 2 - tspan)))
                    * num_points
                )

            if self.pointgroup.get_crystal_system() == "monoclinic":
                v = np.double(self.orientation_zone_axis_range[0, :]).copy()
                v /= np.max(np.abs(v))
                v = np.round(v, 2)
                ax_l.text(
                    p0[1],
                    p0[0] + shift,
                    "["
                    + format_labels.format(v[0])
                    + " "
                    + format_labels.format(v[1])
                    + " "
                    + format_labels.format(v[2])
                    + "]",
                    None,
                    zorder=11,
                    ha="center",
                    **text_params,
                )
                v = np.double(self.orientation_zone_axis_range[1, :]).copy()
                v /= np.max(np.abs(v))
                v = np.round(v, 2)
                ax_l.text(
                    p1[1],
                    p1[0] - shift,
                    "["
                    + format_labels.format(v[0])
                    + " "
                    + format_labels.format(v[1])
                    + " "
                    + format_labels.format(v[2])
                    + "]",
                    None,
                    zorder=11,
                    ha="center",
                    **text_params,
                )
                v = np.double(self.orientation_zone_axis_range[2, :]).copy()
                v /= np.max(np.abs(v))
                v = np.round(v, 2)
                ax_l.text(
                    p2[1],
                    p2[0] + shift,
                    "["
                    + format_labels.format(v[0])
                    + " "
                    + format_labels.format(v[1])
                    + " "
                    + format_labels.format(v[2])
                    + "]",
                    None,
                    zorder=11,
                    ha="center",
                    **text_params,
                )
                v = -1 * np.double(self.orientation_zone_axis_range[2, :].copy()) + 0
                v /= np.max(np.abs(v))
                v = np.round(v, 2)
                ax_l.text(
                    p3[1],
                    p3[0] + shift,
                    "["
                    + format_labels.format(v[0])
                    + " "
                    + format_labels.format(v[1])
                    + " "
                    + format_labels.format(v[2])
                    + "]",
                    None,
                    zorder=11,
                    ha="center",
                    **text_params,
                )
                plt.tight_layout()
            else:
                v = self.orientation_zone_axis_range[0, :].copy()
                v /= np.max(np.abs(v))
                v = np.round(v, 2)
                ax_l.text(
                    p0[1],
                    p0[0] + shift,
                    "["
                    + format_labels.format(v[0])
                    + " "
                    + format_labels.format(v[1])
                    + " "
                    + format_labels.format(v[2])
                    + "]",
                    None,
                    zorder=11,
                    ha="center",
                    **text_params,
                )
                v = self.orientation_zone_axis_range[1, :].copy()
                v /= np.max(np.abs(v))
                v = np.round(v, 2)
                ax_l.text(
                    p1[1],
                    p1[0] + shift,
                    "["
                    + format_labels.format(v[0])
                    + " "
                    + format_labels.format(v[1])
                    + " "
                    + format_labels.format(v[2])
                    + "]",
                    None,
                    zorder=11,
                    ha="center",
                    **text_params,
                )
                v = self.orientation_zone_axis_range[2, :].copy()
                v /= np.max(np.abs(v))
                v = np.round(v, 2)
                ax_l.text(
                    p2[1],
                    p2[0] - shift,
                    "["
                    + format_labels.format(v[0])
                    + " "
                    + format_labels.format(v[1])
                    + " "
                    + format_labels.format(v[2])
                    + "]",
                    None,
                    zorder=11,
                    ha="center",
                    **text_params,
                )

            if self.pointgroup.get_crystal_system() == "monoclinic":
                ax_l.set_xlim((-bound, num_points * 2 - 1 + bound))
            else:
                ax_l.set_xlim((-bound, num_points + bound))
            ax_l.set_ylim((num_points + bound, -bound))
            ax_l.axis("off")
    else:
        ax_l.remove()

    images_orientation = np.zeros((rgb_x.shape[0], rgb_x.shape[1], 3, 2))
    if self.pymatgen_available:
        images_orientation[:, :, :, 0] = rgb_x
    images_orientation[:, :, :, 1] = rgb_z

    if returnfig:
        ax = [ax_x, ax_z, ax_l]
        return images_orientation, fig, ax
    else:
        return images_orientation


def plot_fiber_orientation_maps(
    self,
    orientation_map,
    orientation_ind: int = 0,
    symmetry_order: int = None,
    symmetry_mirror: bool = False,
    dir_in_plane_degrees: float = 0.0,
    corr_range: np.ndarray = np.array([0, 2]),
    corr_normalize: bool = True,
    show_axes: bool = True,
    medfilt_size: int = None,
    cmap_out_of_plane: str = "plasma",
    leg_size: int = 200,
    figsize: Union[list, tuple, np.ndarray] = (12, 8),
    figbound: Union[list, tuple, np.ndarray] = (0.005, 0.04),
    returnfig: bool = False,
):
    """
    Generate and plot the orientation maps from fiber texture plots.

    Args:
        orientation_map (OrientationMap):   Class containing orientation matrices, correlation values, etc.
        orientation_ind (int):              Which orientation match to plot if num_matches > 1
        dir_in_plane_degrees (float):       Reference in-plane angle (degrees).  Default is 0 / x-axis / vertical down.
        corr_range (np.ndarray):            Correlation intensity range for the plot
        corr_normalize (bool):              If true, set mean correlation to 1.
        show_axes (bool):                   Flag setting whether orienation map axes are visible.
        figsize (array):                    2 elements defining figure size
        figbound (array):                   2 elements defining figure boundary
        returnfig (bool):                   set to True to return figure and axes handles

    Returns:
        images_orientation (int):       RGB images
        fig, axs (handles):             Figure and axes handes for the

    NOTE:
        Currently, no symmetry reduction.  Therefore the x and y orientations
        are going to be correct only for [001][011][111] orientation triangle.

    """

    # angular colormap
    basis = np.array(
        [
            [1.0, 0.2, 0.2],
            [1.0, 0.7, 0.0],
            [0.0, 0.8, 0.0],
            [0.0, 0.8, 1.0],
            [0.2, 0.4, 1.0],
            [0.9, 0.2, 1.0],
        ]
    )

    # Correlation masking
    corr = orientation_map.corr[:, :, orientation_ind]
    if corr_normalize:
        corr = corr / np.mean(corr)
    if medfilt_size is not None:
        corr = medfilt(corr, medfilt_size)
    mask = (corr - corr_range[0]) / (corr_range[1] - corr_range[0])
    mask = np.clip(mask, 0, 1)

    # Get symmetry
    if symmetry_order is None:
        symmetry_order = np.round(360.0 / self.orientation_fiber_angles[1])
    elif symmetry_mirror:
        symmetry_order = 2 * symmetry_order

    # Generate out-of-plane orientation signal
    ang_op = orientation_map.angles[:, :, orientation_ind, 1]
    if self.orientation_fiber_angles[0] > 0:
        sig_op = ang_op / np.deg2rad(self.orientation_fiber_angles[0])
    else:
        sig_op = ang_op
    if medfilt_size is not None:
        sig_op = medfilt(sig_op, medfilt_size)

    # Generate in-plane orientation signal
    ang_ip = (
        orientation_map.angles[:, :, orientation_ind, 0]
        + orientation_map.angles[:, :, orientation_ind, 2]
    )
    sig_ip = np.mod((symmetry_order / (2 * np.pi)) * ang_ip, 1.0)
    if symmetry_mirror:
        sub = np.sin((symmetry_order / 2) * ang_ip) < 0
        sig_ip[sub] = np.mod(-sig_ip[sub], 1)
    sig_ip = np.mod(sig_ip - (dir_in_plane_degrees / 360.0 * symmetry_order), 1.0)
    if medfilt_size is not None:
        sig_ip = medfilt(sig_ip, medfilt_size)

    # out-of-plane RGB images
    # im_op = plt.cm.blues(sig_op)
    cmap = plt.get_cmap(cmap_out_of_plane)
    im_op = cmap(sig_op)
    im_op = np.delete(im_op, 3, axis=2)
    im_op = im_op * mask[:, :, None]

    # in-plane image
    im_ip = np.zeros((sig_ip.shape[0], sig_ip.shape[1], 3))
    for a0 in range(basis.shape[0]):
        weight = np.maximum(
            1
            - np.abs(np.mod(sig_ip - a0 / basis.shape[0] + 0.5, 1.0) - 0.5)
            * basis.shape[0],
            0,
        )
        im_ip += basis[a0, :][None, None, :] * weight[:, :, None]
    im_ip = np.clip(im_ip, 0, 1)
    im_ip = im_ip * mask[:, :, None]

    # draw in-plane legends
    r = np.arange(leg_size) - leg_size / 2 + 0.5
    ya, xa = np.meshgrid(r, r)
    ra = np.sqrt(xa**2 + ya**2)
    ta = np.arctan2(ya, xa)
    sig_leg = np.mod((symmetry_order / (2 * np.pi)) * ta, 1.0)
    if symmetry_mirror:
        sub = np.sin((symmetry_order / 2) * ta) < 0
        sig_leg[sub] = np.mod(-sig_leg[sub], 1)
    # leg_ip =
    im_ip_leg = np.zeros((leg_size, leg_size, 3))
    for a0 in range(basis.shape[0]):
        weight = np.maximum(
            1
            - np.abs(np.mod(sig_leg - a0 / basis.shape[0] + 0.5, 1.0) - 0.5)
            * basis.shape[0],
            0,
        )
        im_ip_leg += basis[a0, :][None, None, :] * weight[:, :, None]
    im_ip_leg = np.clip(im_ip_leg, 0, 1)
    mask = np.clip(leg_size / 2 - ra + 0.5, 0, 1) * np.clip(
        ra - leg_size / 4 + 0.5, 0, 1
    )
    im_ip_leg = im_ip_leg * mask[:, :, None] + (1 - mask)[:, :, None]

    # t = np.linspace(0,2*np.pi,1001)
    # y = np.mod((symmetry_order/(2*np.pi))*t,1.0)
    # if symmetry_mirror:
    #     sub = np.sin((symmetry_order/2)*t) < 0
    #     y[sub] = np.mod(-y[sub],1)

    # plotting frame
    # fig, ax = plt.subplots(1, 3, figsize=figsize)
    fig = plt.figure(figsize=figsize)

    ax_ip = fig.add_axes(
        [
            0.0 + figbound[0],
            0.25 + figbound[1],
            0.5 - 2 * +figbound[0],
            0.75 - figbound[1],
        ]
    )
    ax_op = fig.add_axes(
        [
            0.5 + figbound[0],
            0.25 + figbound[1],
            0.5 - 2 * +figbound[0],
            0.75 - figbound[1],
        ]
    )

    ax_ip_l = fig.add_axes(
        [
            0.1 + figbound[0],
            0.0 + figbound[1],
            0.3 - 2 * +figbound[0],
            0.25 - figbound[1],
        ]
    )
    ax_op_l = fig.add_axes(
        [
            0.6 + figbound[0],
            0.0 + figbound[1],
            0.3 - 2 * +figbound[0],
            0.25 - figbound[1],
        ]
    )

    # in-plane
    ax_ip.imshow(im_ip)
    ax_ip.set_title("In-Plane Rotation", size=16)

    # out of plane
    if self.orientation_fiber_angles[0] > 0:
        ax_op.imshow(im_op)
        ax_op.set_title("Out-of-Plane Tilt", size=16)
    else:
        ax_op.axis("off")

    if show_axes is False:
        ax_ip.axis("off")
        ax_op.axis("off")

    # in plane legend
    ax_ip_l.imshow(im_ip_leg)
    ax_ip_l.set_axis_off()

    # out of plane legend
    if self.orientation_fiber_angles[0] > 0:
        t = np.tile(
            np.linspace(0, 1, leg_size, endpoint=True),
            (np.round(leg_size / 10).astype("int"), 1),
        )
        im_op_leg = cmap(t)
        im_op_leg = np.delete(im_op_leg, 3, axis=2)
        ax_op_l.imshow(im_op_leg)
        ax_op_l.set_yticks([])

        ticks = [
            np.round(leg_size * 0.0),
            np.round(leg_size * 0.25),
            np.round(leg_size * 0.5),
            np.round(leg_size * 0.75),
            np.round(leg_size * 1.0),
        ]
        labels = [
            str(np.round(self.orientation_fiber_angles[0] * 0.00)) + "$\\degree$",
            str(np.round(self.orientation_fiber_angles[0] * 0.25)) + "$\\degree$",
            str(np.round(self.orientation_fiber_angles[0] * 0.50)) + "$\\degree$",
            str(np.round(self.orientation_fiber_angles[0] * 0.75)) + "$\\degree$",
            str(np.round(self.orientation_fiber_angles[0] * 1.00)) + "$\\degree$",
        ]
        ax_op_l.set_xticks(ticks)
        ax_op_l.set_xticklabels(labels)
    else:
        ax_op_l.axis("off")

    images_orientation = np.zeros((orientation_map.num_x, orientation_map.num_y, 3, 2))
    images_orientation[:, :, :, 0] = im_ip
    images_orientation[:, :, :, 1] = im_op

    if returnfig:
        ax = [ax_ip, ax_op, ax_ip_l, ax_op_l]
        return images_orientation, fig, ax
    else:
        return images_orientation


def plot_clusters(
    self,
    area_min=2,
    outline_grains=True,
    outline_thickness=1,
    fill_grains=0.25,
    smooth_grains=1.0,
    cmap="viridis",
    figsize=(8, 8),
    returnfig=False,
):
    """
    Plot the clusters as an image.

    Parameters
    --------
    area_min: int (optional)
        Min cluster size to include, in units of probe positions.
    outline_grains: bool (optional)
        Set to True to draw grains with outlines
    outline_thickness: int (optional)
        Thickenss of the grain outline
    fill_grains: float (optional)
        Outlined grains are filled with this value in pixels.
    smooth_grains: float (optional)
        Grain boundaries are smoothed by this value in pixels.
    figsize: tuple
        Size of the figure panel
    returnfig: bool
        Setting this to true returns the figure and axis handles

    Returns
    --------
    fig, ax (optional)
        Figure and axes handles

    """

    # init
    im_plot = np.zeros(
        (
            self.orientation_map.num_x,
            self.orientation_map.num_y,
        )
    )
    im_grain = np.zeros(
        (
            self.orientation_map.num_x,
            self.orientation_map.num_y,
        ),
        dtype="bool",
    )

    # make plotting image

    for a0 in range(self.cluster_sizes.shape[0]):
        if self.cluster_sizes[a0] >= area_min:
            if outline_grains:
                from skimage.morphology import erosion

                im_grain[:] = False
                im_grain[
                    self.cluster_inds[a0][0, :],
                    self.cluster_inds[a0][1, :],
                ] = True

                im_dist = distance_transform_edt(
                    erosion(
                        np.invert(im_grain), footprint=np.ones((3, 3), dtype="bool")
                    )
                ) - distance_transform_edt(im_grain)
                im_dist = gaussian_filter(im_dist, sigma=smooth_grains, mode="nearest")
                im_add = np.exp(im_dist**2 / (-0.5 * outline_thickness**2))

                if fill_grains > 0:
                    im_dist = distance_transform_edt(
                        erosion(
                            np.invert(im_grain), footprint=np.ones((3, 3), dtype="bool")
                        )
                    )
                    im_dist = gaussian_filter(
                        im_dist, sigma=smooth_grains, mode="nearest"
                    )
                    im_add += fill_grains * np.exp(
                        im_dist**2 / (-0.5 * outline_thickness**2)
                    )

                # im_add = 1 - np.exp(
                #     distance_transform_edt(im_grain)**2 \
                #     / (-2*outline_thickness**2))
                im_plot += im_add
                # im_plot = np.minimum(im_plot, im_add)
            else:
                # xg,yg = np.unravel_index(self.cluster_inds[a0], im_plot.shape)
                im_grain[:] = False
                im_grain[
                    self.cluster_inds[a0][0, :],
                    self.cluster_inds[a0][1, :],
                ] = True
                im_plot += gaussian_filter(
                    im_grain.astype("float"), sigma=smooth_grains, mode="nearest"
                )

                # im_plot[
                #     self.cluster_inds[a0][0,:],
                #     self.cluster_inds[a0][1,:],
                # ] += 1

    if outline_grains:
        im_plot = np.clip(im_plot, 0, 2)

    # plotting
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(
        im_plot,
        # vmin = -3,
        # vmax = 3,
        cmap=cmap,
    )


def plot_cluster_size(
    self,
    area_min=None,
    area_max=None,
    area_step=1,
    weight_intensity=False,
    pixel_area=1.0,
    pixel_area_units="px^2",
    figsize=(8, 6),
    returnfig=False,
):
    """
    Plot the cluster sizes

    Parameters
    --------
    area_min: int (optional)
        Min area to include in pixels^2
    area_max: int (optional)
        Max area bin in pixels^2
    area_step: int (optional)
        Step size of the histogram bin in pixels^2
    weight_intensity: bool
        Weight histogram by the peak intensity.
    pixel_area: float
        Size of pixel area unit square
    pixel_area_units: string
        Units of the pixel area
    figsize: tuple
        Size of the figure panel
    returnfig: bool
        Setting this to true returns the figure and axis handles

    Returns
    --------
    fig, ax (optional)
        Figure and axes handles

    """

    if area_max is None:
        area_max = np.max(self.cluster_sizes)
    area = np.arange(0, area_max, area_step)
    if area_min is None:
        sub = self.cluster_sizes.astype("int") < area_max
    else:
        sub = np.logical_and(
            self.cluster_sizes.astype("int") >= area_min,
            self.cluster_sizes.astype("int") < area_max,
        )
    if weight_intensity:
        hist = np.bincount(
            self.cluster_sizes[sub] // area_step,
            weights=self.cluster_sig[sub],
            minlength=area.shape[0],
        )
    else:
        hist = np.bincount(
            self.cluster_sizes[sub] // area_step,
            minlength=area.shape[0],
        )

    # plotting
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(
        area * pixel_area,
        hist,
        width=0.8 * pixel_area * area_step,
    )
    ax.set_xlim((0, area_max * pixel_area))
    ax.set_xlabel("Grain Area [" + pixel_area_units + "]")
    if weight_intensity:
        ax.set_ylabel("Total Signal [arb. units]")
    else:
        ax.set_ylabel("Number of Grains")

    if returnfig:
        return fig, ax


def axisEqual3D(ax):
    extents = np.array([getattr(ax, "get_{}lim".format(dim))() for dim in "xyz"])
    sz = extents[:, 1] - extents[:, 0]
    centers = np.mean(extents, axis=1)
    maxsize = max(abs(sz))
    r = maxsize / 2
    for ctr, dim in zip(centers, "xyz"):
        getattr(ax, "set_{}lim".format(dim))(ctr - r, ctr + r)
    ax.set_box_aspect((1, 1, 1))


def atomic_colors(Z, scheme="jmol"):
    """
    Return atomic colors for Z.

    Modes are "colin" and "jmol".
    "colin" uses the handmade but incomplete scheme of Colin Ophus
    "jmol" uses the JMOL scheme, from http://jmol.sourceforge.net/jscolors
        which includes all elements up to 109
    """
    if scheme == "jmol":
        return np.array(jmol_colors.get(Z, (0.0, 0.0, 0.0)))
    else:
        return {
            1: np.array([0.8, 0.8, 0.8]),
            2: np.array([1.0, 0.7, 0.0]),
            3: np.array([1.0, 0.0, 1.0]),
            4: np.array([0.0, 0.5, 0.0]),
            5: np.array([0.5, 0.0, 0.0]),
            6: np.array([0.5, 0.5, 0.5]),
            7: np.array([0.0, 0.7, 1.0]),
            8: np.array([1.0, 0.0, 0.0]),
            13: np.array([0.6, 0.7, 0.8]),
            14: np.array([0.3, 0.3, 0.3]),
            15: np.array([1.0, 0.6, 0.0]),
            16: np.array([1.0, 0.9, 0.0]),
            17: np.array([0.0, 1.0, 0.0]),
            79: np.array([1.0, 0.7, 0.0]),
        }.get(Z, np.array([0.0, 0.0, 0.0]))


jmol_colors = {
    1: (1.000, 1.000, 1.000),
    2: (0.851, 1.000, 1.000),
    3: (0.800, 0.502, 1.000),
    4: (0.761, 1.000, 0.000),
    5: (1.000, 0.710, 0.710),
    6: (0.565, 0.565, 0.565),
    7: (0.188, 0.314, 0.973),
    8: (1.000, 0.051, 0.051),
    9: (0.565, 0.878, 0.314),
    10: (0.702, 0.890, 0.961),
    11: (0.671, 0.361, 0.949),
    12: (0.541, 1.000, 0.000),
    13: (0.749, 0.651, 0.651),
    14: (0.941, 0.784, 0.627),
    15: (1.000, 0.502, 0.000),
    16: (1.000, 1.000, 0.188),
    17: (0.122, 0.941, 0.122),
    18: (0.502, 0.820, 0.890),
    19: (0.561, 0.251, 0.831),
    20: (0.239, 1.000, 0.000),
    21: (0.902, 0.902, 0.902),
    22: (0.749, 0.761, 0.780),
    23: (0.651, 0.651, 0.671),
    24: (0.541, 0.600, 0.780),
    25: (0.612, 0.478, 0.780),
    26: (0.878, 0.400, 0.200),
    27: (0.941, 0.565, 0.627),
    28: (0.314, 0.816, 0.314),
    29: (0.784, 0.502, 0.200),
    30: (0.490, 0.502, 0.690),
    31: (0.761, 0.561, 0.561),
    32: (0.400, 0.561, 0.561),
    33: (0.741, 0.502, 0.890),
    34: (1.000, 0.631, 0.000),
    35: (0.651, 0.161, 0.161),
    36: (0.361, 0.722, 0.820),
    37: (0.439, 0.180, 0.690),
    38: (0.000, 1.000, 0.000),
    39: (0.580, 1.000, 1.000),
    40: (0.580, 0.878, 0.878),
    41: (0.451, 0.761, 0.788),
    42: (0.329, 0.710, 0.710),
    43: (0.231, 0.620, 0.620),
    44: (0.141, 0.561, 0.561),
    45: (0.039, 0.490, 0.549),
    46: (0.000, 0.412, 0.522),
    47: (0.753, 0.753, 0.753),
    48: (1.000, 0.851, 0.561),
    49: (0.651, 0.459, 0.451),
    50: (0.400, 0.502, 0.502),
    51: (0.620, 0.388, 0.710),
    52: (0.831, 0.478, 0.000),
    53: (0.580, 0.000, 0.580),
    54: (0.259, 0.620, 0.690),
    55: (0.341, 0.090, 0.561),
    56: (0.000, 0.788, 0.000),
    57: (0.439, 0.831, 1.000),
    58: (1.000, 1.000, 0.780),
    59: (0.851, 1.000, 0.780),
    60: (0.780, 1.000, 0.780),
    61: (0.639, 1.000, 0.780),
    62: (0.561, 1.000, 0.780),
    63: (0.380, 1.000, 0.780),
    64: (0.271, 1.000, 0.780),
    65: (0.188, 1.000, 0.780),
    66: (0.122, 1.000, 0.780),
    67: (0.000, 1.000, 0.612),
    68: (0.000, 0.902, 0.459),
    69: (0.000, 0.831, 0.322),
    70: (0.000, 0.749, 0.220),
    71: (0.000, 0.671, 0.141),
    72: (0.302, 0.761, 1.000),
    73: (0.302, 0.651, 1.000),
    74: (0.129, 0.580, 0.839),
    75: (0.149, 0.490, 0.671),
    76: (0.149, 0.400, 0.588),
    77: (0.090, 0.329, 0.529),
    78: (0.816, 0.816, 0.878),
    79: (1.000, 0.820, 0.137),
    80: (0.722, 0.722, 0.816),
    81: (0.651, 0.329, 0.302),
    82: (0.341, 0.349, 0.380),
    83: (0.620, 0.310, 0.710),
    84: (0.671, 0.361, 0.000),
    85: (0.459, 0.310, 0.271),
    86: (0.259, 0.510, 0.588),
    87: (0.259, 0.000, 0.400),
    88: (0.000, 0.490, 0.000),
    89: (0.439, 0.671, 0.980),
    90: (0.000, 0.729, 1.000),
    91: (0.000, 0.631, 1.000),
    92: (0.000, 0.561, 1.000),
    93: (0.000, 0.502, 1.000),
    94: (0.000, 0.420, 1.000),
    95: (0.329, 0.361, 0.949),
    96: (0.471, 0.361, 0.890),
    97: (0.541, 0.310, 0.890),
    98: (0.631, 0.212, 0.831),
    99: (0.702, 0.122, 0.831),
    100: (0.702, 0.122, 0.729),
    101: (0.702, 0.051, 0.651),
    102: (0.741, 0.051, 0.529),
    103: (0.780, 0.000, 0.400),
    104: (0.800, 0.000, 0.349),
    105: (0.820, 0.000, 0.310),
    106: (0.851, 0.000, 0.271),
    107: (0.878, 0.000, 0.220),
    108: (0.902, 0.000, 0.180),
    109: (0.922, 0.000, 0.149),
}

# def isPointWithinPolygon(point, polygonVertexCoords):
#      path = matplotlib.path.Path( polygonVertexCoords )
#      return path.contains_point(point[0], point[1])


def plot_ring_pattern(
    radii,
    intensity,
    theta=[-np.pi, np.pi, 200],
    intensity_scale=1,
    intensity_constant=False,
    color="k",
    figsize=(10, 10),
    returnfig=False,
    input_fig_handle=None,
    **kwargs,
):
    """
    2D plot of diffraction rings

    Args:
        radii (PointList):              1D numpy array containing radii for diffraction rings
        intensity (PointList):          1D numpy array containing intensities for diffraciton rings
        theta (3-tuple):                first two values specify angle range, and the last specifies the number of points used for plotting
        intensity_scale (float):        size scaling for ring thickness
        intensity_constant (bool):      if true, all rings are plotted with same line width
        color (matplotlib color):       color of ring, any format recognized by matplotlib
        figsize (2 element float):      size scaling of figure axes
        returnfig (bool):               set to True to return figure and axes handles
        input_fig_handle (fig,ax)       tuple containing a figure / axes handle for the plot
    """

    theta = np.linspace(*theta)

    if input_fig_handle is None:
        fig, ax = plt.subplots(1, 1, figsize=figsize, facecolor=(1, 1, 1))
    else:
        fig = input_fig_handle[0]
        ax_parent = input_fig_handle[1]
        ax = ax_parent[0]

    for a1 in range(radii.shape[0]):
        if intensity_constant is True:
            ax.plot(
                radii[a1] * np.sin(theta),
                radii[a1] * np.cos(theta),
                lw=intensity_scale,
                color=color,
                **kwargs,
            )
        else:
            ax.plot(
                radii[a1] * np.sin(theta),
                radii[a1] * np.cos(theta),
                lw=intensity[a1] * intensity_scale,
                color=color,
                **kwargs,
            )

    ax.set_xlabel("$q_y$ [Å$^{-1}$]")
    ax.set_ylabel("$q_x$ [Å$^{-1}$]")

    max_value = np.max(radii) * 1.1
    ax.set_xlim([-max_value, max_value])
    ax.set_ylim([-max_value, max_value])

    ax.set_aspect("equal")

    if input_fig_handle is None:
        plt.show()

    if returnfig:
        return fig, ax
