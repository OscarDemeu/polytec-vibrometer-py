#################################################################
# base_polytec.py
# standard class to handle Polytec data
# @author : Oscar DEMEULENAERE
#
# CHANGELOG
#
#################################################################

import numpy as np
from scipy.interpolate import griddata
from scipy.spatial import cKDTree


class PolytecBaseData:
    """Base class for Polytec data (FFT and Time mode). Contains useful methods for data handling and analysis."""

    ## Methods to access point coordinates ##
    def get_coordinate(self, x_target, y_target, max_dist=None):
        """From target positions (x_target, y_target), get the closest coordinates in the scan points (x, y).

        Args:
            x_target (float or array): x coordinates of the target positions
            y_target (float or array): y coordinates of the target positions
            max_dist (float, optional): maximum distance between target and scan point [mm]. Defaults to 2 times the point spacing.

        Returns:
            probe_idx (array or int): indices of the closest scan points
            x_probe (array or float): x coordinates of the closest scan points
            y_probe (array or float): y coordinates of the closest scan points
        """
        x_target = np.atleast_1d(x_target)
        y_target = np.atleast_1d(y_target)

        probe_idx = np.argmin(
            np.sqrt(
                (self.x[:, np.newaxis] - x_target) ** 2
                + (self.y[:, np.newaxis] - y_target) ** 2
            ),
            axis=0,
        )
        x_probe = self.x[probe_idx]
        y_probe = self.y[probe_idx]

        # Check that the closest scan points are close enough to the targets
        if max_dist is None:
            max_dist = 2 * self._estimate_spacing()
        dist = np.hypot(x_probe - x_target, y_probe - y_target)
        if np.any(dist > max_dist):
            k = np.argmax(dist)
            raise ValueError(
                f"No scan point within {max_dist:.2f} mm of the target position "
                f"({np.broadcast_to(x_target, dist.shape)[k]:.2f}, {np.broadcast_to(y_target, dist.shape)[k]:.2f}) mm: "
                f"the closest one is {dist[k]:.2f} mm away"
            )

        if len(probe_idx) == 1:
            return probe_idx[0], x_probe[0], y_probe[0]
        return probe_idx, x_probe, y_probe

    def set_zero_coordinate_as(self, mode="center", center=None):
        """Set the coordinate (0,0) as the center or at the bottom left of the scan area
        Args:
            mode (string): where to set the (0,0) coordinate, 'center' or 'bottom left'. Defaults to 'center'.
            center (tuple or None): coordinates to set as the new origin. If given, mode is ignored. Defaults to None.
        """

        if center is not None:
            self.x -= center[0]
            self.y -= center[1]
        else:
            assert mode in [
                "center",
                "bottom left",
            ], "mode must be 'center' or 'bottom left'"
            x_min = self.x.min()
            x_max = self.x.max()
            y_min = self.y.min()
            y_max = self.y.max()
            if mode == "center":
                x_center = (x_max + x_min) / 2
                y_center = (y_max + y_min) / 2
                self.x -= x_center
                self.y -= y_center
            else:
                self.x -= x_min
                self.y -= y_min

    ## Methods to estimate spacing ##
    def _estimate_spacing(self):
        """Estimate typical nearest-neighbor spacing (median NN distance).

        Returns:
            spacing (float): estimated spacing between scan points
        """
        coords = np.column_stack([self.x, self.y])
        tree = cKDTree(coords)
        # k=2 returns distance to self (0) and nearest neighbor; take index 1
        dists, _ = tree.query(coords, k=2)
        nn = dists[:, 1]
        return float(np.median(nn))

    ## Methods to take subsets of the data ##
    def _get_ROI_indexes(self, xlim_ROI, ylim_ROI):
        """Get the indexes of the scan points within xlim_ROI, ylim_ROI (original coordinates)."""
        return np.where(
            (self._x >= xlim_ROI[0])
            & (self._x <= xlim_ROI[1])
            & (self._y >= ylim_ROI[0])
            & (self._y <= ylim_ROI[1])
        )[0]

    def get_ROI(self, xlim_ROI, ylim_ROI):
        """Extracts a region of interest (ROI) from x, y and vib.

        Args:
            xlim_ROI (1 x 2): limits of x coordinates for the ROI
            ylim_ROI (1 x 2): limits of y coordinates for the ROI

        Returns class attributes:
            x, y,  vib, vib_volt but within xlim_ROI, y_lim_ROI
        """
        # compute spatial selection indexes
        ind_xy = self._get_ROI_indexes(xlim_ROI, ylim_ROI)
        # retrieve time selection indexes
        ind_t = np.where((self._t >= self.t[0]) & (self._t <= self.t[-1]))[0]

        # remember the selected points for later time subsets
        self._ind_xy = ind_xy

        # updates copy of the data
        # self.t = self._t[ind_t]
        self.x = self._x[ind_xy]
        self.y = self._y[ind_xy]
        self.vib = self._vib[ind_xy[:, np.newaxis], ind_t]
        self.vib_volt = self._vib_volt[ind_xy[:, np.newaxis], ind_t]
        self.ref_volt = self._ref_volt[ind_xy[:, np.newaxis], ind_t]

    def reset_ROI(self):
        """Reset the ROI to the original data."""
        self.get_ROI([self._x.min(), self._x.max()], [self._y.min(), self._y.max()])

    ## Methods to analyse data for specific points (called probes) ##
    def get_nxn_probes(self, x_target, y_target, dx, dy, n=5):
        """This function finds n x n probes around a target position (x_target, y_target)

        Args:
            x_target (float): x position of the center of the grid of probes
            y_target (float): y position of the center of the grid of probes
            dx (float): spacing along x direction for the grid of probes
            dy (float): spacing along y direction for the grid of probes
            n (int, optional): sets size of array of n x n probes. Defaults to 5.

        Returns:
            idx_probes [n x 1]: indexes of the probes in x and y space
            xy_probes [n x 2]: x and y coordinates of the probes
        """

        assert n % 2 == 1, "n must be an odd number"

        # Get the closest coordinates to your target position
        probe_idx0, x_probe0, y_probe0 = self.get_coordinate(x_target, y_target)

        # Then select n probes around the center position
        idx_probes = np.zeros(n**2)
        xy_probes = np.zeros([n**2, 2])
        k = 0
        nn = n // 2
        for i in range(-nn, nn + 1):
            for j in range(-nn, nn + 1):
                probe_idx, x_probe, y_probe = self.get_coordinate(
                    x_probe0 + i * dx, y_probe0 + j * dy
                )
                idx_probes[k] = probe_idx
                xy_probes[k, 0] = x_probe
                xy_probes[k, 1] = y_probe
                k += 1

        # check if all probes positions give different indexes
        assert (
            len(np.unique(idx_probes)) == idx_probes.size
        ), "Not all probes indexes are unique"
        idx_probes = idx_probes.astype(int)

        return idx_probes, xy_probes

    def get_vertical_probes(self, x_target, y_range_target, dy):
        """This function finds points at target position (x_target, y) for y in y_range_target

        Args:
            x_target (float): x position of the probes
            y_range_target (array 1x2): range of y positions of the probes
            dy (float): spacing along y direction for the probes

        Returns:
            idx_probes [n x 1]: indexes of the probes
            xy_probes [n x 2]: x and y coordinates of the probes
        """
        n = int(np.floor((y_range_target[1] - y_range_target[0]) / dy + 1))
        idx_probes = np.zeros(n)
        xy_probes = np.zeros([n, 2])
        for i in range(n):
            probe_idx, x_probe, y_probe = self.get_coordinate(
                x_target, y_range_target[0] + i * dy
            )
            idx_probes[i] = probe_idx
            xy_probes[i, 0] = x_probe
            xy_probes[i, 1] = y_probe

        # check if all probes positions give different indexes
        assert (
            len(np.unique(idx_probes)) == idx_probes.size
        ), "Not all probes indexes are unique"
        idx_probes = idx_probes.astype(int)

        return idx_probes, xy_probes

    def get_horizontal_probes(self, y_target, x_range_target, dx):
        """This function finds points at target position (x_target, y) for x in x_range_target

        Args:
            y_target (float): y position of the probes
            x_range_target (array 1x2): range of x positions of the probes
            dx (float): spacing along x direction for the probes

        Returns:
            idx_probes [n x 1]: indexes of the probes
            xy_probes [n x 2]: x and y coordinates of the probes
        """
        n = int(np.floor((x_range_target[1] - x_range_target[0]) / dx + 1))
        idx_probes = np.zeros(n)
        xy_probes = np.zeros([n, 2])
        for i in range(n):
            probe_idx, x_probe, y_probe = self.get_coordinate(
                x_range_target[0] + i * dx, y_target
            )
            idx_probes[i] = probe_idx
            xy_probes[i, 0] = x_probe
            xy_probes[i, 1] = y_probe

        # check if all probes positions give different indexes
        assert (
            len(np.unique(idx_probes)) == idx_probes.size
        ), "Not all probes indexes are unique"
        idx_probes = idx_probes.astype(int)

        return idx_probes, xy_probes

    ## Methods to raster a grid from the scan points ##
    def get_grid_data_from_rectangular_pointcloud(self, vib_1_value, method="linear"):
        """From a point cloud with rectangular distribution (more or less), get a 2D grid data.

        Args:
            vib_1_value (array 1 x n): vibration data for 1 specific value (ex frequency, time, ...)

        Returns class attributes:
            (2D array): 2D grid data (complex)
        """

        def count_maxima(lst):
            lst = np.array(lst)
            maxima = (lst[1:-1] > lst[:-2]) & (lst[1:-1] > lst[2:])
            return np.sum(maxima)

        nb_scanning_points = len(self.x)
        nb_y = count_maxima(self.y) + 1
        nb_x = int(np.round(nb_scanning_points / nb_y))

        x_min = np.min(self.x)
        x_max = np.max(self.x)
        y_min = np.min(self.y)
        y_max = np.max(self.y)
        extent = (x_min, x_max, y_min, y_max)

        x_array = np.linspace(x_min, x_max, nb_x)
        y_array = np.linspace(y_min, y_max, nb_y)
        grid_x, grid_y = np.meshgrid(x_array, y_array)

        vib_1_value_2D_grid = griddata(
            (self.x, self.y), vib_1_value, (grid_x, grid_y), method=method
        )
        return vib_1_value_2D_grid, extent

    def get_grid_data(self, vib_1_value, dx, dy, method="cubic"):
        """From a point cloud, get a 2D grid data.

        Args:
            vib_1_value (array 1 x n): vibration data for 1 specific value (ex frequency, time, ...)
            dx (float): grid spacing along x direction
            dy (float): grid spacing along y direction

        Returns class attributes:
            (2D array): 2D grid data (complex)
            extent (tuple): coordinates of the first and last grid points (x_min, x_max, y_min, y_max)
        """
        x_min = np.min(self.x)
        x_max = np.max(self.x)
        y_min = np.min(self.y)
        y_max = np.max(self.y)

        # grid points start at (x_min, y_min) and stay inside the scan area
        x_array = x_min + dx * np.arange(int((x_max - x_min) / dx + 1e-6) + 1)
        y_array = y_min + dy * np.arange(int((y_max - y_min) / dy + 1e-6) + 1)
        extent = (x_min, x_array[-1], y_min, y_array[-1])
        grid_x, grid_y = np.meshgrid(x_array, y_array)

        vib_1_value_2D_grid = griddata(
            (self.x, self.y), vib_1_value, (grid_x, grid_y), method=method
        )
        return vib_1_value_2D_grid, extent
