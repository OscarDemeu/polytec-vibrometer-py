#################################################################
# time_polytec.py
# functions and class to handle time domain Polytec data
# @author : Oscar DEMEULENAERE
#
# CHANGELOG
#
#################################################################

import pyuff
import numpy as np
from numpy.fft import rfft, irfft, rfftfreq

from scipy.signal import find_peaks, butter, filtfilt, windows, hilbert
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix

import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.animation import FuncAnimation
from matplotlib.tri import Triangulation

from vibrometer.base_polytec import PolytecBaseData

# Scientific color map
# - Perceptually uniform
# - Perceptually ordered
# - Colour-vision-deficiency (CVD) friendly
from cmcrameri import cm

cmap = cm.vik


def get_real_yspacing(p1, p2, tof1, tof2, c, spacingAlongProp):
    """Get the real spacing using time of flight (tof) measurements from two points p1 and p2

    Args:
        p1 (1 x 2): coordinates x and y of point 1
        p2 (1 x 2): coordinates x and y of point 2
        tof1 (float): time of flight at point 1
        tof2 (float): time of flight at point 2
        c (float): speed of sound
        spacingAlongProp (float): spacing of one pixel along the propagation direction as returned by the UFF file

    Returns:
        float: corrected spacing along the propagation direction
    """
    dist = np.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)
    realSpacing = spacingAlongProp * (c * np.abs(tof2 - tof1) / dist)  # mm
    return realSpacing


def apply_hann_window(signal):
    """Apply a Hann window to a signal.
    Args:
        signal (array): Input signal
    Returns:
        array: signal multiplied by a Hann window
    """
    assert signal.ndim == 1, "Input signal must be 1D"
    window = windows.hann(len(signal))
    segment = signal * window
    return segment


def tof_detection(signal_data, method="max", ncycles=5, rel_height=0.2, nb_std=5):
    """
    Time of flight (tof) detection methods.

    Parameters:
    signal_data: 1D array of vibration signal
    method: 'max' (default), 'envelope', 'peak', 'middle_peak' or 'adaptive_threshold'
    ncycles: number of cycles in input pulse for peak detection
    rel_height: relative height for peak detection
    nb_std: number of standard deviations for adaptive threshold

    Returns:
    tof: time of flight
    """
    assert signal_data.ndim == 1, "Input signal must be 1D"
    if method == "max":
        # tof = index of maximum value
        tof_idx = np.argmax(signal_data)

    elif method == "envelope":
        # tof = index of max of Hilbert envelope
        analytic_signal = hilbert(signal_data)
        envelope = np.abs(analytic_signal)
        tof_idx = np.argmax(envelope)

    elif method == "middle_peak":
        # tof = index of middle peak for a given number of cycles and above a relative height threshold
        peak_indices, _ = find_peaks(
            signal_data, height=rel_height * np.max(signal_data)
        )
        max_ind = np.argmax(signal_data)
        distBetweenPeaks = np.median(np.diff(peak_indices))
        peak_indices = peak_indices[
            np.abs(peak_indices - max_ind) < distBetweenPeaks * ncycles * 1.1
        ]
        # assert len(peak_indices) == 2 * ncycles, "Nb of peaks found should be equal to ncycles"
        tof_idx = peak_indices[ncycles // 2] if len(peak_indices) > 0 else 0

    elif method == "peak":
        # tof = index of first peak above a relative height threshold
        peak_indices, _ = find_peaks(
            signal_data, height=rel_height * np.max(signal_data)
        )
        tof_idx = peak_indices[0] if len(peak_indices) > 0 else 0

    elif method == "adaptive_threshold":
        # tof = first index where signal exceeds mean + nb_std*std
        offset = 10
        Nt = len(signal_data)
        idx_t0 = np.where(
            [0] * offset
            + [
                np.abs(signal_data[j])
                > (
                    np.abs(signal_data[:j]).mean()
                    + np.abs(signal_data[:j]).std() * nb_std
                )
                for j in range(offset, Nt)
            ]
        )[0]
        tof_idx = idx_t0[0] if len(idx_t0) > 0 else 0
    else:
        raise ValueError("Unknown method for tof detection")
    return tof_idx


class PolytecTimeModeData(PolytecBaseData):
    """Class to handle Polytec time mode data."""

    def __init__(self, file_path, only_headers=False, load_mesh=True):
        """
        Args:
            file_path (string): path of uff file
            only_headers (bool, optional): whether to load only headers. Defaults to False.
            load_mesh (bool, optional): whether to load the mesh for plotting. Defaults to True.
        """
        self.file_path = file_path
        self.only_headers = only_headers
        self.load_mesh = load_mesh

        self.load_data()

        self.estimated_spacing = self._estimate_spacing()

        # keep the original data if the user wants to take spatial or temporal subsets
        self._x = self.x.copy()
        self._y = self.y.copy()
        self._ind_xy = np.arange(len(self._x))  # points currently selected (see get_ROI)

        if not self.only_headers:
            self._vib = self.vib.copy()
            self._vib_volt = self.vib_volt.copy()
            self._ref_volt = self.ref_volt.copy()
            self._t = self.t.copy()
            self.start_time = self._t[
                np.argmax(self._ref_volt[0, :])
            ]  # start time of the pulse [us]
        else:
            self._vib = None
            self._vib_volt = None
            self._ref_volt = None
            self._t = None
            self.start_time = None

    ## Method to load data ##
    def load_data(self):
        """Load a UFF file and extract the data.

        Returns class attributes:
            x (array 1 x n): x coordinates of scan points [mm]
            y (array 1 x n): y coordinates of scan points [mm]
            z (array 1 x n): z coordinates of scan points [mm]
            nb_triangles (int): number of triangles in the mesh
            mesh (Triangulation object): mesh for plotting
            if not self.only_headers: (else = None)
                t (array 1 x nt): time samples [us]
                dt (float): time step [us]
                fs (float): sampling frequency [MHz]
                vib (array n x nt): vibration field data [mm or mm/s or mm/s^2]
                vib_volt (array n x nt): vibration voltage data [mV]
                ref_volt (array n x nt): reference voltage data [mV]

        """
        self.uff_file = pyuff.UFF(self.file_path)
        set_types = [str(s) for s in self.uff_file.get_set_types()]
        if self.only_headers:
            # only the geometry (nodes = set 2, mesh = set 3) is needed
            data = {i: self.uff_file.read_sets(i) for i in (2, 3)}
        else:
            data = self.uff_file.read_sets()

        set_type_counts = {}
        for t in set(set_types):
            set_type_counts[t] = set_types.count(t)

        self._set_types = set_types
        self._set_type_counts = set_type_counts

        # Get geometry
        # every scanning point has a unique x,y,z coordinate
        # the points are in a unstructured 2D grid (z is constant)
        self.x = np.array(data[2]["x"]) * 1e3  # mm
        self.y = np.array(data[2]["y"]) * 1e3  # mm
        self.z = np.array(data[2]["z"]) * 1e3  # mm
        nb_scanning_points = len(self.x)
        # assert(nb_scanning_points == int(data[2]['node_nums'][-1]))

        # sometimes another data format is stored in the UFF file
        # There are 2 cases
        if self.uff_file.get_set_types()[10] == 58:
            firstIDx = 4
        elif self.uff_file.get_set_types()[10] == 82:
            firstIDx = len(set_types) - 2 * nb_scanning_points
        else:
            raise ValueError("Unknown data format")

        self._firstIDx = firstIDx

        self.t = None
        self.dt = None
        self.fs = None
        self.vib = None
        self.vib_volt = None
        self.ref_volt = None

        if not self.only_headers:
            # check if all time samples stored are equal
            n = len(data[firstIDx]["x"])
            ttemp = np.zeros([len(data) - firstIDx, n], dtype=np.float32)
            for i in range(firstIDx, len(data)):
                assert (
                    len(data[i]["x"]) == n
                ), f"Time samples are not equal for all points"
                ttemp[i - firstIDx, :] = data[i]["x"]
            assert np.all(
                ttemp == ttemp[0, :]
            ), "Time samples are not equal for all points"

            # We keep only one time sample data
            self.t = data[firstIDx]["x"] * 1e6  # time samples [us]
            self.dt = np.unique(np.diff(self.t))[0]  # time step [us]
            self.fs = 1 / self.dt  # sampling frequency [MHz]

            # preallocate data
            nb_time_samples = len(self.t)
            vib = np.zeros([nb_scanning_points, nb_time_samples], dtype=np.float32)
            vib_volt = np.zeros([nb_scanning_points, nb_time_samples], dtype=np.float32)
            ref_volt = np.zeros([nb_scanning_points, nb_time_samples], dtype=np.float32)

            # loop over datasets
            for i in range(firstIDx, len(data)):
                temp = data[i]["data"] * 1e3
                if i < firstIDx + nb_scanning_points:
                    j = i - firstIDx
                    vib[j, :] = temp
                elif i < firstIDx + 2 * nb_scanning_points:
                    j = i - firstIDx - nb_scanning_points
                    vib_volt[j, :] = temp
                elif i < firstIDx + 3 * nb_scanning_points:
                    j = i - firstIDx - 2 * nb_scanning_points
                    ref_volt[j, :] = temp
                else:
                    raise ValueError("Out of expected indexes")

            self.vib = vib
            self.vib_volt = vib_volt
            self.ref_volt = ref_volt

        # load mesh for plotting
        self.nb_triangles = None
        self.mesh = None

        if self.load_mesh:
            keys = [key for key in data[3].keys()]
            triangles = np.array([s["nodes_nums"] for s in data[3][keys[-1]]]) - 1
            if triangles.shape[1] == 3:
                tri = Triangulation(self.x, self.y, triangles=triangles)
                self.nb_triangles = triangles.shape[0]
                self.mesh = tri

    ## Specific method to update the start time of the pulse taken as reference time ##
    def update_start_time(self, method="peak", ncycles=5, rel_height=0.5, nb_std=5):
        """The signal sent to the transducer can be recorded.
        Then it is possible to set the time reference.

        Args:
            method (str, optional): method for peak detection. Defaults to 'peak'.
            ncycles (int, optional): number of cycles of the input pulse.
            rel_height (float, optional): relative height for thresholding. Defaults to 0.2.
            nb_std (int, optional): number of standard deviations to use for the threshold. Defaults to 5.
        """
        assert ncycles % 2 == 1, "ncycles must be an odd number"
        idx = tof_detection(
            self._ref_volt[0, :],
            method=method,
            ncycles=ncycles,
            rel_height=rel_height,
            nb_std=nb_std,
        )
        self.start_time = self._t[idx]

    ## Methods to take time subsets of the data ##
    def get_time_subset(self, t1, t2, overwrite=False):
        """Extract a time subset of the data between t1 and t2.
        Args:
            t1 (float): time start
            t2 (float): time end
            overwrite (bool, optional): If True, the data is overwritten. Defaults to False.

        Returns class attributes:
            t (1 x nt2): temporal subset of self._t
            vib (n x nt2): temporal subset of self._vib
            vib_volt (n x nt2): temporal subset of self._vib_volt
            ref_volt (n x nt2): temporal subset of self._ref_volt
        """
        # spatial selection indexes: do not deduce them from self.x and self.y,
        # which may have been shifted or rescaled
        ind_xy = self._ind_xy
        # compute time selection indexes
        ind_t = np.where((self._t >= t1) & (self._t <= t2))[0]

        # updates copy of the data
        self.t = self._t[ind_t]
        # self.x = self._x[ind_xy]
        # self.y = self._y[ind_xy]
        self.vib = self._vib[ind_xy[:, np.newaxis], ind_t]
        self.vib_volt = self._vib_volt[ind_xy[:, np.newaxis], ind_t]
        self.ref_volt = self._ref_volt[ind_xy[:, np.newaxis], ind_t]

        if overwrite:
            # updates also original data
            self._t = self._t[ind_t]
            self._vib = self._vib[:, ind_t]
            self._vib_volt = self._vib_volt[:, ind_t]
            self._ref_volt = self._ref_volt[:, ind_t]

    def reset_time_subset(self):
        """Reset the time subset to the original data."""
        self.get_time_subset(self._t[0], self._t[-1])

    ## Methods to analyse data for specific points (called probes) ##
    def get_probe_max_field(self, idx_probes):
        """Get the maximum value of the field for a set of point probes."""
        idx_probes = np.atleast_1d(idx_probes)
        m = np.array([np.max(self.vib[idx, :]) for idx in idx_probes])
        return m if len(m) > 1 else m[0]

    def get_probe_tof(
        self, idx_probes, method="max", ncycles=5, rel_height=0.2, nb_std=5
    ):
        """Get the times of flight (tof) for a set of point probes.
        Args:
            idx_probes (float or array): index of the probes in the cloud of point
            method (str, optional): method for tof detection. Defaults to 'max'.
            ncycles (int, optional): number of cycles of the input pulse.
            rel_height (float, optional): relative height for thresholding. Defaults to 0.2.
            nb_std (int, optional): number of standard deviations to use for the threshold. Defaults to 5.
        Returns:
            tof (array): times of fligth for these probes
        """
        idx_probes = np.atleast_1d(idx_probes)
        tof = np.empty(len(idx_probes))
        for i, idx in enumerate(idx_probes):
            t_idx = tof_detection(
                self.vib[idx, :],
                method=method,
                ncycles=ncycles,
                rel_height=rel_height,
                nb_std=nb_std,
            )
            tof[i] = self.t[t_idx]
        return tof if len(tof) > 1 else tof[0]

    ## Plotting methods ##
    def plot_start_time(self, ax=None):
        """Plot the reference voltage and the start time of the pulse."""
        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 4))

        ax.plot(self._t, self._ref_volt[0, :], c="blue")
        ax.axvline(x=self.start_time, color="r", linestyle="--")
        ax.set_title(
            f"Reference Voltage, Start time of pulse = {self.start_time:.2f} us"
        )
        ax.set_xlabel("Time [us]")
        ax.set_ylabel("Voltage [mV]")
        ax.grid(True)
        if self.start_time > 0.0:
            ax.set_xlim(0, 4 * self.start_time)
        return ax

    def plot_probe_time_profile(self, idx_probe, tof_probe=None, ax=None, unit="mm/s"):
        """Plot the time profile of the vibration signal.
        Args:
            idx_probe (float): index of the probe in the cloud of point
            tof_probe (float, optional): time of fligth (arrival time) for this probe. Defaults to None.
            ax (plot object, optional): plotting object. Defaults to None.
            unit (str, optional): Unit of amplitude. Defaults to 'mm/s'.
        """

        vib_1_point = self.vib[idx_probe, :]

        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6))

        ax.plot(self.t, vib_1_point)
        if tof_probe is not None:
            ax.axvline(x=tof_probe, color="r", linestyle="--")
            ax.set_title(f"Time of Flight = {tof_probe:0.2f} us")
        else:
            ax.set_title("Time Profile")
        ax.set_xlabel("Time [us]")
        ax.set_ylabel(f"[{unit}]")
        ax.set_ylim([vib_1_point.min() * 1.1, 1.1 * vib_1_point.max()])
        ax.grid(True)

    def plot_animation(
        self, skipFrames=0, cmin=-20, cmax=20, cbar_label="Velocity [mm/s]", probes=None
    ):
        """Plot an animation of the vibration field (velocity, acceleration ...).

        Args:
            skipFrames (int): every n frames will be skipped to speed up the animation recording
            cmin (float): minimum value for the color map
            cmax (float): maximum value for the color map
            cbar_label (string): label for the color bar
            probes (array n x 2): x and y coordinates of probes (mm)

        Returns:
            anim : animation object
        """

        rcParams["animation.embed_limit"] = 2**128
        fig, ax = plt.subplots(figsize=(8, 6))
        sc = plt.scatter(
            self.x, self.y, c=self.vib[:, 0], cmap=cmap, vmin=cmin, vmax=cmax
        )
        if probes is not None:
            if probes.ndim == 2:
                plt.scatter(probes[:, 0], probes[:, 1], c="k", s=20, marker="*")
            else:
                plt.scatter(self.x[probes], self.y[probes], c="k", s=20, marker="*")
        plt.colorbar(sc, shrink=0.5, label=cbar_label)
        ax.set_title(f"t = {self.t[0]:.2f} us")
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        plt.grid(True)
        ax.axis("equal")
        ax.set_aspect("equal", adjustable="box")

        def update(frame):
            sc.set_array(self.vib[:, frame])
            ax.set_title(f"t = {self.t[frame]:.2f} us")
            return (sc,)

        anim = FuncAnimation(
            fig,
            update,
            frames=range(0, len(self.t), skipFrames + 1),
            blit=True,
            interval=20,
        )
        plt.close(anim._fig)
        return anim

    ## Methods for signal processing ##

    def lp_spatial_gaussian_filter(
        self,
        radius=None,
        sigma=None,
        include_self=True,
        min_weight=1e-12,
        verbose=False,
    ):
        """Low pass spatial filter on self.vib (N_space x N_time) using Gaussian weights over (x, y).

        Args:
        - radius: neighborhood radius in same units as x/y. If None, chosen as 3 * spacing.
        - sigma: Gaussian sigma; if None, sigma = radius / 2.
        - include_self: include the point itself in its neighborhood.
        - min_weight: small epsilon to avoid divide-by-zero.
        - verbose: print small info summary.

        Outputs:
            Updates self.vib with the low pass filtered data.
        """

        V = np.asarray(self.vib)

        if V.ndim != 2:
            raise ValueError(f"vib must be 2D (N, T), got shape {V.shape}")
        N, T = V.shape

        spacing = self._estimate_spacing()
        if radius is None:
            radius = 3.0 * spacing
        if sigma is None:
            sigma = 0.5 * radius

        if verbose:
            print(
                f"Spatial filter: N={N}, T={T}, spacing≈{spacing:.3g}, radius={radius:.3g}, sigma={sigma:.3g}"
            )

        # Build sparse distance matrix within radius, then convert to Gaussian weights and row-normalize
        coords = np.column_stack([self.x, self.y])
        if coords.shape[0] != N:
            raise ValueError(
                f"Coordinate count {coords.shape[0]} must match vib.shape[0] {N}"
            )
        tree = cKDTree(coords)
        # Distances within radius
        dmat = tree.sparse_distance_matrix(tree, radius, output_type="coo_matrix")
        # remove the distance of each point to itself, handled below with include_self
        off_diag = dmat.row != dmat.col
        rows = dmat.row[off_diag]
        cols = dmat.col[off_diag]
        d = dmat.data[off_diag]
        w = np.exp(-(d * d) / (2.0 * sigma * sigma))
        W = coo_matrix((w, (rows, cols)), shape=(N, N))
        if include_self:
            I_rows = np.arange(N)
            I = coo_matrix((np.ones(N), (I_rows, I_rows)), shape=(N, N))
            W = (W + I).tocsr()
        else:
            W = W.tocsr()

        row_sums = np.array(W.sum(axis=1)).ravel() + min_weight
        # Normalize rows to sum to 1
        inv_row = 1.0 / row_sums
        W = W.multiply(inv_row[:, None])

        # Apply to all time slices at once
        self.vib = W @ V

    def bandpass_time_filter(self, f1, f2, order=4):
        """Apply a bandpass Butterworth filter on the time signals.

        Args:
            f1 (float): low cut-off frequency [MHz]
            f2 (float): high cut-off frequency [MHz]
            order (int, optional): order of the Butterworth filter. Defaults to 4.
        """

        fs = self.fs  # sampling frequency [MHz]
        nyq = 0.5 * fs
        low = f1 / nyq
        high = f2 / nyq
        b, a = butter(order, [low, high], btype="band")

        # Apply the filter to each spatial point
        for i in range(self.vib.shape[0]):
            self.vib[i, :] = filtfilt(b, a, self.vib[i, :])

    ## Methods to get a 2D vibration field (max, rms, FFT, ...) ##
    def get_max_field(self):
        """Get the maximum value of the vibration field."""
        return abs(self.vib).max(-1)

    def get_rms_field(self):
        """Get the RMS value of the vibration field"""
        return np.sqrt(np.mean(abs(self.vib) ** 2, axis=-1))

    def get_complex_field(self, freq, mode="fourrieroverlapintegral"):
        """Get the complex vibration field at a specific frequency.
        Args:
            freq (float): frequency [MHz]
            mode (str, optional):
                - 'rfft' for real FFT
                - 'fourrieroverlapintegral' for direct fourier overlap integral at that frequency to give physical output in units of self.vib.
                Defaults to 'fourrieroverlapintegral'.
        Returns:
            array: complex field at the specific frequency
        """
        Nt = len(self.t)

        if mode == "rfft":
            freqs = rfftfreq(Nt, self.dt)
            ifr = np.argmin(abs(freqs - freq))

            # conjugate output of rfft to match real world phase
            # scale by Nt/2 to get correct amplitude
            vib_complex = (2 / Nt) * np.conj(rfft(self.vib, axis=-1)[..., ifr])

        elif mode == "fourrieroverlapintegral":
            # use direct overlap integral to calculate complex field at a specific frequency
            # scale by Nt/2 to get correct amplitude
            t = self.t[None, :]
            vib_complex = (2 / Nt) * np.sum(
                self.vib * np.exp(2j * np.pi * freq * t), axis=-1
            )

        else:
            raise ValueError("Unknown mode. Use 'rfft' or 'fourrieroverlapintegral'.")

        return vib_complex

    def __repr__(self):
        """
        Return a string representation of the object for interactive sessions.
        """
        if self.only_headers:
            return (
                f"Vibrometer scan data in the time domain (only headers loaded):\n"
                f"- Number of scanning points: {len(self.x)}\n"
                f"- Estimated point spacing: {self.estimated_spacing:.2f} mm\n"
                f"- Number of time samples: Not loaded\n"
                f"- Time samples (t): Not loaded\n"
                f"- Time step (dt): Not loaded\n"
                f"- Sampling frequency (fs): Not loaded\n"
            )
        else:
            return (
                f"Vibrometer scan data in the time domain:\n"
                f"- Number of scanning points: {len(self.x)}\n"
                f"- Estimated point spacing: {self.estimated_spacing:.2f} mm\n"
                f"- Number of time samples: {len(self.t)}\n"
                f"- Time samples (t): {self.t[0]:.2f} to {self.t[-1]:.2f} us\n"
                f"- Time step (dt): {self.dt:.2f} us\n"
                f"- Sampling frequency (fs): {self.fs:.2f} MHz\n"
            )


class TimeModeDatasets(PolytecTimeModeData):
    """Class to concatenate several Polytec time mode datasets."""

    def __init__(self, file_path, distance, concat_axis):
        """
        Args:
            file_path (list of string): list of file paths to the UFF files
            distance (float): distance between scans for concatenation [mm]
            concat_axis (str): axis along which to concatenate the datasets ('x' or 'y')
        """

        assert concat_axis in ["x", "y"], "concat_axis must be 'x' or 'y'"

        self.file_path = file_path
        if not isinstance(distance, (list, np.ndarray)):
            distance = distance * np.ones(len(file_path) - 1)
        self.distance = distance
        self.concat_axis = concat_axis

        self.load_datasets()

        # keep the original data if the user wants to take spatial or temporal subsets
        self._x = self.x.copy()
        self._y = self.y.copy()
        self._ind_xy = np.arange(len(self._x))  # points currently selected (see get_ROI)
        self._vib = self.vib.copy()
        self._vib_volt = self.vib_volt.copy()
        self._ref_volt = self.ref_volt.copy()
        self._t = self.t.copy()

        # start time of the pulse
        self.start_time = self._t[np.argmax(self._ref_volt[0, :])]  # us

    def load_datasets(self):
        """Load several UFF files and extract the data.

        Returns class attributes:
            x0 (list of array): original x coordinates of each dataset [mm]
            y0 (list of array): original y coordinates of each dataset [mm]
            z0 (list of array): original z coordinates of each dataset [mm]
            estimated_spacing (list of float): estimated spacing between scan points for each dataset [mm]
            x (array 1 x n): concatenated x coordinates of scan points [mm]
            y (array 1 x n): concatenated y coordinates of scan points [mm]
            z (array 1 x n): concatenated z coordinates of scan points [mm]
            t (array 1 x nt): time samples [us]
            dt (float): time step [us]
            vib (array n x nt): vibration field data [mm or mm/s or mm/s^2]
            vib_volt (array n x nt): vibration voltage data [mV]
            ref_volt (array n x nt): reference voltage data [mV]
        """
        dataset = []
        for i in range(len(self.file_path)):
            ds = PolytecTimeModeData(self.file_path[i], load_mesh=False)
            # Shift the coordinates so that its center is at (0,0)
            dataset.append(ds)

        # ensure time consistency across datasets
        assert all(
            d.dt == dataset[0].dt for d in dataset
        ), "All datasets must have the same time step"
        assert all(
            np.all(d.t == dataset[0].t) for d in dataset
        ), "All datasets must have the same time samples"
        self.t = dataset[0].t
        self.dt = dataset[0].dt
        self.fs = dataset[0].fs

        self.vib = np.vstack([d.vib for d in dataset])
        self.vib_volt = np.vstack([d.vib_volt for d in dataset])
        self.ref_volt = np.vstack([d.ref_volt for d in dataset])

        # store estimated spacing
        self.estimated_spacing = [d.estimated_spacing for d in dataset]

        # store original coordinates
        self.x0 = [d.x for d in dataset]
        self.y0 = [d.y for d in dataset]
        self.z0 = [d.z for d in dataset]

        # concatenate coordinates with shifts (=self.distance)
        self.concatenate_shifted_coordinates()

    def concatenate_shifted_coordinates(self):
        """Concatenate the coordinates of the datasets to avoid overlap."""
        self.x = self.x0.copy()
        self.y = self.y0.copy()
        self.z = self.z0.copy()
        n = len(self.x0)
        for i in range(n):
            if self.concat_axis == "x" and i > 0:
                self.x[i] = self.x0[i] + np.sum(self.distance[:i])
            elif self.concat_axis == "y" and i > 0:
                self.y[i] = self.y0[i] + np.sum(self.distance[:i])
            else:
                pass
        self.x = np.hstack(self.x)
        self.y = np.hstack(self.y)
        self.z = np.hstack(self.z)

        self.set_zero_coordinate_as("bottom left")

    def update_distance_between_scans(self, distance):
        """Update the distance between scans for concatenation.

        Args:
            distance (float): new distance between scans for concatenation [mm]
        """
        n = len(self.x0)
        if not isinstance(distance, (list, np.ndarray)):
            distance = distance * np.ones(n - 1)
        self.distance = distance

        self.concatenate_shifted_coordinates()

        # the new coordinates become the original ones, then the current ROI is applied again
        self._x = self.x.copy()
        self._y = self.y.copy()
        self.x = self._x[self._ind_xy]
        self.y = self._y[self._ind_xy]

    def __repr__(self):
        """
        Return a string representation of the object for interactive sessions.
        """
        return (
            f"Concatenation of Vibrometer scan data in the time domain:\n"
            f"- Number of datasets: {len(self.x0)}\n"
            f"- Total number of scanning points: {len(self.x)}\n"
            f"- Estimated point spacing per dataset: {[f'{s:.2f}' for s in self.estimated_spacing]} mm\n"
            f"- Number of time samples: {len(self.t)}\n"
            f"- Time samples (t): {self.t[0]:.2f} to {self.t[-1]:.2f} us\n"
            f"- Time step (dt): {self.dt:.2f} us\n"
        )
