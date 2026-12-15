#################################################################
# fft_polytec.py
# class to handle frequency domain Polytec data
# @author : Oscar DEMEULENAERE
#
# CHANGELOG
# 
#################################################################

import pyuff
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation

from vibrometer.base_polytec import PolytecBaseData
from vibrometer.utils import get_ampl_phase

class PolytecFFTdata(PolytecBaseData):   
    """Class to handle Polytec FFT mode data."""
    def __init__(self, file_path, only_headers=False, load_mesh=True):
        self.file_path = file_path
        self.only_headers = only_headers
        self.load_mesh = load_mesh

        self.load_data()

        self.estimated_spacing = self._estimate_spacing()

        # keep the original data if the user wants to take spatial subsets
        self._x = self.x.copy()
        self._y = self.y.copy()
        self._vib = None if self.only_headers else self.vib.copy()

    def load_data(self):
        """Loads a universal file and extracts the data.

        Returns class attributes:
            x (array 1 x n): x coordinates of all the points (mm)
            y (array 1 x n): y coordinates of all the points (mm)
            f (array 1 x nf): frequency samples (MHz)
            vib (array n x nf): vibration data (complex) (mm/s or mm/s^2)
            triangles (array nt x 3): triangles for plotting the mesh
            mesh (Triangulation): mesh object for plotting
        """
        uff_file = pyuff.UFF(self.file_path)
        if self.only_headers:
            # only the geometry (nodes = set 2, mesh = set 3) is needed
            data = {i: uff_file.read_sets(i) for i in (2, 3)}
        else:
            data = uff_file.read_sets()

        # Get geometry
        self.x = data[2]['x'] * 1e3 #mm
        self.y = data[2]['y'] * 1e3 #mm
        nb_scanning_points = int(data[2]['node_nums'][-1])
        assert(nb_scanning_points == len(self.x))

        self.f = None
        self.vib = None

        if not self.only_headers:
            # check if all frequency samples stored are equal
            nb_frequency_samples = len(data[4]['x'])
            temp = np.zeros([len(data)-4, nb_frequency_samples], dtype=np.float32)
            for i in range(4, len(data)):
                assert(len(data[i]['x']) == nb_frequency_samples), f"Length of data {i} is not equal to the first one"
                temp[i-4,:] = data[i]['x']
            assert np.all(temp == temp[0, :]), "Not all rows of temp are equal"

            # In this case we take only one frequency sample data
            self.f = data[4]['x'] * 1e-6 # MHz
            self.df = np.unique(np.diff(self.f))[0]

            # preallocate data
            vib = np.zeros([nb_scanning_points, nb_frequency_samples], dtype=np.complex128)
            # loop over datasets
            for i in range(4, 4 + nb_scanning_points):
                temp = data[i]['data'] * 1e3
                vib[i - 4, :] = temp
                
            self.vib = vib

        self.nb_triangles = None
        self.mesh = None

        if self.load_mesh:
            if 91 in data[3].keys():
                # load mesh for plotting
                triangles = np.array([s['nodes_nums'] for s in data[3][91]]) - 1
                tri = Triangulation(self.x,self.y,triangles=triangles)
                self.nb_triangles = triangles.shape[0]
                self.mesh = tri
            
        
    ### Methods to take subsets of the data ###
    def get_ROI(self, xlim_ROI, ylim_ROI):
        """Extracts a region of interest (ROI) from x, y and vib.

        Args:
            xlim_ROI (1 x 2): limits of x coordinates for the ROI
            ylim_ROI (1 x 2): limits of y coordinates for the ROI

        Returns class attributes:
            x, y, vib but within xlim_ROI, ylim_ROI
        """
        ind_xy = self._get_ROI_indexes(xlim_ROI, ylim_ROI)
        self.x = self._x[ind_xy]
        self.y = self._y[ind_xy]
        if self._vib is not None:
            self.vib = self._vib[ind_xy, :]

    ### Methods for the vibration signal from 1 point ###
    def get_data_1_point(self, x0, y0):
        """Get the vibration data at a specific point.
        Args:
            x0 (float): x coordinate of the target position
            y0 (float): y coordinate of the target position

        Returns:
            (array 1 x nf): vibration data for 1 specific point (complex)
        """
        probe_idx, x_probe, y_probe = self.get_coordinate(x0, y0)
        vib_1_point = self.vib[probe_idx,:]
        return vib_1_point

    def plot_spectrum(self, vib_1_point, unit_magnitude = 'mm/s', unit_frequency = 'MHz'):
        """Plot the frequency response (amplitude and phase) for one position.
        Args:
            vib_1_point (array 1 x nf): vibration data for 1 specific point (complex)
            unit_magnitude (str, optional): Magnitude's unit. Defaults to 'm/s'.
            unit_frequency (str, optional): Frequency's unit. Defaults to 'MHz'.

        Returns:
            Figure: figure object
        """
        vib_magnitude, vib_phase = get_ampl_phase(vib_1_point)
                
        fig = plt.figure(figsize=(12, 6))

        plt.subplot(2, 1, 1)
        plt.plot(self.f, vib_magnitude, 'o-')
        plt.xlabel(f'Frequency [{unit_frequency}]')
        plt.ylabel(f'Magnitude [{unit_magnitude}]')
        plt.title('Magnitude')

        plt.subplot(2, 1, 2)
        plt.plot(self.f, vib_phase, 'o-')
        plt.xlabel(f'Frequency [{unit_frequency}]')
        plt.ylabel(f'Phase [radians]')
        plt.title('Phase')

        plt.tight_layout()
        plt.show()
        return fig
        
    ### Methods for the vibration signal from 1 frequency ###
    def get_data_1_frequency(self, f0):
        """Get the vibration data at the measured frequency closest to f0.

        Args:
            f0 (float): desired frequency [MHz], within the measured range

        Returns:
            (array 1 x n): vibration data for 1 specific frequency (complex)
        """
        if not (self.f[0] - self.df / 2 <= f0 <= self.f[-1] + self.df / 2):
            raise ValueError(f"f0 = {f0} MHz is outside the measured range: {self.f[0]:.4f} to {self.f[-1]:.4f} MHz")
        vib_1_frequency = self.vib[:, np.argmin(np.abs(self.f - f0))]
        return vib_1_frequency
    
    def __repr__(self):
        """
        Return a string representation of the object for interactive sessions.
        """
        if self.only_headers:
            return (f"Vibrometer scan data in the frequency domain (only headers loaded):\n"
                    f"- Number of scanning points: {len(self.x)}\n"
                    f"- Estimated point spacing: {self.estimated_spacing:.2f} mm\n"
                    f"- Number of frequency samples: Not loaded\n"
                    f"- Frequency samples (f): Not loaded\n"
                    f"- Frequency step (df): Not loaded\n")
        else:
            return (f"Vibrometer scan data in the frequency domain:\n"
                    f"- Number of scanning points: {len(self.x)}\n"
                    f"- Estimated point spacing: {self.estimated_spacing:.2f} mm\n"
                    f"- Number of frequency samples: {len(self.f)}\n"
                    f"- Frequency samples (f): {self.f[0]:.2f} to {self.f[-1]:.2f} MHz\n"
                    f"- Frequency step (df): {self.df:.4f} MHz\n")