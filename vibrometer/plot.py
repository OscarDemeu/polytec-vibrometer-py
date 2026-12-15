#################################################################
# plot.py
# standard functions for plotting
# @author : Oscar DEMEULENAERE
#
# CHANGELOG
# 
#################################################################

import numpy as np
from numpy import pi
import matplotlib.pyplot as plt
from vibrometer.utils import get_ampl_phase

# Scientific color map
# - Perceptually uniform
# - Perceptually ordered
# - Colour-vision-deficiency (CVD) friendly
from cmcrameri import cm

### From a point cloud
def plot_field(field, x, y, probes=None, ax=None, title=None, cmap=cm.navia, cmin=0, cmax=None, cbar_label=None, unit_dim = 'mm', transparent=False, cbar_ticks=None, cbar_ticklabels=None):
    """Plot the vibration field from a point cloud.
    Args:
        field (array 1 x n): vibration field (as a point cloud)
        x (array 1 x n): x coordinates of the cloud of points.
        y (array 1 x n): y coordinates of the cloud of points.
        probes (array n x 2, optional): x and y coordinates of probes (mm)
        ax (matplotlib.axes.Axes, optional): Existing axes to plot into. If None, a new figure and axes are created. Defaults to None.
        title (str, optional): title of the plot. Defaults to ''.
        cmap (str, optional): Colormap for the plot.
        cmin (float, optional): minimum value for the color map. Defaults to 0.
        cmax (float, optional): maximum value for the color map.
        cbar_label (string, optional): label for the color bar.
        unit_dim (str, optional): Unit of x and y. Defaults to 'mm'.
        transparent (bool, optional): If True, the background of the figure is transparent. Defaults to False.
        cbar_ticks (list, optional): Custom ticks for the color bar. Defaults to None.
        cbar_ticklabels (list, optional): Custom tick labels for the color bar. Defaults to None.

    Returns:
        fig : figure object
    """

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    if cmax is None:
        cmax = field.max()

    sc = ax.scatter(x, y, c=field, cmap=cmap, vmin=cmin, vmax=cmax)

    if probes is not None:
        if probes.ndim == 2:
            ax.scatter(probes[:,0], probes[:,1], c='r', s=20, marker='*')
        else:
            ax.scatter(x[probes], y[probes], c='r', s=20, marker='*')

    if cbar_label is not None:
        cbar = fig.colorbar(sc, ax=ax, fraction=0.046)
        # place label on top of the colorbar
        cbar.ax.set_title(cbar_label, pad=10)
    else:
        cbar = fig.colorbar(sc, ax=ax, fraction=0.046)

    if cbar_ticks is not None:
        cbar.set_ticks(cbar_ticks)
        if cbar_ticklabels is not None:
            cbar.set_ticklabels(cbar_ticklabels)

    if title is not None:
        ax.set_title(title)

    ax.set_xlabel(f'x ({unit_dim})')
    ax.set_ylabel(f'y ({unit_dim})')
    ax.grid(True)
    ax.axis('equal')
    ax.set_aspect('equal', adjustable='box')

    if transparent:
        fig.patch.set_alpha(0.0)
        ax.patch.set_alpha(0.0)
        cbar.ax.patch.set_alpha(0.0)

    return fig

def plot_amp_phase(complex_field, x, y, probes = None, cmin = 0, cmax = None, unit_magnitude = 'mm/s', unit_dim = 'mm', transparent=False):
    """Plot the amplitude and phase of the complex vibration field from a point of cloud.
    Args:
        complex_field (complex array 1 x n): complex vibration field (as a point cloud)
        x (1 x n): x coordinates of the cloud of points
        y (1 x n): y coordinates of the cloud of points
        probes (2 x n2, optional): x and y coordinates of point probes to add to plot. Defaults to None.
        cmin (int, optional): minimum value for plotting. Defaults to 0.
        cmax (int, optional): maximum value for plotting.
        unit_magnitude (str, optional): Unit of Magnitude. Defaults to 'mm/s'.
        unit_dim (str, optional): Unit of x and y. Defaults to 'mm'.
        transparent (bool, optional): If True, the background of the figure is transparent. Defaults to False.
    
    Returns:
        figure object: plot
    """
    
    magnitude, phase = get_ampl_phase(complex_field)

    phase /= pi # Normalize phase to [-1, 1]

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    cmapA = cm.lajolla
    cmapP = cm.vik

    # Magnitude panel
    plot_field(magnitude, x, y, probes=probes, ax=axes[0],
               title='Magnitude', cmap=cmapA, cmin=cmin, cmax=cmax,
               cbar_label=f'{unit_magnitude}', unit_dim=unit_dim,
               transparent=transparent)

    # Phase panel
    plot_field(phase, x, y, probes=probes, ax=axes[1],
               title='Phase', cmap=cmapP, cmin=-1, cmax=1,
               cbar_label=None, unit_dim=unit_dim,
               cbar_ticks=[-1, 0, 1], cbar_ticklabels=['-π', '0', 'π'],
               transparent=transparent)

    plt.tight_layout()
    return fig

### From a 2D grid
def plot_grid(grid_data, extent=None, ax=None, title=None, cmap=cm.navia, cmin=0, cmax=None, cbar_label=None, unit_dim='mm', transparent=False, cbar_ticks=None, cbar_ticklabels=None):
    """Plot the vibration field from a 2D grid.
    Args:
        grid_data (2D array): vibration field (as a 2D grid)
        extent (1 x 4, optional): coordinates of the first and last grid points (x_min, x_max, y_min, y_max). Defaults to None.
        ax (matplotlib.axes.Axes, optional): Existing axes to plot into. If None, a new figure and axes are created. Defaults to None.
        title (str, optional): title of the plot. Defaults to ''.
        cmap (str, optional): Colormap for the plot.
        cmin (float, optional): minimum value for the color map. Defaults to 0.
        cmax (float, optional): maximum value for the color map.
        cbar_label (string, optional): label for the color bar.
        unit_dim (str, optional): Unit of x and y. Defaults to 'mm'.
        transparent (bool, optional): If True, the background of the figure is transparent. Defaults to False.
        cbar_ticks (list-like, optional): explicit tick positions for the colorbar.
        cbar_ticklabels (list-like, optional): explicit tick labels for the colorbar.
    Returns:
        fig : figure object
    """

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    if extent is None:
        im = ax.imshow(grid_data, cmap=cmap, origin ='lower')
    else:
        # extent gives the centers of the first and last pixels, imshow needs their outer edges
        ny, nx = grid_data.shape
        x_min, x_max, y_min, y_max = extent
        hx = (x_max - x_min) / (nx - 1) / 2
        hy = (y_max - y_min) / (ny - 1) / 2
        im = ax.imshow(grid_data, cmap=cmap, origin ='lower', extent=(x_min - hx, x_max + hx, y_min - hy, y_max + hy))
    
    if cmax is not None:
        im.set_clim(cmin, cmax)

    if cbar_label is not None:
        cbar = fig.colorbar(im, ax=ax, fraction=0.046)
        cbar.ax.set_title(cbar_label, pad=10)
    else:
        cbar = fig.colorbar(im, ax=ax, fraction=0.046)

    if cbar_ticks is not None:
        cbar.set_ticks(cbar_ticks)
        if cbar_ticklabels is not None:
            cbar.set_ticklabels(cbar_ticklabels)

    if title is not None:
        ax.set_title(title)

    ax.set_xlabel(f'x ({unit_dim})')
    ax.set_ylabel(f'y ({unit_dim})')
    ax.grid(True)
    ax.axis('equal')
    ax.set_aspect('equal', adjustable='box')

    if transparent:
        fig.patch.set_alpha(0.0)
        ax.patch.set_alpha(0.0)
        cbar.ax.patch.set_alpha(0.0)

    return fig


def plot_amp_phase_from_grid(complex_field, extent=None, cmin = 0, cmax = None, unit_magnitude = 'mm/s', unit_dim = 'mm', transparent=False):
    """Plot the amplitude and phase of the complex vibration field from a point of cloud.
    Args:
        complex_field (complex array 1 x n): complex vibration field (as a point cloud)
        extent (1 x 4, optional): coordinates of the first and last grid points (x_min, x_max, y_min, y_max). Defaults to None.
        cmin (int, optional): minimum value for plotting. Defaults to 0.
        cmax (int, optional): maximum value for plotting.
        unit_magnitude (str, optional): Unit of Magnitude. Defaults to 'mm/s'.
        unit_dim (str, optional): Unit of x and y. Defaults to 'mm'.
        transparent (bool, optional): If True, the background of the figure is transparent. Defaults to False.
    
    Returns:
        figure object: plot
    """
    
    magnitude, phase = get_ampl_phase(complex_field)

    phase /= pi # Normalize phase to [-1, 1]

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    cmapA = cm.lajolla
    cmapP = cm.vik

    # Magnitude panel
    plot_grid(magnitude, extent=extent, ax=axes[0],
              title='Magnitude', cmap=cmapA, cmin=cmin, cmax=cmax,
              cbar_label=f'{unit_magnitude}', unit_dim=unit_dim,
              transparent=transparent)

    # Phase panel — use ticks corresponding to -π, 0, π
    fig = plot_grid(phase, extent=extent, ax=axes[1],
                    title='Phase', cmap=cmapP, cmin=-1, cmax=1,
                    cbar_label=None, unit_dim=unit_dim,
                    cbar_ticks=[-1, 0, 1], cbar_ticklabels=['-π', '0', 'π'],
                    transparent=transparent)
    
    plt.tight_layout()
    return fig