"""Amplitude/phase, rotation, cropping and plots of 2D grids (utils.py, plot.py)."""

import numpy as np
import pytest

from vibrometer.plot import plot_amp_phase, plot_amp_phase_from_grid, plot_grid
from vibrometer.utils import crop_image_by_pixels, crop_nan_edges, get_ampl_phase, rotate_image


def test_ampl_phase():
    amplitude, phase = get_ampl_phase(np.array([2j, -1, complex(-0.0, 0.0)]))
    np.testing.assert_allclose(amplitude, [2, 1, 0])
    np.testing.assert_allclose(phase, [np.pi / 2, np.pi, 0])  # the phase of 0 is set to 0


@pytest.mark.parametrize("ny", [201, 101])  # square and non-square pixels
def test_rotate_image_keeps_distances(ny):
    """A spot 6 mm from the center stays at 6 mm, at the expected angle."""
    extent = (-10, 10, -10, 10)
    x, y = np.linspace(-10, 10, 201), np.linspace(-10, 10, ny)
    X, Y = np.meshgrid(x, y)
    rotated, new_extent = rotate_image(np.exp(-((X - 6) ** 2 + Y**2)), extent, 10)
    assert new_extent == extent
    j, i = np.unravel_index(np.nanargmax(rotated), rotated.shape)
    assert np.hypot(x[i], y[j]) == pytest.approx(6, abs=0.15)
    assert abs(np.degrees(np.arctan2(y[j], x[i]))) == pytest.approx(10, abs=1.5)


def test_crop_nan_edges():
    image = np.full((6, 5), np.nan)
    image[1:4, 2:4] = 1
    cropped, extent = crop_nan_edges(image, (0, 4, 0, 5))
    assert cropped.shape == (3, 2)
    assert extent == (2, 3, 1, 3)


def test_crop_image_by_pixels():
    image = np.arange(30).reshape(6, 5)
    cropped, extent = crop_image_by_pixels(image, (0, 4, 0, 5), n_pixels_left=1, n_pixels_top=2)
    np.testing.assert_array_equal(cropped, image[:4, 1:])
    assert extent == (1, 4, 0, 3)


def test_plot_grid_pixels_are_centered():
    """extent gives pixel centers, so the image extends half a pixel further."""
    fig = plot_grid(np.ones((6, 5)), extent=(0, 4, 0, 5))
    assert tuple(fig.axes[0].images[0].get_extent()) == (-0.5, 4.5, -0.5, 5.5)


def test_amp_phase_plots_run(time_scan):
    field = time_scan.get_complex_field(1.0)
    assert len(plot_amp_phase(field, time_scan.x, time_scan.y).axes) == 4  # 2 plots, 2 color bars
    grid, extent = time_scan.get_grid_data(field, 0.5, 0.5)
    assert len(plot_amp_phase_from_grid(grid, extent).axes) == 4
