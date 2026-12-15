"""Point lookup, probes, region of interest and gridding, on synthetic data (base_polytec.py)."""

import numpy as np
import pytest


def test_estimated_spacing(time_scan):
    assert time_scan._estimate_spacing() == pytest.approx(0.5)


def test_get_coordinate_returns_closest_point(time_scan):
    idx, x, y = time_scan.get_coordinate(2.1, -0.9)
    assert (x, y) == (2.0, -1.0)
    assert (time_scan.x[idx], time_scan.y[idx]) == (x, y)


def test_get_coordinate_near_the_axes(time_scan):
    """The tolerance is a distance, not relative to the coordinate, so it works near 0."""
    assert time_scan.get_coordinate(0, 0)[1:] == (0, 0)
    assert time_scan.get_coordinate(0.1, 0.1)[1:] == (0, 0)


def test_get_coordinate_array(time_scan):
    idx, x, y = time_scan.get_coordinate(np.array([0, 3.1]), np.array([1.0, 0]))
    assert len(idx) == 2
    np.testing.assert_allclose(x, [0, 3])
    np.testing.assert_allclose(y, [1, 0])


def test_get_coordinate_outside_scan(time_scan):
    with pytest.raises(ValueError, match="No scan point within"):
        time_scan.get_coordinate(50, 0)
    time_scan.get_coordinate(50, 0, max_dist=100)  # accepted if asked explicitly


def test_probes(time_scan):
    idx, xy = time_scan.get_vertical_probes(1, [-2, 2], 0.5)
    np.testing.assert_allclose(xy, np.column_stack([np.ones(9), np.linspace(-2, 2, 9)]))
    idx, xy = time_scan.get_horizontal_probes(1, [-5, 5], 1)
    np.testing.assert_allclose(xy, np.column_stack([np.linspace(-5, 5, 11), np.ones(11)]))
    idx, xy = time_scan.get_nxn_probes(0, 0, 1, 0.5, n=3)
    assert len(np.unique(idx)) == 9
    np.testing.assert_allclose(xy.mean(axis=0), 0)


def test_set_zero_coordinate(time_scan):
    """mode is the first argument: passing center first used to break callers."""
    time_scan.set_zero_coordinate_as("bottom left")
    assert (time_scan.x.min(), time_scan.y.min()) == (0, 0)
    time_scan.set_zero_coordinate_as("center")
    assert time_scan.x.min() == -time_scan.x.max()
    time_scan.set_zero_coordinate_as(center=(1, 2))
    assert time_scan.x.min() == -6 and time_scan.y.min() == -4


def test_roi_and_reset(time_scan):
    time_scan.get_ROI([0, 2], [-1, 1])
    assert len(time_scan.x) == 3 * 5
    assert time_scan.vib.shape == (15, 1000)
    # the signals still belong to the right points
    np.testing.assert_allclose(time_scan.vib[:, 0], 3 * np.cos(time_scan.x / 2))
    time_scan.reset_ROI()
    assert len(time_scan.x) == len(time_scan.vib) == 99


def test_grid_data(time_scan):
    """A linear field is interpolated exactly, at the positions given by extent."""
    grid, extent = time_scan.get_grid_data(2 * time_scan.x + time_scan.y, 0.3, 0.3, method="linear")
    ny, nx = grid.shape
    assert extent[0] == -5 and extent[1] <= 5 and extent[2] == -2 and extent[3] <= 2
    X, Y = np.meshgrid(np.linspace(*extent[:2], nx), np.linspace(*extent[2:], ny))
    assert X[0, 1] - X[0, 0] == pytest.approx(0.3)
    np.testing.assert_allclose(grid, 2 * X + Y, atol=1e-9)  # also checks that there is no NaN
