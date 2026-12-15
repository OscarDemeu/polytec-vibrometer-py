"""Time subsets, times of flight, filters and complex field, on synthetic data (time_polytec.py)."""

import numpy as np
import pytest

from vibrometer.time_polytec import get_real_yspacing, tof_detection


### Time subsets ###
def test_time_subset_and_reset(time_scan):
    time_scan.get_time_subset(10, 20)
    assert time_scan.t[0] >= 10 and time_scan.t[-1] <= 20
    assert time_scan.vib.shape == (99, len(time_scan.t))
    time_scan.reset_time_subset()
    assert time_scan.vib.shape == (99, 1000)


def test_time_subset_overwrite(time_scan):
    time_scan.get_time_subset(10, 20, overwrite=True)
    time_scan.reset_time_subset()
    assert time_scan.t[0] >= 10 and time_scan.t[-1] <= 20


def test_time_subset_after_rescaling_coordinates(time_scan):
    """Rescaling or shifting x and y must not remove points from vib."""
    time_scan.x = time_scan.x * 0.5
    time_scan.set_zero_coordinate_as("bottom left")
    time_scan.get_time_subset(10, 20)
    assert len(time_scan.x) == len(time_scan.vib) == 99


def test_time_subset_keeps_roi(time_scan):
    time_scan.get_ROI([0, 2], [-1, 1])
    time_scan.x = time_scan.x * 0.5
    time_scan.get_time_subset(10, 20)
    assert len(time_scan.x) == len(time_scan.vib) == len(time_scan.ref_volt) == 15


### Times of flight ###
def pulse(t, t0, f=1.0, width=1.5):
    """Gaussian pulse with its maximum at t0."""
    return np.exp(-(((t - t0) / width) ** 2)) * np.cos(2 * np.pi * f * (t - t0))


@pytest.mark.parametrize("method", ["max", "envelope"])
def test_tof_is_pulse_center(method):
    t = np.arange(1000) * 0.05
    assert t[tof_detection(pulse(t, 20), method=method)] == pytest.approx(20, abs=0.05)


def test_tof_default_method_is_max(time_scan):
    signal = pulse(time_scan.t, 20)
    assert tof_detection(signal) == tof_detection(signal, method="max")
    time_scan.vib[0] = signal
    assert time_scan.get_probe_tof(0) == pytest.approx(20, abs=0.05)


def test_tof_peak_is_first_peak_above_threshold():
    """With periods of 1 us, the peaks before the maximum are at 19, 18... us."""
    t = np.arange(1000) * 0.05
    assert t[tof_detection(pulse(t, 20), method="peak", rel_height=0.5)] == pytest.approx(19, abs=0.1)
    assert t[tof_detection(pulse(t, 20), method="peak", rel_height=0.9)] == pytest.approx(20, abs=0.1)


def test_tof_adaptive_threshold_detects_start():
    t = np.arange(1000) * 0.05
    noise = np.random.default_rng(0).normal(0, 1e-3, len(t))
    assert 14 < t[tof_detection(pulse(t, 20) + noise, method="adaptive_threshold", nb_std=8)] < 19


def test_tof_unknown_method():
    with pytest.raises(ValueError):
        tof_detection(np.ones(10), method="unknown")


def test_probe_tof_uses_current_time_axis(time_scan):
    time_scan._vib = np.array([pulse(time_scan._t, 15 + x) for x in time_scan._x])
    time_scan.get_time_subset(5, 30)
    idx, xy = time_scan.get_horizontal_probes(0, [-5, 5], 1)
    np.testing.assert_allclose(time_scan.get_probe_tof(idx, method="max"), 15 + xy[:, 0], atol=0.05)


def test_real_yspacing():
    """2 us at 5 mm/us is 10 mm, for points 5 mm apart in the file: the spacing doubles."""
    assert get_real_yspacing((0, 0), (0, 5), 1, 3, 5, 0.5) == pytest.approx(1.0)


### Complex field ###
@pytest.mark.parametrize("mode", ["fourrieroverlapintegral", "rfft"])
def test_complex_field_amplitude_and_phase(time_scan, mode):
    """3 cos(wt - x/2) gives 3 exp(+i x/2), in both modes."""
    field = time_scan.get_complex_field(1.0, mode=mode)
    np.testing.assert_allclose(field, 3 * np.exp(1j * time_scan.x / 2), atol=1e-6)


def test_max_and_rms_fields(time_scan):
    np.testing.assert_allclose(time_scan.get_max_field(), 3, rtol=0.02)
    np.testing.assert_allclose(time_scan.get_rms_field(), 3 / np.sqrt(2), rtol=1e-6)


### Filters ###
def test_bandpass_filter(time_scan):
    """1 MHz is kept and 5 MHz is removed."""
    time_scan.vib = time_scan.vib + 3 * np.cos(2 * np.pi * 5.0 * time_scan.t)
    time_scan.bandpass_time_filter(0.5, 2)
    assert np.abs(time_scan.get_complex_field(1.0)).mean() == pytest.approx(3, rel=0.05)
    assert np.abs(time_scan.get_complex_field(5.0)).max() < 0.03


def test_spatial_filter_keeps_uniform_field(time_scan):
    time_scan.vib = np.ones_like(time_scan.vib)
    time_scan.lp_spatial_gaussian_filter()
    np.testing.assert_allclose(time_scan.vib, 1)


def test_spatial_filter_weights(time_scan):
    """A single point is spread with normalised Gaussian weights, the point itself counting once."""
    k = time_scan.get_coordinate(0, 0)[0]
    point = np.zeros_like(time_scan.vib)
    point[k] = 1
    radius, sigma = 1.5, 0.75
    d = np.hypot(time_scan.x, time_scan.y)
    w = np.exp(-(d**2) / (2 * sigma**2)) * (d <= radius)

    time_scan.vib = point.copy()
    time_scan.lp_spatial_gaussian_filter(radius=radius, sigma=sigma)
    assert time_scan.vib[k, 0] == pytest.approx(1 / w.sum())

    time_scan.vib = point.copy()
    time_scan.lp_spatial_gaussian_filter(radius=radius, sigma=sigma, include_self=False)
    assert time_scan.vib[k, 0] == 0
