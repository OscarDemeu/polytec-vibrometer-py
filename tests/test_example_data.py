"""Analyses of the example notebooks on the data/ files, compared with the values they display."""

import numpy as np
import pytest
from conftest import data_file
from scipy.signal import find_peaks

from vibrometer.fft_polytec import PolytecFFTdata
from vibrometer.time_polytec import PolytecTimeModeData, TimeModeDatasets, get_real_yspacing

# half of the last digit displayed in the notebooks
D2, D3 = 0.005, 0.0005


### example_of_time_analysis.ipynb ###
def test_time_scan_1_loading(time_scan_1):
    assert time_scan_1.vib.shape == time_scan_1.ref_volt.shape == (6273, 532)
    assert time_scan_1.t[[0, -1]] == pytest.approx([6.016, 40.0])
    assert time_scan_1.start_time == pytest.approx(7.36)


def test_time_analysis_notebook(time_scan_1):
    """Speed of sound, corrected spacing, main frequency, then wavelength."""
    PT = time_scan_1
    dx = np.diff(PT.x).max()
    dy = np.abs(np.diff(PT.y[0:30])).max()
    assert [dx, dy] == pytest.approx([0.64, 0.43], abs=D2)

    # speed of sound from the direct and reflected pulses
    idx_probes, _ = PT.get_vertical_probes(8.90, [-1.15, 20.72], dy)
    PT.get_time_subset(6.46, 16.0)
    tof1 = PT.get_probe_tof(idx_probes, method="max")
    PT.get_time_subset(25, 34)
    tof2 = PT.get_probe_tof(idx_probes, method="max")
    cL = 2 * 50 / (tof2 - tof1)
    assert np.mean(cL) == pytest.approx(5.839, abs=D3)
    assert np.std(cL) == pytest.approx(0.061, abs=D3)

    # corrected spacing
    PT.get_time_subset(6.59, 12.8)
    idx, x, y = PT.get_coordinate(np.array([8.89, 8.91]), np.array([26.29, 19.01]))
    tofs = PT.get_probe_tof(idx, method="max")
    dy2 = get_real_yspacing((x[0], y[0]), (x[1], y[1]), tofs[0], tofs[1], np.mean(cL), dy)
    dx2 = dx * dy2 / dy
    assert [dx2, dy2] == pytest.approx([0.46, 0.31], abs=D2)
    PT.x = PT.x * dx2 / dx
    PT.y = PT.y * dy2 / dy
    PT.set_zero_coordinate_as("center")

    # main frequency
    PT.get_time_subset(6.46, 16.0)
    freqs = np.arange(1, 4, 0.05)
    amplitudes = [np.abs(PT.get_complex_field(f)[idx[0]]) for f in freqs]
    assert freqs[np.argmax(amplitudes)] == pytest.approx(2.25)

    # wavelength
    dx = np.diff(PT.x).max()
    dy = np.abs(np.diff(PT.y[0:5])).max()
    grid, _ = PT.get_grid_data(PT.get_complex_field(2.25), dx, dy)
    phase = np.angle(grid)
    peaks, _ = find_peaks(phase[:, int(2 * phase.shape[1] / 3)])
    expected = np.mean(cL) / 2.25
    measured = np.mean(np.diff(peaks)) * dy2
    assert [expected, measured] == pytest.approx([2.59, 2.62], abs=D2)
    assert 100 * abs(expected - measured) / expected == pytest.approx(1.10, abs=D2)


### example_of_time_analysis2.ipynb ###
def test_time_analysis2_notebook(time_scan_2):
    """Spacing corrected with a known distance on the sample, then main frequency."""
    PT = time_scan_2
    assert PT.vib.shape == (3811, 938)
    n = 10
    _, x, y = PT.get_coordinate(np.array([-26.99, -26.79, -16.54]), np.array([23.83, 18.47, 24.21]))
    dy = np.hypot(x[1] - x[0], y[1] - y[0]) / n
    dx = np.hypot(x[2] - x[0], y[2] - y[0]) / n
    assert [dx, dy] == pytest.approx([1.05, 0.54], abs=D2)

    _, x, y = PT.get_coordinate(np.array([-26.34, 18.60]), np.array([7.18, 8.81]))
    scale = 25.04 / np.hypot(x[1] - x[0], y[1] - y[0])
    assert [dx * scale, dy * scale] == pytest.approx([0.58, 0.30], abs=D2)

    idx, _, _ = PT.get_coordinate(-2.71, -9.14)
    PT.x, PT.y = PT.x * scale, PT.y * scale
    PT.get_time_subset(10, 25)
    freqs = np.arange(0.1, 10, 0.05)
    amplitudes = [np.abs(PT.get_complex_field(f)[idx]) for f in freqs]
    assert freqs[np.argmax(amplitudes)] == pytest.approx(0.55)


### example_of_concatenation_of_time_domain_data.ipynb ###
def test_concatenation_notebook():
    path = data_file("time_domain_acquisition_2.uff")
    PT = TimeModeDatasets([path, path], 50, "y")
    n = 3811
    assert len(PT.x) == len(PT.vib) == 2 * n
    assert (PT.x.min(), PT.y.min()) == (0, 0)
    np.testing.assert_allclose(PT.y[n:] - PT.y[:n], 50)
    np.testing.assert_allclose(PT.x[n:], PT.x[:n])

    PT.get_time_subset(3, 17)
    assert PT.t[[0, -1]] == pytest.approx([3.01, 16.99], abs=D2)

    # the new distance is kept by the region of interest
    PT.update_distance_between_scans(60)
    np.testing.assert_allclose(PT.y[n:] - PT.y[:n], 60)
    PT.get_ROI([0, 10], [0, 200])
    assert 0 < len(PT.x) == len(PT.vib) < 2 * n
    PT.reset_ROI()
    np.testing.assert_allclose(PT.y[n:] - PT.y[:n], 60)

    PT.lp_spatial_gaussian_filter()
    assert PT.vib.shape[0] == 2 * n


### example_of_fft_analysis.ipynb ###
def test_fft_notebook(fft_hologram):
    PF = fft_hologram
    assert PF.vib.shape == (18765, 65)
    assert PF.estimated_spacing == pytest.approx(0.26, abs=D2)
    assert PF.f[[0, -1]] == pytest.approx([2.20, 2.30])
    assert PF.df == pytest.approx(0.0016, abs=0.00005)
    spectrum = PF.get_data_1_point(1, 5)
    assert PF.f[np.argmax(np.abs(spectrum))] == pytest.approx(2.25)


def test_fft_frequency_selection(fft_hologram):
    """The closest measured frequency is used, and frequencies outside the range are refused."""
    PF = fft_hologram
    for i in (0, 1, 32, 64):
        np.testing.assert_array_equal(PF.get_data_1_frequency(PF.f[i]), PF.vib[:, i])
    np.testing.assert_array_equal(PF.get_data_1_frequency(PF.f[1] + PF.df / 4), PF.vib[:, 1])
    with pytest.raises(ValueError, match="outside the measured range"):
        PF.get_data_1_frequency(3.0)


def test_fft_roi(fft_hologram):
    PF = fft_hologram
    vib = PF.vib.copy()
    PF.get_ROI([-5, 5], [0, 5])
    assert 0 < len(PF.x) == len(PF.vib) < 18765
    assert np.abs(PF.x).max() <= 5 and PF.y.min() >= 0
    PF.reset_ROI()
    np.testing.assert_array_equal(PF.vib, vib)


### only_headers ###
@pytest.mark.parametrize(
    "cls, name",
    [
        (PolytecTimeModeData, "time_domain_acquisition_2.uff"),
        (PolytecFFTdata, "fft_scan_example_transducer.unv"),
    ],
)
def test_only_headers_gives_same_geometry(cls, name):
    path = data_file(name)
    headers, full = cls(path, only_headers=True), cls(path)
    assert headers.vib is None
    np.testing.assert_array_equal(headers.x, full.x)
    np.testing.assert_array_equal(headers.y, full.y)
    np.testing.assert_array_equal(headers.mesh.triangles, full.mesh.triangles)
    assert "only headers loaded" in repr(headers)
