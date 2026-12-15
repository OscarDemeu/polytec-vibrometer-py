"""Shared fixtures: small synthetic scans, and the example scans of the data/ folder."""

import copy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window when plotting

import matplotlib.pyplot as plt
import numpy as np
import pytest

from vibrometer.fft_polytec import PolytecFFTdata
from vibrometer.time_polytec import PolytecTimeModeData

DATA = Path(__file__).parents[1] / "data"


def data_file(name):
    """Path of an example file. Skip the test if it was not downloaded with Git LFS."""
    path = DATA / name
    if not path.exists() or path.stat().st_size < 1000:  # a Git LFS pointer is ~130 bytes
        pytest.skip(f"{name} not available (run 'git lfs pull')")
    return str(path)


def grid_points(nx=11, ny=9, dx=1.0, dy=0.5):
    """Scan points on a regular grid centered on (0, 0), column by column [mm]."""
    x = (np.arange(nx) - (nx - 1) / 2) * dx
    y = (np.arange(ny) - (ny - 1) / 2) * dy
    X, Y = np.meshgrid(x, y, indexing="ij")
    return X.ravel(), Y.ravel()


@pytest.fixture
def time_scan():
    """Synthetic time scan: 3 mm/s cosine at 1 MHz with a phase of -x/2 rad.

    99 points, 1000 time samples from 0 to 49.95 us (50 full periods).
    """
    scan = PolytecTimeModeData.__new__(PolytecTimeModeData)  # do not read a file
    scan.x, scan.y = grid_points()
    scan.dt = 0.05  # us
    scan.fs = 1 / scan.dt  # MHz
    scan.t = np.arange(1000) * scan.dt
    scan.vib = 3 * np.cos(2 * np.pi * 1.0 * scan.t - scan.x[:, None] / 2)
    scan.vib_volt = scan.vib / 10
    scan.ref_volt = np.zeros_like(scan.vib)
    scan.estimated_spacing = scan._estimate_spacing()
    for name in ("x", "y", "t", "vib", "vib_volt", "ref_volt"):
        setattr(scan, "_" + name, getattr(scan, name).copy())
    scan._ind_xy = np.arange(len(scan.x))
    return scan


@pytest.fixture(scope="session")
def _time_scan_1():
    return PolytecTimeModeData(data_file("time_domain_acquisition.uff"))


@pytest.fixture(scope="session")
def _time_scan_2():
    return PolytecTimeModeData(data_file("time_domain_acquisition_2.uff"))


@pytest.fixture(scope="session")
def _fft_hologram():
    return PolytecFFTdata(data_file("fft_scan_example_hologram.unv"))


# The files are read once, and each test gets its own copy that it can modify
@pytest.fixture
def time_scan_1(_time_scan_1):
    """Scan of example_of_time_analysis.ipynb (pulse in a glass block)."""
    return copy.deepcopy(_time_scan_1)


@pytest.fixture
def time_scan_2(_time_scan_2):
    """Scan of example_of_time_analysis2.ipynb (vibrating plate)."""
    return copy.deepcopy(_time_scan_2)


@pytest.fixture
def fft_hologram(_fft_hologram):
    """Scan of example_of_fft_analysis.ipynb (hologram)."""
    return copy.deepcopy(_fft_hologram)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")
