# Analysis of Polytec laser vibrometer data in Python

`vibrometer` is a small Python library to load, process and plot scans measured with a Polytec laser vibrometer.

The Polytec software already covers standard analyses. For more complex ones, the data can be exported in the universal file format and analysed with this library:

- **Time mode** (`.uff`): animate the wave propagation, measure times of flight, filter in time and space, extract amplitude and phase at a given frequency, concatenate several scans.
- **FFT mode** (`.unv`): plot the spectrum at one point, or the amplitude and phase of the whole scan at one frequency.
- **Both**: interpolate the scan points on a regular 2D grid.

## 1) Export data from the Polytec software

```
File > Export > Universal File
```

Save the file as `.uff` (time mode) or `.unv` (FFT mode).

## 2) Installation

The project is managed with [uv](https://docs.astral.sh/uv/). The example data is stored with [Git LFS](https://git-lfs.com/), which must be installed before cloning the repository.

In the base folder of the repository, run

```sh
uv sync
```

This creates a `.venv` with the package (editable) and the locked dependencies. Then start Jupyter with

```sh
uv run jupyter lab
```

## 3) Quick start

Positions are in mm, times in µs and frequencies in MHz. `vib` contains one row per scan point, in mm, mm/s or mm/s² depending on the exported quantity.

### Time mode

```python
import matplotlib.pyplot as plt
from vibrometer.time_polytec import PolytecTimeModeData
from vibrometer.plot import plot_amp_phase

scan = PolytecTimeModeData("data/time_domain_acquisition.uff")
print(scan)

# keep the propagation before any reflection
scan.get_time_subset(6.46, 16.0)  # us

# amplitude and phase at 2.25 MHz
field = scan.get_complex_field(2.25)
plot_amp_phase(field, scan.x, scan.y)
plt.show()
```

### FFT mode

```python
import matplotlib.pyplot as plt
from vibrometer.fft_polytec import PolytecFFTdata
from vibrometer.plot import plot_amp_phase

scan = PolytecFFTdata("data/fft_scan_example_hologram.unv")
print(scan)

# spectrum at the scan point closest to x = 1 mm, y = 5 mm
scan.plot_spectrum(scan.get_data_1_point(1, 5))

# amplitude and phase at 2.25 MHz
field = scan.get_data_1_frequency(2.25)
plot_amp_phase(field, scan.x, scan.y)
plt.show()
```

## 4) Example notebooks

The notebooks in `notebooks/` are complete working examples:

| Notebook | Content |
| --- | --- |
| `example_of_time_analysis.ipynb` | Time mode: speed of sound from times of flight, correction of the point spacing, wavelength check |
| `example_of_time_analysis2.ipynb` | Time mode: phase distribution of a vibrating plate, interpolation on a 2D grid, rotation and cropping |
| `example_of_concatenation_of_time_domain_data.ipynb` | Time mode: concatenation of several scans to cover a large field of view |
| `example_of_fft_analysis.ipynb` | FFT mode: measured amplitude and phase of a transducer or hologram |
| `example_of_manual_loading_for_large_files.ipynb` | Reading only selected points of a file directly with `pyuff` |

## 5) Tests

```sh
uv run pytest
```

The tests check the main functions on synthetic data, and compare the analyses of the example notebooks with their expected values. See [tests/README.md](tests/README.md) for details.

## 6) Citation

This code was used in the following paper. If it is useful for your work, please cite:

> O. Demeulenaere, N. Ustimenko, A. G. Athanassiadis, L. Gulati, C. Rockstuhl, P. Fischer, "Ultrasonic metamaterial at MHz frequencies using microstructured glass", *Science Advances* **12**(43), eaef0666 (2026). [doi:10.1126/sciadv.aef0666](https://doi.org/10.1126/sciadv.aef0666)

```bibtex
@article{demeulenaere2026ultrasonic,
  title   = {Ultrasonic metamaterial at {MHz} frequencies using microstructured glass},
  author  = {Demeulenaere, Oscar and Ustimenko, Nikita and Athanassiadis, Athanasios G. and Gulati, Lovish and Rockstuhl, Carsten and Fischer, Peer},
  journal = {Science Advances},
  volume  = {12},
  number  = {43},
  pages   = {eaef0666},
  year    = {2026},
  doi     = {10.1126/sciadv.aef0666}
}
```

## 7) Authors

- Oscar Demeulenaere (author)
- [Athanasios G. Athanassiadis](https://github.com/thanasi) (contributor: meshing, IO & misc)

## 8) License

The code, notebooks and documentation of this project are distributed under the [MIT License](LICENSE).

The license does not cover:

- `data/`: the example measurements are provided to run the notebooks and tests.
- `uff docs/`: these texts come from the [University of Cincinnati website](https://www.ceas3.uc.edu/sdrluff/all_files.php) and belong to their authors.
