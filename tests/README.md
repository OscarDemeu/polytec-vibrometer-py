# Tests

```sh
uv run pytest                                        # all tests
uv run pytest --ignore=tests/test_example_data.py    # synthetic data only (fast, no data files needed)
uv run pytest tests/test_images.py                   # one file
uv run pytest -k rotate                              # tests whose name contains "rotate"
```

| File | What is checked | Data |
| --- | --- | --- |
| `test_coordinates.py` | closest point, probes, origin, region of interest, interpolation on a grid | synthetic |
| `test_time_signals.py` | time subsets, times of flight, amplitude and phase at a frequency, filters | synthetic |
| `test_images.py` | amplitude/phase, rotation, cropping, position of the pixels in plots | synthetic |
| `test_example_data.py` | file loading, and the analyses of the notebooks compared with the values they display | files in `data/` |

The synthetic scan (`conftest.py`) is a 3 mm/s cosine at 1 MHz whose phase changes with x, so the exact result is known.

Reference values from the notebooks:

| Notebook | Values |
| --- | --- |
| `example_of_time_analysis` | speed of sound 5.839 ± 0.061 mm/µs; spacing 0.64 / 0.43 mm, corrected to 0.46 / 0.31 mm; main frequency 2.25 MHz; wavelength 2.59 mm expected, 2.62 mm measured (1.10 %) |
| `example_of_time_analysis2` | spacing 1.05 / 0.54 mm, corrected to 0.58 / 0.30 mm; main frequency 0.55 MHz |
| `example_of_concatenation_of_time_domain_data` | 2 × 3811 points; distance between scans 50 mm, then 60 mm |
| `example_of_fft_analysis` | 18765 points; 2.20 to 2.30 MHz; strongest frequency 2.25 MHz |

Tests that need a missing data file are skipped: download the files with `git lfs pull`.

If you change a notebook on purpose (for example the time-of-flight method), update the reference values in `test_example_data.py` too.
