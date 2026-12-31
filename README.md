# Gaia BH3 lensing predictions

Gaia BH3 is a black hole of about 31 solar masses, roughly 600 parsecs from Earth. It crosses the sky at 158 milliarcseconds per year, and its gravity shifts the apparent positions of the background stars it passes.

This repository predicts four of those passes from Gaia DR4 data, estimates how well they could weigh the black hole, and tests whether the stars could be measured next to its bright companion star.

## Predicted passes

| Star | Gaia DR4 source | Closest approach | Separation (arcsec) | Shift (µas) |
|---|---|---|---|---|
| A | 4318465066420528640 | 2034.4 | 2.80 | 129 |
| B | 4318465066396906240 | 2063.9 | 2.72 | 139 |
| C | 4318465066396906112 | 2065.7 | 1.81 | 195 |
| D | 4318465066396440576 | 2067.8 | 2.05 | 184 |

The script uses random draws, so its shifts can differ from these by 1 µas or so.

The timing of the observations matters. At 50 µas per visit, observing from 2055 to 2069 gives a mass error of 32%. Adding just two visits in 2031 lowers it to 15%. Those numbers assume ideal conditions. With hidden companions, calibration drift and a change of camera combined, they become about 47% and 32%.

## Setup

Python 3.9 or newer.

```
pip install -r requirements.txt
```

## Usage

Run the scripts from the top folder.

```
python predict_passes.py
python forecast_mass.py
python simulate_glare.py --condition normal --nights 8
python stress_tests.py
python archive_search.py
python make_figures.py
```

`simulate_glare.py` takes about 20 seconds per night. It also accepts:

- `--condition`: `normal`, `poor_air` or `rough_mirror`
- `--glare`: multiplies the glare, for example `--glare 10`
- `--pairs`: number of simulated visit pairs per star

## Files

| File | Purpose |
|---|---|
| `predict_passes.py` | Date, separation and shift of each pass, with uncertainties |
| `forecast_mass.py` | Mass error for different schedules, tested against missing stars, calibration drift, a change of camera, image distortion and hidden companions, plus the dark matter halo test |
| `simulate_glare.py` | Simulated K-band images from a 38.5 m telescope and the position error for each star |
| `stress_tests.py` | Lensing already present in the Gaia data, and simulated campaigns with several problems at once: bias, scatter and coverage of the mass |
| `archive_search.py` | Searches the MAST, ESO, Keck and Gemini archives within 60 arcsec of BH3 and saves every query |
| `make_figures.py` | Draws the three figures into `figures/` (takes several minutes) |
| `data/archive_search.csv` | Results, dates and queries of the archive search, with the Galactic Centre as a check that each search works |
| `data/passing_stars.csv` | Gaia DR4 values, errors and correlations for stars A to D |
| `data/reference_stars.csv` | Gaia DR4 values for 31 nearby stars used in the image distortion test |

## Method

**Passes.** Each star and BH3 move in straight lines from their Gaia DR4 positions. Catalogue errors, including their correlations, are widened by 1.5, or by 5 for star A, which Gaia flags as unreliable. Source distances combine the Gaia parallax with a distance prior.

**Mass forecast.** Stars A to D each have a free position, motion and parallax, limited by the Gaia errors, and share one lens mass. The error comes from the part of the shift that ordinary motion cannot explain. Slow calibration errors are modelled as noise correlated over ten years. A change of camera between the early and late visits is modelled as an unknown constant offset for each star.

**Combined tests.** Each case uses 6000 simulated campaigns. Stars that fit the lensing model poorly are dropped, as they would be in a real analysis. The Gaia catalogue values are modelled as a five-parameter fit to paths that are already lensed.

**Glare.** The telescope model includes segment gaps, support arms, mirror errors and partly corrected turbulence. Stars are added with a known shift and measured again from noisy images.

## Limitations

- Star C's parallax is uncertain. It is assumed to be farther than 1.5 kpc because of its colour.
- Hidden companions could bend the paths of some stars. About one star in three shows this in the simulations.
- The last three passes come after the planned 30-year life of the Extremely Large Telescope.
- The K-band brightnesses of the four stars are estimates.
- The glare model leaves out faint unseen stars, detector persistence and changes in camera distortion over time.

## Data

This work uses data from the European Space Agency mission [Gaia](https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC).

## Author

Aryan Sharma
