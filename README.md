# Gaia BH3 lensing predictions

Gaia BH3 is a black hole of about 31 solar masses, roughly 600 parsecs from Earth. It crosses the sky at 158 milliarcseconds per year, and its gravity shifts the apparent positions of the background stars it passes.

This repository predicts four of those passes from Gaia DR4 data, estimates how well they could weigh the black hole, and tests whether the stars could be measured next to its bright companion star.

## Predicted passes

| Star | Gaia DR4 source | Closest approach | Separation (arcsec) | Shift (µas) |
|---|---|---|---|---|
| A | 4318465066420528640 | 2034.4 | 2.80 | 128 |
| B | 4318465066396906240 | 2063.9 | 2.73 | 141 |
| C | 4318465066396906112 | 2065.8 | 1.80 | 185 |
| D | 4318465066396440576 | 2067.8 | 2.05 | 187 |

The script uses random draws, so its shifts can differ from these by 1 µas or so.

The timing of the observations matters. At 50 µas per visit, observing from 2055 to 2070 gives a mass error of 41%. Adding ten visits between 2030 and 2034.5 lowers it to 13%.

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
```

`simulate_glare.py` takes about 20 seconds per night. It also accepts:

- `--condition`: `normal`, `poor_air` or `rough_mirror`
- `--glare`: multiplies the glare, for example `--glare 10`
- `--pairs`: number of simulated visit pairs per star

## Files

| File | Purpose |
|---|---|
| `predict_passes.py` | Date, separation and shift of each pass, with uncertainties |
| `forecast_mass.py` | Mass error for different observing schedules |
| `simulate_glare.py` | Simulated K-band images from a 38.5 m telescope and the position error for each star |
| `data/passing_stars.csv` | Gaia DR4 values for stars A to D |
| `data/forecast_stars.csv` | Offsets from BH3 at epoch 2017.5, motions and Einstein radii (mas) for the eight strongest passes |

## Method

**Passes.** Each star and BH3 move in straight lines from their Gaia DR4 positions. Catalogue errors are widened by 1.5, or by 5 for star A, which Gaia flags as unreliable. Source distances combine the Gaia parallax with a distance prior.

**Mass forecast.** Every star has a free position and motion, and all of them share one lens mass. The error comes from the part of the shift that ordinary motion cannot explain.

**Glare.** The telescope model includes segment gaps, support arms, mirror errors and partly corrected turbulence. Stars are added with a known shift and measured again from noisy images.

## Limitations

- Star C's parallax is uncertain. It is assumed to be farther than 1.5 kpc because of its colour.
- The K-band brightnesses of the four stars are estimates.
- The glare model leaves out faint unseen stars, detector persistence and changes in camera distortion over time.

## Data

This work uses data from the European Space Agency mission [Gaia](https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC).

## Author

Aryan Sharma
