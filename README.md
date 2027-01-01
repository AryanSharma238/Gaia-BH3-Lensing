# Gaia BH3 lensing predictions

Gaia BH3 is a black hole of about 31 solar masses, 583 parsecs from Earth. It crosses the sky at 158 milliarcseconds per year, and its gravity shifts the apparent positions of the background stars it passes.

This repository predicts four passes from Gaia DR4 data, measures a faint infrared source that BH3 may pass much more closely, and works out when the stars should be observed to weigh the black hole.

## Predicted passes

| Star | Source | Closest approach | As seen from Earth | Separation (arcsec) | Median shift (µas) |
|---|---|---|---|---|---|
| A | Gaia DR4 4318465066420528640 | 2034.4 | 2034.7 | 2.80 | 134 |
| B | Gaia DR4 4318465066396906240 | 2063.9 | 2063.8 | 2.72 | 143 |
| C | Gaia DR4 4318465066396906112 | 2065.7 | 2065.8 | 1.81 | 202 |
| D | Gaia DR4 4318465066396440576 | 2067.8 | 2068.2 | 2.05 | 190 |
| E (candidate) | UKIDSS 438671229536 | 2059.1 ± 1.0 | 2059.0 | 0.30 ± 0.16 | about 1300 |

Star E is a candidate. It is detected in four UKIDSS images and did not move with BH3 between 2006 and 2009, and its brightness and colours suggest a dwarf star at roughly 4 to 10 kpc. Its motion is poorly known, so the prediction assumes the typical motion of field stars. The UKIDSS catalogue gives a very uncertain motion, which would make the shift smaller if it were right. `source_motion.py` tests this.

## Setup

Python 3.10 or newer.

```
pip install -r requirements.txt
```

## Usage

Run the scripts from the top folder.

```
python predict_passes.py
python measure_candidate.py
python test_candidate.py
python false_detections.py
python source_distance.py
python source_motion.py
python gaia_query.py
python campaigns.py
python schedule_search.py
python simulate_glare.py --condition normal --nights 8 --mismatch 0.1
python make_figures.py
```

`campaigns.py` takes about half an hour and `schedule_search.py` several minutes. `make_figures.py` uses `data/closest_usable.csv` from the first and the two `data/pairs_*.csv` files from the second.

## Files

| File | Purpose |
|---|---|
| `predict_passes.py` | Date, separation and shift of each pass, from the Solar system barycentre and from Earth, and tests of the distance assumptions |
| `measure_candidate.py` | Removes the bright star's light from the UKIDSS images and measures star E |
| `test_candidate.py` | Adds fake stars to the images, and looks for false detections at random positions |
| `source_distance.py` | Estimates the distance of star E from its magnitudes and a model of the stars in this direction |
| `source_motion.py` | Tests star E's assumed motion against a model of Galactic rotation and against Gaia stars within 3 arcmin |
| `false_detections.py` | Counts faint UKIDSS sources around 45 similar bright stars, to test whether glare creates false ones |
| `campaigns.py` | Simulated campaigns with companions, calibration drift and a change of camera, three ways of fitting them, and the effect of the closest usable separation |
| `schedule_search.py` | Best years for extra visits with the total number fixed |
| `simulate_glare.py` | Simulated K-band images from a 38.5 m telescope and the position error for each star |
| `forecast_mass.py` | Mass error in ideal conditions, tests of each star and prior, and the halo mass |
| `stress_tests.py` | Model of the Gaia catalogue fit, used by `campaigns.py`, and earlier tests with a simpler companion model |
| `archive_search.py` | Searches the MAST, ESO, Keck and Gemini archives within 60 arcsec of BH3 |
| `gaia_query.py` | Downloads all Gaia DR4 sources within 20 arcsec and lists those that BH3 passes closely, and downloads the motions of stars within 3 arcmin |
| `make_figures.py` | Draws the figures |
| `data/` | Gaia values for stars A to D and 31 neighbours, star E's measured position, UKIDSS image cutouts and field stars, dwarf star colours from Pecaut & Mamajek (2013), archive search results and tables behind the figures |

## Limitations

- The UKIDSS catalogue classes star E as extended, but it also classes the known stars A to D that way, because of the bright star's light. Star E could still be a galaxy or an unresolved pair. High-resolution images are needed.
- Star C is assumed to be farther than 1.5 kpc because of its colour, which may include light from star B.
- The companion population used in the fit is the same as in the standard simulations. Tests with other populations are at the end of `campaigns.py`.
- The glare model leaves out saturation, detector effects and faint unseen stars.
- The quoted mass errors in realistic campaigns are up to 8% too small for 68% coverage and up to 16% too small for 95%, and the results scatter more than the median error. `campaigns.py` prints both.
- A precision of 50 µas per visit is assumed, not demonstrated.

## Data

This work uses data from the European Space Agency mission [Gaia](https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC), and from the UKIRT Infrared Deep Sky Survey (UKIDSS).

## Author

Aryan Sharma
