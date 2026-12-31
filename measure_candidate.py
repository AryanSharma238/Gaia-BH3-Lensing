import csv
import html
import re
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.optimize import least_squares
from predict_passes import BH3_DEC, BH3_PMDEC, BH3_PMRA, BH3_RA, EPOCH, load_stars

SEARCH = "http://wfaudata.roe.ac.uk/ukidssDR11-siap/?POS=294.8276,14.9296&SIZE=0.01"
IMAGES = [("J", 2009.55), ("H", 2009.55), ("K", 2009.55), ("K", 2006.43)]
CATALOGUE_D = {"J": 17.24, "H": 16.68, "K": 16.41}
START = np.array([-1.38, -6.10])
HALF_SIZE = 55
CUTOUTS = Path("data/ukidss_cutouts.npz")


def download_cutouts():
    links = re.findall(r"http://surveys[^<\]]*", urlopen(SEARCH, timeout=60).read().decode())
    saved = {}
    for i, link in enumerate(sorted({html.unescape(link) for link in links})):
        with fits.open(urlopen(link, timeout=300)) as image:
            wcs, pixels = WCS(image[0].header), image[0].data
            column, row = [int(round(float(v))) for v in wcs.all_world2pix(BH3_RA, BH3_DEC, 0)]
            rows, columns = np.mgrid[row - HALF_SIZE : row + HALF_SIZE + 1, column - HALF_SIZE : column + HALF_SIZE + 1]
            ra, dec = wcs.all_pix2world(columns, rows, 0)
            saved[f"image{i}"] = pixels[rows, columns].astype(np.float32)
            saved[f"x{i}"] = ((ra - BH3_RA) * np.cos(np.radians(BH3_DEC)) * 3600).astype(np.float32)
            saved[f"y{i}"] = ((dec - BH3_DEC) * 3600).astype(np.float32)
    np.savez_compressed(CUTOUTS, **saved)


def bh3_position(year):
    return np.array([BH3_PMRA[0], BH3_PMDEC[0]]) / 1000 * (year - EPOCH)


def gaia_position(star, year):
    x = (star["ra"] - BH3_RA) * np.cos(np.radians(BH3_DEC)) * 3600
    y = (star["dec"] - BH3_DEC) * 3600
    return np.array([x, y]) + np.array([star["pmra"], star["pmdec"]]) / 1000 * (year - EPOCH)


def remove_glare(image, x, y, year):
    guess = bh3_position(year)

    def unevenness(center):
        radius = np.hypot(x - center[0], y - center[1])
        ring = (radius > 1.5) & (radius < 5)
        label = np.digitize(radius[ring], np.arange(1.5, 5, 0.2))
        values = image[ring]
        return sum(np.sum(abs(values[label == k] - np.median(values[label == k]))) for k in np.unique(label))

    steps = np.arange(-0.3, 0.31, 0.05)
    center = min(((guess[0] + a, guess[1] + b) for a in steps for b in steps), key=unevenness)
    radius = np.hypot(x - center[0], y - center[1])
    cleaned = image.astype(float).copy()
    for inner in np.arange(0, 14, 0.15):
        ring = (radius >= inner) & (radius < inner + 0.15)
        if ring.sum() > 3:
            cleaned[ring] -= np.median(image[ring])
    quiet = (radius > 5) & (radius < 11)
    noise = 1.48 * np.median(abs(cleaned[quiet] - np.median(cleaned[quiet])))
    return cleaned, center, noise


def star_shape(x, y, center, width, squash, angle, power=2.8):
    scale = width / 2 / np.sqrt(2 ** (1 / power) - 1)
    dx, dy = x - center[0], y - center[1]
    along = dx * np.cos(angle) + dy * np.sin(angle)
    across = -dx * np.sin(angle) + dy * np.cos(angle)
    return (1 + (along / scale) ** 2 + (across / scale / squash) ** 2) ** -power


def fit_star(image, x, y, start, noise, shape=None, size=1.0):
    near = np.hypot(x - start[0], y - start[1]) < size

    def solve(values):
        profile = star_shape(x[near], y[near], values[:2], *(values[2:] if shape is None else shape))
        design = np.column_stack([profile, np.ones(near.sum())])
        heights = np.linalg.lstsq(design, image[near], rcond=None)[0]
        return heights, (image[near] - design @ heights) / noise

    first = [*start, 0.9, 1.0, 0.0] if shape is None else list(start)
    result = least_squares(lambda v: solve(v)[1], first)
    spread = max(1, np.sum(result.fun**2) / (near.sum() - len(first) - 2))
    errors = np.sqrt(np.diag(np.linalg.pinv(result.jac.T @ result.jac) * spread))
    return result.x, solve(result.x)[0][0], errors


def blank_heights(image, x, y, center, shape):
    heights = []
    for radius in np.arange(6.8, 8.8, 0.5):
        for angle in np.radians(np.arange(0, 360, 8)):
            spot = center + radius * np.array([np.cos(angle), np.sin(angle)])
            if abs(spot[1]) > 10 or min(abs(spot - center)) < 1.3:
                continue
            near = np.hypot(x - spot[0], y - spot[1]) < 1
            design = np.column_stack([star_shape(x[near], y[near], spot, *shape), np.ones(near.sum())])
            heights.append(np.linalg.lstsq(design, image[near], rcond=None)[0][0])
    return np.array(heights)


def magnitudes(image, x, y, year, shift, shape):
    places = {star["name"]: gaia_position(star, year) for star in load_stars()}
    places["E"] = np.array([-1.338, -6.147])
    near = np.any([np.hypot(x - p[0] - shift[0], y - p[1] - shift[1]) < 1 for p in places.values()], axis=0)
    columns = [star_shape(x[near], y[near], p + shift, *shape) for p in places.values()]
    heights = np.linalg.lstsq(np.column_stack([*columns, np.ones(near.sum())]), image[near], rcond=None)[0]
    values = -2.5 * np.log10(heights[:-1])
    return values - values[list(places).index("D")]


def main():
    if not CUTOUTS.exists():
        download_cutouts()
    cutouts = np.load(CUTOUTS)
    star_d = next(s for s in load_stars() if s["name"] == "D")
    positions, errors = [], []
    print("image  x, y (arcsec from BH3 at 2017.5)  error  detection (sigma)")
    for i, (band, year) in enumerate(IMAGES):
        image, x, y = [cutouts[f"{k}{i}"].astype(float) for k in ("image", "x", "y")]
        cleaned, center, noise = remove_glare(image, x, y, year)
        reference = gaia_position(star_d, year)
        fit, _, _ = fit_star(cleaned, x, y, reference, noise, size=1.3)
        shift, shape = fit[:2] - reference, fit[2:]
        place, height, error = fit_star(cleaned, x, y, START, noise, shape)
        blanks = blank_heights(cleaned, x, y, np.array(center), shape)
        scatter = 1.48 * np.median(abs(blanks - np.median(blanks)))
        positions.append(place - shift)
        errors.append(error)
        print(band, year, (place - shift).round(3), error.round(3), round((height - np.median(blanks)) / scatter, 1))
        print("   magnitudes of A to E", (CATALOGUE_D[band] + magnitudes(cleaned, x, y, year, shift, shape)).round(2))
    positions, weights = np.array(positions), 1 / np.array(errors) ** 2
    print("mean position", (np.sum(positions * weights, axis=0) / weights.sum(axis=0)).round(3))
    print("K-band move 2006 to 2009", (positions[2] - positions[3]).round(3), "+-", np.hypot(errors[2], errors[3]).round(3))
    print("BH3 move 2006 to 2009", (bh3_position(IMAGES[2][1]) - bh3_position(IMAGES[3][1])).round(3))


if __name__ == "__main__":
    main()
