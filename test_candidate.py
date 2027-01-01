import csv
import numpy as np
from scipy.optimize import least_squares
from measure_candidate import CUTOUTS, IMAGES, blank_heights, fit_star, gaia_position, remove_glare, star_shape
from predict_passes import load_stars

RING = (6.6, 8.6)
RECOVERED = 0.4
FAKE_STARS = 400


def prepare(index):
    cutouts = np.load(CUTOUTS)
    image, x, y = [cutouts[f"{key}{index}"].astype(float) for key in ("image", "x", "y")]
    year = IMAGES[index][1]
    cleaned, center, noise = remove_glare(image, x, y, year)
    star_d = next(s for s in load_stars() if s["name"] == "D")
    reference = gaia_position(star_d, year)
    fit, _, _ = fit_star(cleaned, x, y, reference, noise, size=1.3)
    return {
        "image": image,
        "x": x,
        "y": y,
        "year": year,
        "cleaned": cleaned,
        "center": np.array(center),
        "noise": noise,
        "shift": fit[:2] - reference,
        "shape": fit[2:],
    }


def height_at(night, cleaned, spot):
    near = np.hypot(night["x"] - spot[0], night["y"] - spot[1]) < 1
    profile = star_shape(night["x"][near], night["y"][near], spot, *night["shape"])
    design = np.column_stack([profile, np.ones(near.sum())])
    return np.linalg.lstsq(design, cleaned[near], rcond=None)[0][0]


def significance(night, spot):
    blanks = blank_heights(night["cleaned"], night["x"], night["y"], night["center"], night["shape"])
    scatter = 1.48 * np.median(abs(blanks - np.median(blanks)))
    return (height_at(night, night["cleaned"], spot + night["shift"]) - np.median(blanks)) / scatter


def known_stars():
    first = prepare(0)
    peaks = []
    grid = np.arange(-9.8, 9.9, 0.2)
    for x in grid:
        for y in grid:
            spot = np.array([x, y])
            if np.hypot(*(spot - first["center"])) > 5:
                peaks.append((height_at(first, first["cleaned"], spot), x, y))
    return np.array(peaks)


def usable(spot, center, avoid):
    away = min(abs(spot - center)) > 1.3
    clear = all(np.hypot(*(spot - place)) > 1.5 for place in avoid)
    return away and clear and max(abs(spot)) < 9.3


def ring_spots(rng, count, center, avoid):
    spots = []
    while len(spots) < count:
        radius, angle = rng.uniform(*RING), rng.uniform(0, 2 * np.pi)
        spot = center + radius * np.array([np.cos(angle), np.sin(angle)])
        if usable(spot, center, avoid):
            spots.append(spot)
    return np.array(spots)


def relative_width(night, cleaned, start):
    """Width of a source divided by the width of star D."""
    near = np.hypot(night["x"] - start[0], night["y"] - start[1]) < 1
    x, y, values = night["x"][near], night["y"][near], cleaned[near]
    width, squash, angle = night["shape"]

    def misfit(guess):
        profile = star_shape(x, y, guess[:2], width * np.exp(guess[2]), squash, angle)
        design = np.column_stack([profile, np.ones(near.sum())])
        return (values - design @ np.linalg.lstsq(design, values, rcond=None)[0]) / night["noise"]

    reach = np.array([0.4, 0.4, 1.2])
    first = np.array([*start, 0.0])
    return np.exp(least_squares(misfit, first, bounds=(first - reach, first + reach)).x[2])


def main():
    print("UKIDSS catalogue near BH3: star, class (1 = extended, -1 = point-like), chance of being a galaxy")
    with open("data/ukidss_near_bh3.csv") as f:
        for row in csv.DictReader(f):
            print("   ", row["star"], row["mergedClass"], f"{float(row['pGalaxy']):.2f}")
    rng = np.random.default_rng(1)
    nights = [prepare(i) for i in range(len(IMAGES))]
    candidate = np.array([-1.338, -6.147])
    levels = np.array([significance(n, candidate) for n in nights])
    print("candidate, sigma in J, H, K 2009, K 2006:", levels.round(1), " sum of squares / smallest:", levels.min().round(1))

    center = nights[0]["center"]
    stars = [gaia_position(s, 2009) for s in load_stars()]
    spots = ring_spots(rng, 3000, center, [])
    table = np.array([[significance_fast(n, s) for n in nights] for s in spots])
    strong = np.all(table > levels.min(), axis=1)
    print(f"random positions above {levels.min():.1f} sigma in all four images: {strong.sum()} of {len(spots)}")
    groups = []
    for spot, row in zip(spots[strong], table[strong]):
        for group in groups:
            if np.hypot(*(spot - group[0])) < 1.2:
                group[1].append(row)
                break
        else:
            groups.append([spot, [row]])
    for spot, rows in groups:
        match = [s["name"] for s, place in zip(load_stars(), stars) if np.hypot(*(spot - place)) < 1.2]
        label = match or ("E" if np.hypot(*(spot - candidate)) < 1.2 else "other")
        print("   ", spot.round(1), label, np.max(rows, axis=0).round(1))

    print("fake stars as bright as the candidate: recovered (%), median offset, scatter in x and y (arcsec), height ratio, scatter (mag)")
    avoid = [*stars, candidate, *[g[0] for g in groups]]
    for night, (band, year) in zip(nights, IMAGES):
        height = height_at(night, night["cleaned"], candidate + night["shift"])
        offsets, ratios, widths, found = [], [], [], 0
        for spot in ring_spots(rng, FAKE_STARS, night["center"], avoid):
            fake = night["image"] + height * star_shape(night["x"], night["y"], spot, *night["shape"])
            cleaned, _, _ = remove_glare_at(fake, night)
            start = spot + rng.normal(0, 0.1, 2)
            widths.append(relative_width(night, cleaned, spot))
            place, measured, _ = fit_star(cleaned, night["x"], night["y"], start, night["noise"], night["shape"])
            if np.hypot(*(place - spot)) < RECOVERED and measured > 0.4 * height:
                found += 1
                offsets.append(place - spot)
                ratios.append(measured / height)
        offsets = np.array(offsets)
        spread = 1.48 * np.median(abs(offsets - np.median(offsets, axis=0)), axis=0)
        magnitudes = -2.5 * np.log10(ratios)
        print(
            band,
            year,
            f"{100 * found / FAKE_STARS:.0f}",
            np.median(offsets, axis=0).round(3),
            spread.round(3),
            np.median(ratios).round(2),
            (1.48 * np.median(abs(magnitudes - np.median(magnitudes)))).round(2),
        )
        place, _, _ = fit_star(night["cleaned"], night["x"], night["y"], candidate + night["shift"], night["noise"], night["shape"])
        own = relative_width(night, night["cleaned"], place)
        low, middle, high = np.percentile(widths, [5, 50, 95])
        print(f"    width over star D: candidate {own:.2f}, fake stars {middle:.2f} (90% range {low:.2f}-{high:.2f})")


def remove_glare_at(image, night):
    radius = np.hypot(night["x"] - night["center"][0], night["y"] - night["center"][1])
    cleaned = image.copy()
    for inner in np.arange(5, 11, 0.15):
        ring = (radius >= inner) & (radius < inner + 0.15)
        if ring.sum() > 3:
            cleaned[ring] -= np.median(image[ring])
    return cleaned, night["center"], night["noise"]


def significance_fast(night, spot):
    if "scale" not in night:
        blanks = blank_heights(night["cleaned"], night["x"], night["y"], night["center"], night["shape"])
        night["scale"] = np.median(blanks), 1.48 * np.median(abs(blanks - np.median(blanks)))
    middle, scatter = night["scale"]
    return (height_at(night, night["cleaned"], spot + night["shift"]) - middle) / scatter


if __name__ == "__main__":
    main()
