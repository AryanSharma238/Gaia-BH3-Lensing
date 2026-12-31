import csv
import numpy as np
from predict_passes import BH3_PARALLAX

LONGITUDE, LATITUDE = np.radians([51.67, -3.49])
SUN_RADIUS, SUN_HEIGHT = 8.2, 0.02
EXTINCTION = np.array([0.243, 0.131, 0.078])
MAGNITUDES = np.array([18.61, 18.24, 17.87])
ERRORS = np.array([0.12, 0.13, 0.13])
DISTANCES = np.arange(0.02, 15, 0.02)
FIELD_RADII = (9, 58)
COLOUR_SPREAD = 0.05


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def dwarf_grid():
    rows = load("data/dwarf_stars.csv")
    table = np.array([[float(r[k]) for k in ("m_k", "j_h", "h_k", "mass")] for r in rows])
    bright = np.arange(table[0, 0], table[-1, 0], 0.05)
    j_h, h_k, mass = [np.interp(bright, table[:, 0], table[:, i]) for i in (1, 2, 3)]
    logs = np.log10(mass)
    low = 0.158 * np.exp(-((logs - np.log10(0.079)) ** 2) / (2 * 0.69**2))
    number = np.where(mass <= 1, low, 0.0443 * mass**-1.3 * np.minimum(1, mass**-2.5))
    density = number * abs(np.gradient(logs, bright))
    colours = np.column_stack([bright + h_k + j_h, bright + h_k, bright])
    return colours, density


def star_density():
    flat = DISTANCES * np.cos(LATITUDE)
    radius = np.sqrt(SUN_RADIUS**2 + flat**2 - 2 * SUN_RADIUS * flat * np.cos(LONGITUDE))
    height = abs(SUN_HEIGHT + DISTANCES * np.sin(LATITUDE))
    thin = np.exp(-(radius - SUN_RADIUS) / 2.6 - height / 0.3)
    thick = 0.12 * np.exp(-(radius - SUN_RADIUS) / 3.6 - height / 0.9)
    dust = np.exp(-(radius - SUN_RADIUS) / 3.5 - height / 0.1)
    return thin + thick, np.cumsum(dust) * (DISTANCES[1] - DISTANCES[0])


def expected(visual_per_kpc):
    colours, luminosity = dwarf_grid()
    density, dust = star_density()
    modulus = 5 * np.log10(DISTANCES * 100)
    seen = colours[None, :, :] + modulus[:, None, None] + visual_per_kpc * dust[:, None, None] * EXTINCTION
    step = (DISTANCES[1] - DISTANCES[0]) * 1e3
    square_arcsec = (np.pi / 180 / 3600) ** 2
    weight = density[:, None] * luminosity * 0.05 * (DISTANCES[:, None] * 1e3) ** 2 * step * square_arcsec
    return seen, weight


def median_colour(seen, weight, faintest, brightest):
    inside = (seen[..., 2] > brightest) & (seen[..., 2] < faintest)
    colour = (seen[..., 0] - seen[..., 2])[inside]
    order = np.argsort(colour)
    total = np.cumsum(weight[inside][order])
    return np.interp(0.5, total / total[-1], colour[order])


def weighted(values, weight, levels=(0.16, 0.5, 0.84)):
    order = np.argsort(values)
    total = np.cumsum(weight[order])
    return np.interp(levels, total / total[-1], values[order])


def distance_weights(visual_per_kpc, magnitudes=MAGNITUDES, errors=ERRORS):
    seen, weight = expected(visual_per_kpc)
    spread = np.hypot(errors, COLOUR_SPREAD)
    match = np.exp(-np.sum(((seen - magnitudes) / spread) ** 2, axis=2) / 2)
    return weight * match


def main():
    field = load("data/ukidss_field.csv")
    j, k = [np.array([float(r[c]) for r in field]) for c in ("j", "k")]
    bright = (k > 15) & (k < 17)
    observed = np.median((j - k)[bright])
    trials = np.arange(0, 3.01, 0.05)
    predicted = [median_colour(*expected(a), 17, 15) for a in trials]
    best = trials[np.argmin(abs(np.array(predicted) - observed))]
    seen, weight = expected(best)
    area = np.pi * (FIELD_RADII[1] ** 2 - FIELD_RADII[0] ** 2)
    print(f"median J-K of field stars {observed:.2f}; extinction {best:.2f} mag per kpc in V")
    for low, high in ((14, 15), (15, 16), (16, 17), (17, 17.5)):
        model = weight[(seen[..., 2] > low) & (seen[..., 2] < high)].sum() * area
        print(f"K {low}-{high}: {model:.0f} stars expected, {np.sum((k > low) & (k < high))} observed")
    lens = 1 / BH3_PARALLAX[0]
    bright_k = dwarf_grid()[0][:, 2]
    for label, magnitudes, errors in (
        ("measured", MAGNITUDES, ERRORS),
        ("errors doubled", MAGNITUDES, 2 * ERRORS),
        ("K only", MAGNITUDES, np.array([9, 9, 0.13])),
        ("J-K redder by 0.2", MAGNITUDES + [0.1, 0, -0.1], ERRORS),
    ):
        for extinction in (best, 0.5 * best, 1.5 * best):
            chance = distance_weights(extinction, magnitudes, errors)
            by_distance = chance.sum(axis=1)
            low, middle, high = weighted(DISTANCES, by_distance)
            in_front = by_distance[DISTANCES < lens].sum() / by_distance.sum()
            kind = weighted(bright_k, chance.sum(axis=0))
            print(
                f"{label:18s} A_V {extinction:.2f}/kpc: distance {middle:.1f} ({low:.1f}-{high:.1f}) kpc, "
                f"in front of BH3 {100 * in_front:.2f}%, M_K {kind[1]:.1f} ({kind[0]:.1f}-{kind[2]:.1f})"
            )


if __name__ == "__main__":
    main()
