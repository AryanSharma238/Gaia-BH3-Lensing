import csv
import numpy as np

EPOCH = 2017.5
DRAWS = 40000
MAS_PER_DEGREE = 3.6e6
LENS_CONSTANT = 8.144
DISTANCE_SCALE = 1.35
PARAMETERS = ["ra", "dec", "parallax", "pmra", "pmdec"]

BH3_RA = 294.82785022111824
BH3_DEC = 14.930919113192706
BH3_PARALLAX = (1.66836, 0.01217)
BH3_PMRA = (-28.2142, 0.0351)
BH3_PMDEC = (-155.3603, 0.0419)
LENS_MASS = (31.914, 0.61)


def load_stars(path="data/passing_stars.csv"):
    stars = []
    with open(path) as f:
        for row in csv.DictReader(f):
            star = {"name": row["name"], "source_id": row["source_id"]}
            for key, value in row.items():
                if key not in star:
                    star[key] = float(value)
            stars.append(star)
    return stars


def build_covariance(star):
    errors = np.array([star[p + "_error"] for p in PARAMETERS]) * star["error_scale"]
    correlation = np.eye(5)
    for i in range(5):
        for j in range(i + 1, 5):
            value = star[f"{PARAMETERS[i]}_{PARAMETERS[j]}_corr"]
            correlation[i, j] = correlation[j, i] = value
    return correlation * np.outer(errors, errors)


def draw_parallax(star, error, rng):
    distance = np.linspace(0.1, 20, 4000)
    prior = distance**2 * np.exp(-distance / DISTANCE_SCALE)
    offset = (1 / distance - star["parallax"]) / error
    weight = prior * np.exp(-0.5 * offset**2)
    weight[distance <= star["min_distance_kpc"]] = 0
    cumulative = np.cumsum(weight) / weight.sum()
    return 1 / np.interp(rng.random(DRAWS), cumulative, distance)


def draw_star(star, rng):
    covariance = build_covariance(star)
    parallax = draw_parallax(star, np.sqrt(covariance[2, 2]), rng)

    others = [0, 1, 3, 4]
    slope = covariance[others, 2] / covariance[2, 2]
    remaining = covariance[np.ix_(others, others)] - np.outer(slope, covariance[2, others])
    offsets = rng.multivariate_normal(np.zeros(4), remaining, DRAWS)
    offsets += np.outer(parallax - star["parallax"], slope)

    x = (star["ra"] - BH3_RA) * np.cos(np.radians(BH3_DEC)) * MAS_PER_DEGREE + offsets[:, 0]
    y = (star["dec"] - BH3_DEC) * MAS_PER_DEGREE + offsets[:, 1]
    vx = star["pmra"] + offsets[:, 2] - rng.normal(*BH3_PMRA, DRAWS)
    vy = star["pmdec"] + offsets[:, 3] - rng.normal(*BH3_PMDEC, DRAWS)
    return x, y, vx, vy, parallax


def image_shift(separation, einstein_radius_squared):
    root = np.sqrt(separation**2 + 4 * einstein_radius_squared)
    return (root - separation) / 2


def predict_pass(star, rng, years=None):
    x, y, vx, vy, parallax = draw_star(star, rng)
    time = -(x * vx + y * vy) / (vx**2 + vy**2)
    separation = np.hypot(x + vx * time, y + vy * time)

    lens_parallax = rng.normal(*BH3_PARALLAX, DRAWS)
    mass = rng.normal(*LENS_MASS, DRAWS)
    einstein_radius_squared = LENS_CONSTANT * mass * (lens_parallax - parallax)

    result = {
        "year": EPOCH + time,
        "separation": separation / 1000,
        "shift": image_shift(separation, einstein_radius_squared) * 1000,
        "distance": separation / lens_parallax,
        "parallax": parallax,
    }
    if years is not None:
        curve = []
        for year in years:
            distance = np.hypot(x + vx * (year - EPOCH), y + vy * (year - EPOCH))
            shift = image_shift(distance, einstein_radius_squared) * 1000
            curve.append(np.percentile(shift, [16, 50, 84]))
        result["curve"] = np.array(curve)
    return result


def summarize(values, decimals):
    low, middle, high = np.percentile(values, [16, 50, 84])
    return f"{middle:.{decimals}f} (+{high - middle:.{decimals}f} -{middle - low:.{decimals}f})"


def main():
    rng = np.random.default_rng(1)
    print("star  year  separation (arcsec)  shift (uas)  distance from BH3 (au)")
    for star in load_stars():
        result = predict_pass(star, rng)
        print(
            star["name"],
            summarize(result["year"], 1),
            summarize(result["separation"], 2),
            summarize(result["shift"], 0),
            summarize(result["distance"], 0),
            sep="  ",
        )


if __name__ == "__main__":
    main()
