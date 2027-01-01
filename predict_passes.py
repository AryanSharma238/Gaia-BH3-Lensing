import csv
import numpy as np

EPOCH = 2017.5
DRAWS = 40000
MAS_PER_DEGREE = 3.6e6
LENS_CONSTANT = 8.144
DISTANCE_SCALE = 1.35
OTHER_SCALES = [0.675, 1.0, 2.0, 2.7]
PARAMETERS = ["ra", "dec", "parallax", "pmra", "pmdec"]

BH3_RA = 294.82785022111824
BH3_DEC = 14.930919113192706
BH3_PARALLAX = (1.715, 0.012)
BH3_PMRA = (-28.2142, 0.0351)
BH3_PMDEC = (-155.3603, 0.0419)
BH3_RADIAL_VELOCITY = -357.0
LENS_MASS = (31.92, 0.61)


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
    prior = distance**2 * np.exp(-distance / star.get("distance_scale", DISTANCE_SCALE))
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


def load_candidate(path="data/candidate.csv"):
    with open(path) as f:
        row = next(csv.DictReader(f))
    return {key: value if key in ("name", "source_id") else float(value) for key, value in row.items()}


def draw_candidate_parallax(star, rng, count):
    distance = rng.normal(star["distance_kpc"], star["distance_error_kpc"], 3 * count)
    return 1 / distance[distance > 0.6][:count]


def draw_candidate(star, rng):
    vx = rng.normal(star["pmra"], star["pmra_error"], DRAWS)
    vy = rng.normal(star["pmdec"], star["pmdec_error"], DRAWS)
    elapsed = EPOCH - star["epoch"]
    x = star["x"] + rng.normal(0, star["x_error"], DRAWS) + vx * elapsed
    y = star["y"] + rng.normal(0, star["y_error"], DRAWS) + vy * elapsed
    parallax = draw_candidate_parallax(star, rng, DRAWS)
    vx = vx - rng.normal(*BH3_PMRA, DRAWS)
    vy = vy - rng.normal(*BH3_PMDEC, DRAWS)
    return x, y, vx, vy, parallax


def parallax_factors(times):
    days = (times - 2000) * 365.25
    anomaly = np.radians(357.529 + 0.98560028 * days)
    longitude = 280.459 + 0.98564736 * days
    longitude = np.radians(longitude + 1.915 * np.sin(anomaly) + 0.02 * np.sin(2 * anomaly))
    tilt = np.radians(23.44)
    radius = 1.00014 - 0.01671 * np.cos(anomaly)
    x = -radius * np.cos(longitude)
    y = -radius * np.sin(longitude) * np.cos(tilt)
    z = -radius * np.sin(longitude) * np.sin(tilt)
    ra, dec = np.radians(BH3_RA), np.radians(BH3_DEC)
    east = x * np.sin(ra) - y * np.cos(ra)
    north = (x * np.cos(ra) + y * np.sin(ra)) * np.sin(dec) - z * np.cos(dec)
    return np.column_stack([east, north])


def apparent_closest(star, rng, count=4000):
    draw = draw_candidate if "x" in star else draw_star
    x, y, vx, vy, parallax = [v[:count] for v in draw(star, rng)]
    middle = EPOCH - (x * vx + y * vy) / (vx**2 + vy**2)
    steps = np.arange(-2, 2, 0.01)
    speedup = 2 * BH3_RADIAL_VELOCITY * BH3_PARALLAX[0] / 4.74047 / 206265e3
    years, separations = np.zeros(count), np.zeros(count)
    for i in range(count):
        times = middle[i] + steps
        elapsed = times - EPOCH
        factors = parallax_factors(times) * (parallax[i] - BH3_PARALLAX[0])
        east = x[i] + vx[i] * elapsed + factors[:, 0] + BH3_PMRA[0] * speedup * elapsed**2 / 2
        north = y[i] + vy[i] * elapsed + factors[:, 1] + BH3_PMDEC[0] * speedup * elapsed**2 / 2
        distance = np.hypot(east, north)
        best = distance.argmin()
        years[i], separations[i] = times[best], distance[best]
    return years, separations


def predict_pass(star, rng, years=None, draw=None):
    draw = draw or (draw_candidate if "x" in star else draw_star)
    x, y, vx, vy, parallax = draw(star, rng)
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


def chances_without_limits(stars, rng, threshold=100, scale=DISTANCE_SCALE):
    shifts = []
    for star in stars:
        result = predict_pass({**star, "min_distance_kpc": 0, "distance_scale": scale}, rng)
        shifts.append(result["shift"])
    shifts = np.array(shifts)
    above = shifts > threshold
    return np.mean(shifts > 0, axis=1), np.mean(above, axis=1), above.sum(axis=0)


def summarize(values, decimals):
    low, middle, high = np.percentile(values, [16, 50, 84])
    return f"{middle:.{decimals}f} (+{high - middle:.{decimals}f} -{middle - low:.{decimals}f})"


def main():
    rng = np.random.default_rng(1)
    print("star  year  separation (arcsec)  shift (uas)  distance from BH3 (au)")
    for star in [*load_stars(), load_candidate()]:
        result = predict_pass(star, rng)
        print(
            star["name"],
            summarize(result["year"], 1),
            summarize(result["separation"], 2),
            summarize(result["shift"], 0),
            summarize(result["distance"], 0),
            sep="  ",
        )

    print("\nClosest approach as seen from Earth (year, arcsec)")
    for star in [*load_stars(), load_candidate()]:
        years, separations = apparent_closest(star, np.random.default_rng(4))
        print(star["name"], summarize(years, 2), summarize(separations / 1000, 3), sep="  ")

    candidate = predict_pass(load_candidate(), np.random.default_rng(3))
    print("\nCandidate: 2.5, 50, 97.5 percentiles of separation (arcsec) and shift (uas)")
    print(np.percentile(candidate["separation"], [2.5, 50, 97.5]).round(2))
    print(np.percentile(candidate["shift"], [2.5, 50, 97.5]).round(0))
    for limit in (200, 500):
        print(f"chance of a shift above {limit} uas: {100 * np.mean(candidate['shift'] > limit):.1f}")

    print("\nCandidate with other spreads in proper motion (mas/yr): separation, median shift, chance above 500 uas")
    for spread in (1.5, 3, 5, 8, 10):
        star = {**load_candidate(), "pmra_error": spread, "pmdec_error": spread}
        result = predict_pass(star, np.random.default_rng(3))
        share = 100 * np.mean(result["shift"] > 500)
        print(spread, summarize(result["separation"], 2), f"{np.median(result['shift']):.0f}", f"{share:.0f}%", sep="  ")

    stars = load_stars()
    behind, above, count = chances_without_limits(stars, np.random.default_rng(2))
    print("\nWith no distance limits (%): star, behind BH3, shift above 100 uas")
    for star, first, second in zip(stars, behind, above):
        print(f"{star['name']}  {100 * first:.1f}  {100 * second:.1f}")
    print(f"at least three above 100 uas: {100 * np.mean(count >= 3):.1f}")
    print(f"all four above 100 uas: {100 * np.mean(count == 4):.1f}")

    print("\nOther distance priors (%): scale length (kpc), stars A to D above 100 uas, at least three, all four")
    for scale in OTHER_SCALES:
        _, above, count = chances_without_limits(stars, np.random.default_rng(2), scale=scale)
        values = [*above, np.mean(count >= 3), np.mean(count == 4)]
        print(scale, *[f"{100 * v:.1f}" for v in values], sep="  ")


if __name__ == "__main__":
    main()
