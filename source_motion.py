import csv
import numpy as np
from predict_passes import BH3_DEC, BH3_PARALLAX, BH3_PMDEC, BH3_PMRA, BH3_RA, EPOCH, load_candidate, load_stars, predict_pass, summarize
from forecast_mass import visits
from source_distance import DISTANCES, LATITUDE, LONGITUDE, SUN_HEIGHT, SUN_RADIUS, distance_weights

POLE_RA, POLE_DEC = np.radians([192.85948, 27.12825])
# Speeds in km/s from Bland-Hawthorn & Gerhard (2016). Each disc has its outward, forward and
# upward velocity spreads near the Sun, its rotation lag, and the scale length (kpc) of the spreads.
ROTATION = 238.0
SUN = np.array([10.0, 248.0, 7.0])
DISCS = {"thin": ((35.0, 25.0, 25.0), 15.0, 14.0), "thick": ((50.0, 35.0, 50.0), 50.0, 7.5)}
COUNT = 40000


def turn_to_equatorial(along_l, along_b):
    ra, dec = np.radians([BH3_RA, BH3_DEC])
    east = np.cos(POLE_DEC) * np.sin(ra - POLE_RA)
    north = np.sin(POLE_DEC) * np.cos(dec) - np.cos(POLE_DEC) * np.sin(dec) * np.cos(ra - POLE_RA)
    size = np.hypot(east, north)
    cosine, sine = north / size, -east / size
    return cosine * along_l + sine * along_b, -sine * along_l + cosine * along_b


def position_in_galaxy(distance):
    flat = distance * np.cos(LATITUDE)
    radius = np.sqrt(SUN_RADIUS**2 + flat**2 - 2 * SUN_RADIUS * flat * np.cos(LONGITUDE))
    return flat, radius, SUN_HEIGHT + distance * np.sin(LATITUDE)


def galactic_motion(distance, rng, spread=1.0, rotation=ROTATION):
    """Proper motion (mas/yr) of disc stars at the given distances (kpc)."""
    flat, radius, height = position_in_galaxy(distance)
    thin = np.exp(-(radius - SUN_RADIUS) / 2.6 - abs(height) / 0.3)
    thick = 0.12 * np.exp(-(radius - SUN_RADIUS) / 3.6 - abs(height) / 0.9)
    is_thick = rng.random(len(distance)) < thick / (thin + thick)
    sizes = np.where(is_thick[:, None], DISCS["thick"][0], DISCS["thin"][0])
    length = np.where(is_thick, DISCS["thick"][2], DISCS["thin"][2])
    growth = np.exp((SUN_RADIUS - radius) / length)[:, None]
    outward, forward, upward = (rng.normal(size=(len(distance), 3)) * sizes * growth * spread).T
    lag = np.where(is_thick, DISCS["thick"][1], DISCS["thin"][1])
    forward = forward + rotation - lag
    angle = np.arctan2(flat * np.sin(LONGITUDE), SUN_RADIUS - flat * np.cos(LONGITUDE))
    to_center = forward * np.sin(angle) - outward * np.cos(angle) - SUN[0]
    sideways = forward * np.cos(angle) + outward * np.sin(angle) - SUN[1]
    vertical = upward - SUN[2]
    along_l = -to_center * np.sin(LONGITUDE) + sideways * np.cos(LONGITUDE)
    outwards = to_center * np.cos(LONGITUDE) + sideways * np.sin(LONGITUDE)
    along_b = vertical * np.cos(LATITUDE) - outwards * np.sin(LATITUDE)
    return turn_to_equatorial(along_l / 4.74047 / distance, along_b / 4.74047 / distance)


def draw_distance(rng, extinction=1.0, **options):
    chance = distance_weights(extinction, **options).sum(axis=1)
    chance[DISTANCES < 0.6] = 0
    total = np.cumsum(chance)
    return np.interp(rng.random(COUNT), total / total[-1], DISTANCES)


def predict_with_model(distance, motion, rng):
    """The same prediction as predict_passes, with each distance tied to its own motion."""

    def draw(star, rng):
        vx, vy = motion
        elapsed = EPOCH - star["epoch"]
        x = star["x"] + rng.normal(0, star["x_error"], COUNT) + vx * elapsed
        y = star["y"] + rng.normal(0, star["y_error"], COUNT) + vy * elapsed
        return x, y, vx - rng.normal(*BH3_PMRA, COUNT), vy - rng.normal(*BH3_PMDEC, COUNT), 1 / distance

    return predict_pass(load_candidate(), rng, draw=draw)


def robust(values):
    low, middle, high = np.percentile(values, [15.87, 50, 84.13])
    return middle, (high - low) / 2


def compare_with_gaia():
    with open("data/gaia_wide_field.csv") as f:
        rows = list(csv.DictReader(f))
    values = {k: np.array([float(r[k] or "nan") for r in rows]) for k in ("phot_g_mean_mag", "pmra", "pmdec", "pmra_error", "pmdec_error", "parallax")}
    print("\nGaia DR4 stars within 3 arcmin: G range, number, median motion, spread after removing errors (mas/yr)")
    for low, high in ((16, 17), (17, 18), (18, 19), (19, 20), (20, 20.7)):
        chosen = (values["phot_g_mean_mag"] > low) & (values["phot_g_mean_mag"] < high)
        line = []
        for key in ("pmra", "pmdec"):
            middle, spread = robust(values[key][chosen])
            noise = 1.2 * np.median(values[key + "_error"][chosen])
            line.append(f"{middle:5.1f} ({np.sqrt(max(spread**2 - noise**2, 0)):.1f})")
        print(f"{low}-{high}", chosen.sum(), *line, f"median parallax {np.median(values['parallax'][chosen]):.2f}")


def late_start(distance, motion, rng):
    """Chance of no usable visit before closest approach, and the closest usable visit, for visits in 2055-69."""
    star = load_candidate()
    elapsed = EPOCH - star["epoch"]
    vx, vy = motion
    x = star["x"] + rng.normal(0, star["x_error"], COUNT) + vx * elapsed
    y = star["y"] + rng.normal(0, star["y_error"], COUNT) + vy * elapsed
    vx, vy = vx - BH3_PMRA[0], vy - BH3_PMDEC[0]
    closest = EPOCH - (x * vx + y * vy) / (vx**2 + vy**2)
    times = visits(2055, 2069)
    separation = np.hypot(x[:, None] + vx[:, None] * (times - EPOCH), y[:, None] + vy[:, None] * (times - EPOCH)) / 1000
    print("\nVisits in 2055-69: limit (arcsec), no usable visit before closest approach, closest usable visit (au)")
    for limit in (0.5, 0.6, 0.7, 1.0):
        usable = separation >= limit
        missed = 100 * np.mean(~np.any(usable & (times < closest[:, None]), axis=1))
        nearest = np.median(np.where(usable, separation, np.inf).min(axis=1)) * 1000 / BH3_PARALLAX[0]
        print(limit, f"{missed:.1f}%", f"{nearest:.0f}")


def own_motion():
    """Motion of star E from the 2006 and 2009 positions in measure_candidate.py, tied to star D."""
    places = np.array([[-1.360, -6.142], [-1.323, -6.161], [-1.299, -6.117], [-1.348, -6.142]]) * 1000
    errors = np.array([[37, 41], [40, 44], [56, 71], [44, 59]])
    weights = 1 / errors[:3] ** 2
    later = (places[:3] * weights).sum(axis=0) / weights.sum(axis=0)
    years = 2009.55 - 2006.43
    return (later - places[3]) / years, np.hypot(1 / np.sqrt(weights.sum(axis=0)), errors[3]) / years


def catalogue_motions(rng):
    with open("data/ukidss_near_bh3.csv") as f:
        rows = {r["star"]: r for r in csv.DictReader(f)}
    stars = {s["name"]: s for s in load_stars()}
    print("\nUKIDSS catalogue motions near BH3 in RA and Dec (mas/yr), and the difference from Gaia in sigma")
    for name, label in (("A", "A"), ("B", "B and C"), ("D", "D")):
        row, gaia = rows[label], stars[name]
        motion = np.array([float(row["muRa"]), float(row["muDec"])])
        size = float(row["sigMuRa"])
        print(label, motion.round(1), "+-", round(size, 1), ((motion - [gaia["pmra"], gaia["pmdec"]]) / size).round(1))
    row = rows["E"]
    motion, size = np.array([float(row["muRa"]), float(row["muDec"])]), float(row["sigMuRa"])
    print("E", motion.round(1), "+-", round(size, 1))
    own, own_error = own_motion()
    print("E from my own positions", own.round(0), "+-", own_error.round(0))

    star = load_candidate()
    field, spread = np.array([star["pmra"], star["pmdec"]]), star["pmra_error"]
    combined = (field / spread**2 + motion / size**2) / (1 / spread**2 + 1 / size**2)
    combined_error = 1 / np.sqrt(1 / spread**2 + 1 / size**2)
    print("field stars and catalogue combined", combined.round(1), "+-", round(combined_error, 1))
    print("case, year, separation (arcsec), shift (uas), chance above 200 and 500 uas")
    for label, middle, error in (("field stars", field, spread), ("combined", combined, combined_error), ("catalogue alone", motion, size)):
        changed = {**star, "pmra": middle[0], "pmdec": middle[1], "pmra_error": error, "pmdec_error": error}
        result = predict_pass(changed, np.random.default_rng(3))
        chances = [f"{100 * np.mean(result['shift'] > limit):.0f}%" for limit in (200, 500)]
        print(label, summarize(result["year"], 1), summarize(result["separation"], 2), summarize(result["shift"], 0), *chances, sep="  ")


def main():
    rng = np.random.default_rng(5)
    print("Model motions at fixed distance (kpc): median and spread in RA and Dec (mas/yr)")
    for distance in (1, 2, 3, 4, 5, 6, 8, 10):
        motion = galactic_motion(np.full(COUNT, float(distance)), rng)
        print(distance, *[f"{m:5.1f} ({s:.1f})" for m, s in map(robust, motion)])
    compare_with_gaia()

    print("\nStar E with its motion drawn from the model at each distance")
    print("case, motion in RA and Dec, year, separation (arcsec), shift (uas), chance above 500 uas")
    cases = [
        ("standard", {}, {}),
        ("K only", {"errors": np.array([9, 9, 0.13])}, {}),
        ("half extinction", {"extinction": 0.5}, {}),
        ("spreads 1.5 times larger", {}, {"spread": 1.5}),
        ("rotation 223 km/s", {}, {"rotation": 223.0}),
        ("rotation 253 km/s", {}, {"rotation": 253.0}),
    ]
    for label, distance_options, motion_options in cases:
        distance = draw_distance(rng, **distance_options)
        motion = galactic_motion(distance, rng, **motion_options)
        result = predict_with_model(distance, motion, rng)
        print(
            label,
            *[f"{m:.1f} ({s:.1f})" for m, s in map(robust, motion)],
            summarize(result["year"], 1),
            summarize(result["separation"], 2),
            summarize(result["shift"], 0),
            f"{100 * np.mean(result['shift'] > 500):.1f}%",
            sep="  ",
        )

    distance = draw_distance(rng)
    late_start(distance, galactic_motion(distance, rng), rng)
    catalogue_motions(rng)


if __name__ == "__main__":
    main()
