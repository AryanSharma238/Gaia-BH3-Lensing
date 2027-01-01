import csv
import numpy as np
from forecast_mass import LENS_MOTION, apparent_position, lens_slopes, noise_matrix, star_parameters, star_slopes, visits
from predict_passes import EPOCH, LENS_MASS, build_covariance, draw_candidate_parallax, load_candidate, load_stars
from stress_tests import CATALOGUE_ORDER, catalogue_fit, catalogue_slopes, gaia_scans, along_scan

FLOOR = 50
CLOSEST_USABLE = 0.5
GLARE_SEPARATION = np.array([0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0])
GLARE_ERROR = np.array([650.0, 290.0, 150.0, 50.0, 13.0, 4.3, 1.7, 1.1])
POOR_GLARE_ERROR = np.array([963.0, 494.0, 337.0, 123.0, 36.0, 8.9, 3.3, 1.3])
ACCELERATIONS = np.array([0.0, 0.03, 0.3, 3.0])
JERK_TIME = 15.0
MASS_GRID = LENS_MASS[0] * np.linspace(-3, 5, 1601)
DEFAULT_BINARIES = {"fraction": 0.45, "period": (5.03, 2.28), "light": 2.5, "primary": 0.8}


def glare_error(separation):
    logs = np.interp(np.log(separation), np.log(GLARE_SEPARATION), np.log(GLARE_ERROR))
    return np.exp(logs)


def visit_error(star, times):
    offset = star[:2] + (star[2:4] - LENS_MOTION) * (times - EPOCH)[:, None]
    separation = np.hypot(*offset.T) / 1000
    error = np.hypot(FLOOR, glare_error(np.clip(separation, 0.3, 3)))
    return np.where(separation < CLOSEST_USABLE, 1e6, error)


def solve_kepler(mean, eccentricity):
    angle = mean + eccentricity * np.sin(mean)
    for _ in range(30):
        angle -= (angle - eccentricity * np.sin(angle) - mean) / (1 - eccentricity * np.cos(angle))
    return angle


def companion_paths(parallax, times, trials, rng, fraction, period, light, primary):
    days = 10 ** rng.normal(period[0], period[1], trials)
    years = np.clip(days / 365.25, 1e-3, 1e8)
    ratio = rng.uniform(0.1, 1, trials)
    eccentricity = np.where(days < 12, 0, rng.uniform(0, 0.9, trials))
    axis = (primary * (1 + ratio) * years**2) ** (1 / 3)
    companion_light = ratio**light
    blended = axis * parallax < 10
    size = ratio / (1 + ratio) - np.where(blended, companion_light / (1 + companion_light), 0)
    size = size * axis * parallax * 1000
    mean = 2 * np.pi * (times[None, :] / years[:, None] + rng.random(trials)[:, None])
    angle = solve_kepler(np.mod(mean, 2 * np.pi), eccentricity[:, None])
    along = np.cos(angle) - eccentricity[:, None]
    across = np.sqrt(1 - eccentricity**2)[:, None] * np.sin(angle)
    first, turn = rng.uniform(0, 2 * np.pi, (2, trials, 1))
    tilt = rng.uniform(-1, 1, (trials, 1))
    a = along * np.cos(first) - across * np.sin(first)
    b = (along * np.sin(first) + across * np.cos(first)) * tilt
    has_one = (rng.random(trials) < fraction)[:, None] * size[:, None]
    return has_one * (a * np.cos(turn) - b * np.sin(turn)), has_one * (a * np.sin(turn) + b * np.cos(turn))


def candidate_star(rng):
    star = load_candidate()
    motion = np.array([rng.normal(star[k], star[k + "_error"]) for k in ("pmra", "pmdec")])
    start = np.array([rng.normal(star[k], star[k + "_error"]) for k in ("x", "y")])
    parallax = draw_candidate_parallax(star, rng, 1)[0]
    elapsed = EPOCH - star["epoch"]
    parameters = np.array([*(start + motion * elapsed), *motion, parallax])
    covariance = np.diag([star["x_error"] ** 2, star["y_error"] ** 2, star["pmra_error"] ** 2, star["pmdec_error"] ** 2, 0.15**2])
    for i in (0, 1):
        spread = star[("pmra_error", "pmdec_error")[i]]
        covariance[i, i] += (spread * elapsed) ** 2
        covariance[i, i + 2] = covariance[i + 2, i] = spread**2 * elapsed
    return parameters, covariance


def curve_columns(times):
    first = (times - 2050) ** 2 / 2
    second = (times - 2050) ** 3 / 6 / JERK_TIME
    return [first, second]


def build_problem(star, catalogue, times, scans, drift, offset):
    from_gaia = scans is not None
    by_mass = lens_slopes(star, times)[0].T.ravel()
    by_star = np.array([s.T.ravel() for s in star_slopes(star, times)]).T
    if from_gaia:
        gaia_mass, gaia_star = catalogue_slopes(star, *scans)
        fit = catalogue_fit(star, *scans)
    else:
        gaia_mass, gaia_star, fit = np.zeros(5), np.eye(5), None
    design = np.vstack([np.column_stack([by_mass, by_star]), np.column_stack([gaia_mass, gaia_star])])
    visit = noise_matrix(times, visit_error(star, times), drift, 10, offset)
    size = 2 * len(times) + 5
    noise = np.zeros((size, size))
    count = len(times)
    noise[:count, :count] = noise[count : 2 * count, count : 2 * count] = visit
    noise[-5:, -5:] = catalogue
    curves = []
    gaia_curves = curve_columns(scans[0]) if from_gaia else [None, None]
    for curve, gaia_curve in zip(curve_columns(times), gaia_curves):
        for axis, turn in ((0, np.cos), (1, np.sin)):
            column = np.zeros(size)
            column[axis * count : (axis + 1) * count] = curve
            if from_gaia:
                column[-5:] = fit @ (gaia_curve * turn(scans[1]))
            curves.append(column)
    return design, noise, np.array(curves).T, fit


def fit_components(design, noise, curves, scales):
    parts = []
    for scale in scales:
        total = noise + scale**2 * curves @ curves.T
        factor = np.linalg.cholesky(total)
        white = np.linalg.solve(factor, design)
        size = np.linalg.norm(white, axis=0)
        basis, triangle = np.linalg.qr(white / size)
        first = np.linalg.inv(triangle)[0] / size[0]
        inverse = np.linalg.inv(factor)
        parts.append(
            {
                "weights": first @ basis.T @ inverse,
                "variance": first @ first,
                "inverse": inverse,
                "basis": basis,
                "constant": -np.log(np.diag(factor)).sum() - np.log(abs(np.diag(triangle)) * size).sum(),
            }
        )
    return parts


def component_weights(star, times, rng, binaries, trials=4000):
    x, _ = companion_paths(star[4], times, trials, rng, **binaries)
    design = np.column_stack([np.ones_like(times), times - 2050, *curve_columns(times)])
    fitted = np.linalg.lstsq(design, x.T, rcond=None)[0]
    pull = np.hypot(fitted[2], fitted[3])
    edges = [0, 0.01, 0.1, 1, np.inf]
    return np.clip(np.histogram(pull, edges)[0] / trials, 0.02, None)


def simulate(stars, times, rng, trials, problems, method, binaries=DEFAULT_BINARIES, assumed=DEFAULT_BINARIES):
    log_total = np.zeros((trials, len(MASS_GRID)))
    noise_model = {"drift": 25 if problems else 0, "offset": 100 if problems else 0}
    for star, catalogue, scans in stars:
        design, noise, curves, fit = build_problem(star, catalogue, times, scans, **noise_model)
        scales = {"straight": [0.0], "curved": [1.0], "mixture": ACCELERATIONS}[method]
        parts = fit_components(design, noise, curves, scales)
        chances = component_weights(star, visits(2031, 2069), rng, assumed) if method == "mixture" else np.ones(1)
        data = rng.normal(size=(trials, len(noise))) @ np.linalg.cholesky(noise).T
        if problems:
            count = len(times)
            both = times if scans is None else np.concatenate([times, scans[0]])
            x, y = companion_paths(star[4], both, trials, rng, **binaries)
            data[:, :count] += x[:, :count]
            data[:, count : 2 * count] += y[:, :count]
            if scans is not None:
                scan = x[:, count:] * np.cos(scans[1]) + y[:, count:] * np.sin(scans[1])
                data[:, -5:] += scan @ fit.T
        likelihood = np.zeros((trials, len(MASS_GRID)))
        logs, centers, misfits = [], [], []
        for part in parts:
            scaled = data @ part["inverse"].T
            misfit = np.sum(scaled**2, axis=1) - np.sum((scaled @ part["basis"]) ** 2, axis=1)
            misfits.append(misfit)
            logs.append(part["constant"] - misfit / 2)
            centers.append(data @ part["weights"])
        freedom = len(noise) - 6
        # Drop a star only if none of the fits, straight or curved, describes its data.
        keep = np.min(misfits, axis=0) < freedom + 3.5 * np.sqrt(2 * freedom)
        logs = np.array(logs) + np.log(chances / chances.sum())[:, None]
        logs = np.exp(logs - logs.max(axis=0))
        for part, height, center in zip(parts, logs, centers):
            gap = (MASS_GRID - LENS_MASS[0]) - center[:, None]
            likelihood += height[:, None] * np.exp(-(gap**2) / 2 / part["variance"]) / np.sqrt(part["variance"])
        log_total += np.where(keep[:, None], np.log(likelihood + 1e-300), 0)
    posterior = np.exp(log_total - log_total.max(axis=1, keepdims=True))
    cumulative = np.cumsum(posterior, axis=1)
    cumulative /= cumulative[:, -1:]
    truth = np.array([np.interp(LENS_MASS[0], MASS_GRID, c) for c in cumulative])
    levels = np.array([[np.interp(p, c, MASS_GRID) for p in (0.1587, 0.5, 0.8413)] for c in cumulative])
    return levels, truth


def summarize(levels, truth):
    unit = 100 / LENS_MASS[0]
    low, high = np.percentile(levels[:, 1], [15.87, 84.13])
    pulls = abs(levels[:, 1] - LENS_MASS[0]) / (levels[:, 2] - levels[:, 0]) * 2
    return {
        "claimed": np.median(levels[:, 2] - levels[:, 0]) / 2 * unit,
        "scatter": (high - low) / 2 * unit,
        "bias": (np.median(levels[:, 1]) - LENS_MASS[0]) * unit,
        "within1": 100 * np.mean(abs(truth - 0.5) < 0.34135),
        "within2": 100 * np.mean(abs(truth - 0.5) < 0.47725),
        "widening": np.percentile(pulls, 68.27),
        "widening2": np.percentile(pulls, 95.45) / 2,
    }


def gaia_stars(rng):
    scans = gaia_scans()
    chosen = []
    for row in load_stars():
        covariance = build_covariance(row)[np.ix_(CATALOGUE_ORDER, CATALOGUE_ORDER)]
        chosen.append((star_parameters(row, rng), covariance, scans))
    return chosen


def run(times, use_candidate, problems, method, trials=6000, tracks=60, seed=1, **options):
    rng = np.random.default_rng(seed)
    base = gaia_stars(rng)
    if not use_candidate:
        return summarize(*simulate(base, times, rng, trials, problems, method, **options))
    results = []
    for _ in range(tracks):
        star, covariance = candidate_star(rng)
        chosen = [*base, (star, covariance, None)]
        results.append(simulate(chosen, times, rng, trials // tracks, problems, method, **options))
    return summarize(*[np.concatenate(r) for r in zip(*results)])


LATE = visits(2055, 2069)
SCHEDULES = {
    "late": LATE,
    "2 in 2031": np.concatenate([visits(2031, 2031), LATE]),
    "2031, 2049": np.sort(np.concatenate([[2031.78, 2049.78], LATE])),
    "10 early": np.concatenate([visits(2031, 2035), LATE]),
    "yearly": visits(2031, 2069),
    "to 2059": visits(2031, 2059),
}


def test_closest_usable():
    global CLOSEST_USABLE, GLARE_ERROR
    usual = CLOSEST_USABLE, GLARE_ERROR
    rows = []
    print("\nwith the candidate: closest usable separation (arcsec), then late, 2031 and 2049, yearly, and the scatter of each")
    for label, problems, method, glare in (
        ("ideal", False, "straight", GLARE_ERROR),
        ("all problems", True, "mixture", GLARE_ERROR),
        ("all problems, poor seeing", True, "mixture", POOR_GLARE_ERROR),
    ):
        GLARE_ERROR = glare
        for CLOSEST_USABLE in (0.3, 0.5, 0.6, 0.7, 1.0):
            results = [run(SCHEDULES[n], True, problems, method, trials=3000) for n in ("late", "2031, 2049", "yearly")]
            values = [r[key] for key in ("claimed", "scatter") for r in results]
            print(f"{label:26s} {CLOSEST_USABLE}", *[f"{v:5.1f}" for v in values], flush=True)
            rows.append([label, CLOSEST_USABLE, *[round(float(v), 1) for v in values]])
    CLOSEST_USABLE, GLARE_ERROR = usual
    with open("data/closest_usable.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["case", "separation", "late", "two_early", "yearly", "late_scatter", "two_early_scatter", "yearly_scatter"])
        writer.writerows(rows)


def chance_of_late_start(first_year=2055, draws=200000):
    """Share of star E's possible paths with no usable visit before closest approach."""
    star, rng = load_candidate(), np.random.default_rng(11)
    motion = np.array([rng.normal(star[k], star[k + "_error"], draws) for k in ("pmra", "pmdec")])
    start = np.array([rng.normal(star[k], star[k + "_error"], draws) for k in ("x", "y")])
    start = start + motion * (EPOCH - star["epoch"])
    motion = motion - LENS_MOTION[:, None]
    closest = EPOCH - np.sum(start * motion, axis=0) / np.sum(motion**2, axis=0)
    times = visits(first_year, 2069)
    separation = np.hypot(*(start[:, :, None] + motion[:, :, None] * (times - EPOCH))) / 1000
    before = times < closest[:, None]
    print(f"\nno usable visit before closest approach if visits start in {first_year} (%)")
    for limit in (0.5, 0.6, 0.7, 1.0):
        print(limit, f"{100 * np.mean(~np.any(before & (separation >= limit), axis=1)):.1f}")


def main():
    chance_of_late_start()
    for use_candidate in (False, True):
        print("\nwith the candidate" if use_candidate else "\nstars A to D")
        for problems, method in ((False, "straight"), (True, "straight"), (True, "curved"), (True, "mixture")):
            for name, times in SCHEDULES.items():
                r = run(times, use_candidate, problems, method)
                print(
                    f"{'all problems' if problems else 'ideal':13s} {method:9s} {name:11s}",
                    f"claimed {r['claimed']:5.1f}  scatter {r['scatter']:5.1f}  bias {r['bias']:5.1f}",
                    f" within {r['within1']:3.0f} {r['within2']:3.0f}  widening needed for 1 and 2 sigma {r['widening']:.2f} {r['widening2']:.2f}",
                    flush=True,
                )

    test_closest_usable()
    print("\nstars A to D, all problems, mixture fit that assumes the standard binaries")
    changes = {
        "30% binaries": {"fraction": 0.30},
        "60% binaries": {"fraction": 0.60},
        "shorter periods": {"period": (4.8, 2.3)},
        "dark companions": {"light": 50},
        "0.6 solar mass stars": {"primary": 0.6},
        "1.2 solar mass stars": {"primary": 1.2},
    }
    for label, change in changes.items():
        binaries = {**DEFAULT_BINARIES, **change}
        for name in ("late", "2 in 2031", "2031, 2049"):
            r = run(SCHEDULES[name], False, True, "mixture", trials=4000, binaries=binaries)
            print(f"{label:22s} {name:11s} claimed {r['claimed']:5.1f}  scatter {r['scatter']:5.1f}  within {r['within1']:3.0f} {r['within2']:3.0f}", flush=True)


if __name__ == "__main__":
    main()
