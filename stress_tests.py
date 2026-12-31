import numpy as np
from forecast_mass import (
    apparent_position,
    lens_slopes,
    noise_matrix,
    random_companion,
    star_parameters,
    star_slopes,
    visits,
)
from predict_passes import LENS_MASS, build_covariance, load_stars

GAIA_START = 2014.77
GAIA_END = 2020.05
CATALOGUE_ORDER = [0, 1, 3, 4, 2]
TRIALS = 6000
LATE = visits(2055, 2069)
SCHEDULES = {
    "late only": LATE,
    "2 early": np.concatenate([visits(2031, 2031), LATE]),
    "10 early": np.concatenate([visits(2031, 2035), LATE]),
    "every year": visits(2031, 2069),
}


def gaia_scans(rng=None):
    if rng is None:
        times = np.linspace(GAIA_START, GAIA_END, 120)
        return np.repeat(times, 2), np.tile([0, np.pi / 2], 120)
    groups = rng.uniform(GAIA_START, GAIA_END, 25)
    times = np.repeat(groups, 3) + rng.normal(0, 0.01, 75)
    return times, np.repeat(rng.uniform(0, np.pi, 25), 3) + rng.normal(0, 0.05, 75)


def along_scan(positions, angles):
    return positions[:, 0] * np.cos(angles) + positions[:, 1] * np.sin(angles)


def catalogue_fit(star, times, angles):
    columns = []
    for i in range(5):
        step = np.zeros(5)
        step[i] = 1
        moved = apparent_position(star + step, times, 0) - apparent_position(star, times, 0)
        columns.append(along_scan(moved, angles))
    return np.linalg.pinv(np.array(columns).T)


def catalogue_slopes(star, times, angles):
    fit = catalogue_fit(star, times, angles)
    by_mass = fit @ along_scan(lens_slopes(star, times)[0], angles)
    by_star = np.array([fit @ along_scan(s, angles) for s in star_slopes(star, times)]).T
    return by_mass, by_star


def prepare_stars(rng):
    prepared = {}
    for row in load_stars():
        covariance = build_covariance(row)[np.ix_(CATALOGUE_ORDER, CATALOGUE_ORDER)]
        prepared[row["name"]] = (star_parameters(row, rng), covariance)
    return prepared


def design_matrix(star, times, scans, lensed=True, pull=0):
    by_mass = lens_slopes(star, times)[0].T.ravel()
    by_star = np.array([s.T.ravel() for s in star_slopes(star, times)]).T
    if lensed:
        gaia_mass, gaia_star = catalogue_slopes(star, *scans)
    else:
        gaia_mass, gaia_star = np.zeros(5), np.eye(5)
    design = np.block([[by_mass[:, None], by_star], [gaia_mass[:, None], gaia_star]])
    if pull:
        curve = (times - 2050) ** 2 / 2
        nothing = np.zeros_like(curve)
        gaia_curve = (scans[0] - 2050) ** 2 / 2
        fit = catalogue_fit(star, *scans)
        extra = np.array(
            [
                np.concatenate([curve, nothing, fit @ (gaia_curve * np.cos(scans[1]))]),
                np.concatenate([nothing, curve, fit @ (gaia_curve * np.sin(scans[1]))]),
            ]
        ).T
        design = np.hstack([design, extra])
        rows = np.zeros((2, design.shape[1]))
        rows[0, -2] = rows[1, -1] = 1
        design = np.vstack([design, rows])
    return design


def block_diagonal(blocks):
    size = sum(len(b) for b in blocks)
    result = np.zeros((size, size))
    start = 0
    for block in blocks:
        stop = start + len(block)
        result[start:stop, start:stop] = block
        start = stop
    return result


def covariance_matrix(times, gaia, precision=50, drift=0, offset=0, pull=0):
    visit = noise_matrix(times, precision, drift, 10, offset)
    blocks = [visit, visit, gaia]
    if pull:
        blocks.append(np.eye(2) * pull**2)
    return block_diagonal(blocks)


def fit_matrices(design, covariance):
    whiten = np.linalg.inv(np.linalg.cholesky(covariance))
    scaled = whiten @ design
    size = np.linalg.norm(scaled, axis=0)
    basis, triangle = np.linalg.qr(scaled / size)
    first = np.linalg.inv(triangle)[0] / size[0]
    variance = first @ first
    return first @ basis.T @ whiten, variance, whiten, basis


def mass_error(stars, times, scans, lensed=True, **options):
    information = 0
    for star, gaia in stars:
        design = design_matrix(star, times, scans, lensed, options.get("pull", 0))
        variance = fit_matrices(design, covariance_matrix(times, gaia, **options))[1]
        information += 1 / variance
    return 100 / LENS_MASS[0] / np.sqrt(information)


def ignored_lensing_bias(stars, times, scans):
    total = bias = 0
    for star, gaia in stars:
        design = design_matrix(star, times, scans, lensed=False)
        weights, variance, _, _ = fit_matrices(design, covariance_matrix(times, gaia))
        moved = catalogue_slopes(star, *scans)[0] * LENS_MASS[0]
        total += 1 / variance
        bias += weights[-5:] @ moved / variance
    return 100 * bias / total / LENS_MASS[0]


def simulate(stars, times, scans, rng, drift=0, offset=0, companions=False, model=None):
    model = model or {}
    pull = model.get("pull", 0)
    pulls, information = np.zeros(TRIALS), np.zeros(TRIALS)
    for star, gaia in stars:
        design = design_matrix(star, times, scans, pull=pull)
        weights, variance, whiten, basis = fit_matrices(design, covariance_matrix(times, gaia, **model))
        visit = np.linalg.cholesky(noise_matrix(times, 50, drift, 10, offset))
        count = len(times)
        data = np.zeros((TRIALS, len(design)))
        for start in (0, count):
            data[:, start : start + count] = rng.normal(size=(TRIALS, count)) @ visit.T
        data[:, 2 * count : 2 * count + 5] = rng.multivariate_normal(np.zeros(5), gaia, TRIALS)
        if companions:
            fit = catalogue_fit(star, *scans)
            both = np.concatenate([times, scans[0]])
            for i in range(TRIALS):
                wobble = random_companion(star, both, rng)
                if wobble is not None:
                    x, y = np.split(wobble, 2)
                    path = np.column_stack([x, y])
                    data[i, :count] += x[:count]
                    data[i, count : 2 * count] += y[:count]
                    data[i, 2 * count : 2 * count + 5] += fit @ along_scan(path[count:], scans[1])
        scaled = data @ whiten.T
        misfit = np.sum(scaled**2, axis=1) - np.sum((scaled @ basis) ** 2, axis=1)
        freedom = 2 * count - 1
        limit = freedom * (1 - 2 / (9 * freedom) + 2.75 * np.sqrt(2 / (9 * freedom))) ** 3
        keep = misfit < limit
        pulls += np.where(keep, data @ weights / variance, 0)
        information += keep / variance
    used = information > 0
    offsets = pulls[used] / information[used]
    claimed = 1 / np.sqrt(information[used])
    low, middle, high = np.percentile(offsets, [15.87, 50, 84.13]) * 100 / LENS_MASS[0]
    return {
        "claimed": np.median(claimed) * 100 / LENS_MASS[0],
        "bias": middle,
        "scatter": (high - low) / 2,
        "within1": 100 * np.mean(abs(offsets) < claimed),
        "within2": 100 * np.mean(abs(offsets) < 2 * claimed),
        "lost": 100 * (1 - np.mean(used)),
    }


def print_gaia_test(stars, scans, rng):
    print("Mass error (%) by treatment of the Gaia catalogue")
    print(f"{'schedule':12s} {'plain':>7s} {'lensed':>7s} {'bias if ignored':>16s} {'range over scan patterns':>26s}")
    for name, times in SCHEDULES.items():
        values = [mass_error(stars, times, gaia_scans(rng)) for _ in range(100)]
        print(
            f"{name:12s} {mass_error(stars, times, scans, lensed=False):7.2f}"
            f" {mass_error(stars, times, scans):7.2f}"
            f" {ignored_lensing_bias(stars, times, scans):16.2f}"
            f" {min(values):18.2f} -{max(values):6.2f}"
        )


def print_combined_test(stars, scans, rng):
    everyone = list(stars.values())
    without_c = [stars[name] for name in "ABD"]
    problems = [
        ("no problems", everyone, {}),
        ("companions", everyone, {"companions": True}),
        ("companions, offset 100", everyone, {"companions": True, "offset": 100}),
        ("same, drift 25", everyone, {"companions": True, "offset": 100, "drift": 25}),
        ("same, without C", without_c, {"companions": True, "offset": 100, "drift": 25}),
    ]
    models = {
        "simple fit": lambda p: {},
        "careful fit": lambda p: {"offset": p.get("offset", 0), "drift": p.get("drift", 0)},
        "careful fit with curves": lambda p: {
            "offset": p.get("offset", 0),
            "drift": p.get("drift", 0),
            "pull": 1,
        },
    }
    for model_name, build in models.items():
        print(f"\n{model_name}: claimed error, bias, scatter (%), then % of results within 1 and 2 claimed errors")
        for label, chosen, problem in problems:
            for name, times in SCHEDULES.items():
                r = simulate(chosen, times, scans, rng, model=build(problem), **problem)
                print(
                    f"{label:24s} {name:11s} {r['claimed']:6.1f} {r['bias']:6.1f} {r['scatter']:6.1f}"
                    f" {r['within1']:6.0f} {r['within2']:4.0f}"
                )


def main():
    rng = np.random.default_rng(3)
    stars = prepare_stars(rng)
    scans = gaia_scans()
    print_gaia_test(list(stars.values()), scans, rng)
    print_combined_test(stars, scans, rng)


if __name__ == "__main__":
    main()
