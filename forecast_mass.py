import csv
import numpy as np
from predict_passes import (
    BH3_DEC,
    BH3_PARALLAX,
    BH3_PMDEC,
    BH3_PMRA,
    BH3_RA,
    DISTANCE_SCALE,
    EPOCH,
    LENS_CONSTANT,
    LENS_MASS,
    MAS_PER_DEGREE,
    OTHER_SCALES,
    image_shift,
    load_stars,
    parallax_factors,
    predict_pass,
)

LENS_MOTION = np.array([BH3_PMRA[0], BH3_PMDEC[0]])
STEPS = [0.01, 0.01, 0.001, 0.001, 0.001]
ORDER = ["ra", "dec", "pmra", "pmdec", "parallax"]
BINARY_FRACTION = 0.45
BLACK_HOLE_MASS = 31.11
NEW_INSTRUMENT_YEAR = 2050
CURRENT_TELESCOPES = {
    "Keck AO": (70, 150),
    "Hubble": (200, 200),
    "Webb": (75, 200),
}


def visits(first_year, last_year):
    years = np.arange(first_year, last_year + 1)
    return np.sort(np.concatenate([years + 0.32, years + 0.78]))


def star_parameters(star, rng):
    x = (star["ra"] - BH3_RA) * np.cos(np.radians(BH3_DEC)) * MAS_PER_DEGREE
    y = (star["dec"] - BH3_DEC) * MAS_PER_DEGREE
    parallax = np.median(predict_pass(star, rng)["parallax"])
    return np.array([x, y, star["pmra"], star["pmdec"], parallax])


def catalogue_errors(star):
    return np.array([star[key + "_error"] for key in ORDER]) * star["error_scale"]


def load_reference_stars(path="data/reference_stars.csv"):
    distance = np.linspace(0.1, 20, 4000)
    prior = distance**2 * np.exp(-distance / DISTANCE_SCALE)
    parameters, errors = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            star = {key: float(value) for key, value in row.items() if key != "source_id"}
            star["error_scale"] = 1.5
            offset = (1 / distance - star["parallax"]) / (1.5 * star["parallax_error"])
            weight = np.cumsum(prior * np.exp(-0.5 * offset**2))
            parallax = 1 / np.interp(0.5, weight / weight[-1], distance)
            x = (star["ra"] - BH3_RA) * np.cos(np.radians(BH3_DEC)) * MAS_PER_DEGREE
            y = (star["dec"] - BH3_DEC) * MAS_PER_DEGREE
            parameters.append(np.array([x, y, star["pmra"], star["pmdec"], parallax]))
            errors.append(catalogue_errors(star))
    return parameters, errors


def halo_mass(distance):
    """Projected mass (solar) within a distance (au), from equation 12 of Adamek et al. (2019)."""
    gravity, solar_mass, au = 6.674e-11, 1.989e30, 1.496e11
    equality_time, equality_density = 2.4e12, 2.1e-16
    radius = np.asarray(distance) * au
    scale = equality_time**1.5 * (2 * gravity * BLACK_HOLE_MASS * solar_mass) ** 0.75
    density = equality_density / 2 * scale * radius**-2.25
    sphere = 4 * np.pi * density * radius**3 / 0.75
    return 1.35 * sphere / solar_mass


def apparent_position(parameters, times, mass, halo=0):
    elapsed = times[:, None] - EPOCH
    factors = parallax_factors(times)
    star = parameters[:2] + parameters[2:4] * elapsed + parameters[4] * factors
    lens = LENS_MOTION * elapsed + BH3_PARALLAX[0] * factors
    offset = star - lens
    separation = np.hypot(offset[:, 0], offset[:, 1])
    total = mass + halo * halo_mass(separation / BH3_PARALLAX[0])
    einstein_squared = LENS_CONSTANT * total * (BH3_PARALLAX[0] - parameters[4])
    shift = image_shift(separation, einstein_squared)
    return (star + (shift / separation)[:, None] * offset) * 1000


def star_slopes(star, times):
    mass = LENS_MASS[0]
    slopes = []
    for i, step in enumerate(STEPS):
        change = np.zeros(5)
        change[i] = step
        upper = apparent_position(star + change, times, mass)
        lower = apparent_position(star - change, times, mass)
        slopes.append((upper - lower) / (2 * step))
    return slopes


def lens_slopes(star, times):
    mass = LENS_MASS[0]
    by_mass = apparent_position(star, times, mass + 0.5) - apparent_position(star, times, mass - 0.5)
    by_halo = apparent_position(star, times, mass, 0.1) - apparent_position(star, times, mass, -0.1)
    return [by_mass, by_halo / 0.2]


def noise_matrix(times, precision, slow_error, slow_years, offset):
    gap = abs(times[:, None] - times)
    slow = slow_error**2 * np.exp(-gap / slow_years)
    early = (times < NEW_INSTRUMENT_YEAR).astype(float)
    shared = offset**2 * np.outer(early, early)
    return np.diag(np.broadcast_to(precision, times.shape) ** 2.0) + slow + shared


def lens_information(stars, times, precision=50, slow_error=0, slow_years=10, pull=0, offset=0):
    weight = np.linalg.inv(noise_matrix(times, precision, slow_error, slow_years, offset))
    total = np.zeros((2, 2))
    for star, errors in stars:
        slopes = lens_slopes(star, times) + star_slopes(star, times)
        prior = list(1 / errors**2)
        if pull:
            curve = (times - 2050) ** 2 / 2
            nothing = np.zeros_like(curve)
            slopes += [np.column_stack([curve, nothing]), np.column_stack([nothing, curve])]
            prior += [1 / pull**2] * 2
        slopes = np.array(slopes)
        info = sum(slopes[:, :, axis] @ weight @ slopes[:, :, axis].T for axis in (0, 1))
        info[2:, 2:] += np.diag(prior)
        hidden = np.linalg.solve(info[2:, 2:], info[2:, :2])
        total += info[:2, :2] - info[:2, 2:] @ hidden
    return total


def mass_error(stars, times, **options):
    information = lens_information(stars, times, **options)
    return 100 / LENS_MASS[0] / np.sqrt(information[0, 0])


def halo_significance(stars, times, **options):
    information = lens_information(stars, times, **options)
    information[0, 0] += 1 / LENS_MASS[1] ** 2
    return 1 / np.sqrt(np.linalg.inv(information)[1, 1])


def distorted_field_error(stars, times, precision=50):
    count = len(times)
    size = 1 + 5 * len(stars) + 6 * count
    information = np.zeros((size, size))
    for i, (star, errors) in enumerate(stars):
        design = np.zeros((2 * count, size))
        design[:, 0] = lens_slopes(star, times)[0].T.ravel() * LENS_MASS[0]
        first = 1 + 5 * i
        design[:, first : first + 5] = np.array([s.T.ravel() for s in star_slopes(star, times)]).T
        frame = 1 + 5 * len(stars) + 6 * np.arange(count)
        for j, value in enumerate([1, star[0] / 1e4, star[1] / 1e4]):
            design[np.arange(count), frame + j] = value
            design[count + np.arange(count), frame + 3 + j] = value
        information += design.T @ design / precision**2
        spots = np.arange(first, first + 5)
        information[spots, spots] += 1 / errors**2
    scale = 1 / np.sqrt(np.diag(information))
    covariance = np.linalg.inv(information * np.outer(scale, scale))
    return 100 * scale[0] * np.sqrt(covariance[0, 0])


def random_companion(star, times, rng):
    if rng.random() > BINARY_FRACTION:
        return None
    period = 10 ** rng.normal(4.8, 2.3) / 365.25
    if period < 3:
        return None
    ratio = rng.uniform(0.1, 1)
    orbit = (0.8 * (1 + ratio) * period**2) ** (1 / 3)
    size = orbit * ratio / (1 + ratio) * star[4] * 1000
    phase = 2 * np.pi * (times / period + rng.random())
    x = size * np.cos(phase)
    y = size * np.sin(phase) * rng.uniform(-1, 1)
    turn = rng.uniform(0, 2 * np.pi)
    return np.concatenate([x * np.cos(turn) - y * np.sin(turn), x * np.sin(turn) + y * np.cos(turn)])


def looks_straight(star, errors, times, companion, precision=50):
    design = np.array([s.T.ravel() for s in star_slopes(star, times)]).T / precision
    design = np.vstack([design, np.diag(1 / errors)])
    size = np.linalg.norm(design, axis=0)
    basis, _ = np.linalg.qr(design / size)
    signal = np.concatenate([companion / precision, np.zeros(5)])
    leftover = signal - basis @ (basis.T @ signal)
    return leftover @ leftover < 40


def companion_test(stars, schedules, rng, trials=5000):
    longest = schedules[-1]
    saved = {}
    results = []
    clean = 0
    for _ in range(trials):
        usable = []
        for star, errors in stars:
            companion = random_companion(star, longest, rng)
            usable.append(companion is None or looks_straight(star, errors, longest, companion))
        key = tuple(usable)
        clean += sum(key)
        if key not in saved:
            chosen = [s for s, good in zip(stars, key) if good]
            saved[key] = [mass_error(chosen, t) if chosen else np.inf for t in schedules]
        results.append(saved[key])
    return clean / trials / len(stars), np.array(results)


def main():
    rng = np.random.default_rng(1)
    stars = {s["name"]: (star_parameters(s, rng), catalogue_errors(s)) for s in load_stars()}
    everyone = list(stars.values())
    late = visits(2055, 2069)
    schedules = [
        late,
        np.concatenate([visits(2031, 2031), late]),
        np.concatenate([visits(2031, 2035), late]),
        visits(2031, 2069),
    ]

    def show(label, chosen=everyone, function=mass_error, **options):
        print(f"{label:28s}", *[f"{function(chosen, t, **options):6.1f}" for t in schedules])

    print("Mass error (%): late only, 2 early visits, 10 early visits, every year")
    show("all four stars")
    show("without A", [stars[n] for n in "BCD"])
    show("without C", [stars[n] for n in "ABD"])
    show("without A and C", [stars[n] for n in "BD"])
    for scale in OTHER_SCALES:
        changed = [{**s, "min_distance_kpc": 0, "distance_scale": scale} for s in load_stars()]
        group = [(star_parameters(s, np.random.default_rng(1)), catalogue_errors(s)) for s in changed]
        show(f"no limits, prior {scale} kpc", group)
    show("20 uas per visit", precision=20)
    for slow in (10, 25, 50):
        show(f"slow error {slow} uas", slow_error=slow)
    for offset in (50, 100, 200):
        show(f"instrument offset {offset} uas", offset=offset)
    for pull in (0.2, 1):
        show(f"pulls up to {pull} uas/yr^2", pull=pull)
    show("image distortion", everyone + list(zip(*load_reference_stars())), distorted_field_error)

    share, results = companion_test(everyone, schedules, rng)
    print(f"chance that a star has no visible wobble: {share:.2f}")
    for level in (16, 50, 84):
        row = np.percentile(results, level, axis=0, method="lower")
        print(f"straight stars only, {level}%   ", *[f"{v:6.1f}" for v in row])

    print("Two visits in 2027 with a current telescope, then 2055-69")
    times = np.concatenate([visits(2027, 2027), late])
    for name, (precision, offset) in CURRENT_TELESCOPES.items():
        errors = np.where(times < NEW_INSTRUMENT_YEAR, precision, 50)
        print(f"{name:28s} {mass_error(everyone, times, precision=errors, offset=offset):6.1f}")

    print("Halo significance from 2031 to 2069 and 2079")
    for precision, slow in ((50, 0), (20, 0), (20, 10)):
        values = [
            halo_significance(everyone, visits(2031, end), precision=precision, slow_error=slow)
            for end in (2069, 2079)
        ]
        print(f"{precision} uas per visit, {slow} uas slow:", *[f"{v:.1f}" for v in values])


if __name__ == "__main__":
    main()
