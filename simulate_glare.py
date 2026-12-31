import argparse
import numpy as np

GRID = 2048
CENTER = GRID // 2
WAVELENGTH = 2.15e-6
DIAMETER = 38.5
INNER_DIAMETER = 11.1
STEP = DIAMETER / 704
PIXEL = np.degrees(WAVELENGTH / (GRID * STEP)) * 3600
SEGMENT = 1.254
GAP = 0.004
HALF_BOX = 8
HALF_CROP = 64

BH3_MAG = 9.08
PHOTONS_AT_ZERO = 4.5e9 * 0.35 * np.pi / 4 * (DIAMETER**2 - INNER_DIAMETER**2) * 0.4

STARS = {
    "A": {"separation": 2.80, "mag": 15.9, "shift": 134},
    "B": {"separation": 2.72, "mag": 16.8, "shift": 143},
    "C": {"separation": 1.81, "mag": 17.2, "shift": 202},
    "D": {"separation": 2.05, "mag": 16.4, "shift": 190},
}
CANDIDATE_MAG = 17.9
CANDIDATE_SEPARATIONS = [3.0, 2.0, 1.5, 1.0, 0.7, 0.5, 0.4, 0.3]
SKY_MAG = 13.0

CONDITIONS = {
    "normal": {"r0": 0.155, "low_order": 0.80, "polish_nm": 35, "segment_nm": 30},
    "poor_air": {"r0": 0.10, "low_order": 1.05, "polish_nm": 35, "segment_nm": 30},
    "rough_mirror": {"r0": 0.155, "low_order": 0.55, "polish_nm": 100, "segment_nm": 60},
}

FREQ = np.fft.fftfreq(GRID, STEP)
FREQ_STEP = FREQ[1]
FREQ_GRID = np.hypot(*np.meshgrid(FREQ, FREQ))
FREQ_GRID[0, 0] = 1


def nearest_segment(x, y):
    q = 2 * x / (np.sqrt(3) * SEGMENT)
    r = y / SEGMENT - x / (np.sqrt(3) * SEGMENT)
    s = -q - r
    q_round, r_round, s_round = np.round(q), np.round(r), np.round(s)
    q_gap, r_gap, s_gap = abs(q_round - q), abs(r_round - r), abs(s_round - s)
    fix_q = (q_gap > r_gap) & (q_gap > s_gap)
    fix_r = ~fix_q & (r_gap > s_gap)
    q_round = np.where(fix_q, -r_round - s_round, q_round)
    r_round = np.where(fix_r, -q_round - s_round, r_round)
    return q_round, r_round


def build_mirror(rng, segment_nm):
    axis = (np.arange(GRID) - GRID / 2 + 0.5) * STEP
    x, y = np.meshgrid(axis, axis)
    radius = np.hypot(x, y)
    mirror = ((radius < DIAMETER / 2) & (radius > INNER_DIAMETER / 2)).astype(float)

    for angle in np.pi / 6 + np.arange(6) * np.pi / 3:
        along = x * np.cos(angle) + y * np.sin(angle)
        across = -x * np.sin(angle) + y * np.cos(angle)
        mirror[(along > 0) & (abs(across) < 0.25)] = 0

    q, r = nearest_segment(x, y)
    q_index = (q + 40).astype(int).clip(0, 79)
    r_index = (r + 40).astype(int).clip(0, 79)
    label = q_index * 80 + r_index
    edge = (label != np.roll(label, 1, 0)) | (label != np.roll(label, 1, 1))
    mirror[edge] *= 1 - GAP / STEP

    size = segment_nm * 1e-9
    piston = rng.normal(0, 0.6 * size, 6400)[label]
    tilt_x = rng.normal(0, 0.57 * size / 0.36, 6400)[label]
    tilt_y = rng.normal(0, 0.57 * size / 0.36, 6400)[label]
    center_x = q * SEGMENT * np.sqrt(3) / 2
    center_y = (r + q / 2) * SEGMENT
    height = piston + tilt_x * (x - center_x) + tilt_y * (y - center_y)
    return mirror, height * 2 * np.pi / WAVELENGTH


def scale_to_variance(power, variance):
    return power * variance / (power.sum() * FREQ_STEP**2)


def random_screens(rng, amplitude):
    noise = rng.normal(size=(GRID, GRID)) + 1j * rng.normal(size=(GRID, GRID))
    screen = np.fft.fft2(noise * amplitude * FREQ_STEP)
    return screen.real, screen.imag


def simulate_night(seed, condition, frames=40):
    rng = np.random.default_rng(seed)
    mirror, segments = build_mirror(rng, condition["segment_nm"])

    r0 = condition["r0"] * (WAVELENGTH / 0.5e-6) ** 1.2
    fine = np.where(FREQ_GRID > 1, 0.023 * r0 ** (-5 / 3) * FREQ_GRID ** (-11 / 3), 0)
    coarse = np.where((FREQ_GRID <= 1) & (FREQ_GRID > 1 / DIAMETER), FREQ_GRID**-2.0, 0)
    air = np.sqrt(fine + scale_to_variance(coarse, condition["low_order"]))
    air[0, 0] = 0

    polish = np.where(FREQ_GRID > 1 / DIAMETER, FREQ_GRID**-2.5, 0)
    polish_phase = condition["polish_nm"] * 1e-9 * 2 * np.pi / WAVELENGTH
    polish = np.sqrt(scale_to_variance(polish, polish_phase**2))
    fixed_phase = random_screens(rng, polish)[0] + segments

    image = np.zeros((GRID, GRID))
    for _ in range(frames // 2):
        for phase in random_screens(rng, air):
            wave = mirror * np.exp(1j * (phase + fixed_phase))
            image += np.abs(np.fft.fftshift(np.fft.fft2(wave))) ** 2
    return image / (frames * np.sum(mirror**2) * GRID**2)


def cut_box(image, x, y, half):
    return image[y - half : y + half + 1, x - half : x + half + 1]


def build_fitter(image):
    k = 2j * np.pi * np.fft.fftfreq(GRID)
    spectrum = np.fft.fft2(np.fft.ifftshift(image))
    slope_x = np.fft.fftshift(np.fft.ifft2(spectrum * k[None, :]).real)
    slope_y = np.fft.fftshift(np.fft.ifft2(spectrum * k[:, None]).real)
    star, slope_x, slope_y = [
        cut_box(a, CENTER, CENTER, HALF_BOX).ravel() for a in (image, slope_x, slope_y)
    ]

    y, x = np.mgrid[-HALF_BOX : HALF_BOX + 1, -HALF_BOX : HALF_BOX + 1] / HALF_BOX
    x, y = x.ravel(), y.ravel()
    design = np.column_stack(
        [star, -slope_x, -slope_y, np.ones(x.size), x, y, x * x, x * y, y * y]
    )
    size = abs(design).max(axis=0)
    return np.linalg.pinv(design / size) / size[:, None]


def prepare_night(image):
    low, high = CENTER - HALF_CROP, CENTER + HALF_CROP
    crop = image[low:high, low:high]
    return {
        "image": image,
        "spectrum": np.fft.fft2(np.fft.ifftshift(crop)),
        "fitter": build_fitter(image),
    }


def shifted_star(spectrum, dx, dy):
    k = np.fft.fftfreq(2 * HALF_CROP)
    phase = np.exp(-2j * np.pi * (k[None, :] * dx + k[:, None] * dy))
    star = np.fft.fftshift(np.fft.ifft2(spectrum * phase).real)
    return cut_box(star, HALF_CROP, HALF_CROP, HALF_BOX)


def measure_position(night, star, shift, glare, rng, hours=1):
    angle = rng.uniform(0, 2 * np.pi)
    cos, sin = np.cos(angle), np.sin(angle)
    x = int(np.rint(CENTER + star["separation"] / PIXEL * cos))
    y = int(np.rint(CENTER + star["separation"] / PIXEL * sin))
    move = shift * 1e-6 / PIXEL
    flux = 10 ** (-0.4 * (star["mag"] - BH3_MAG))

    background = glare * cut_box(night["image"], x, y, HALF_BOX)
    sky = 10 ** (-0.4 * (SKY_MAG - BH3_MAG)) * PIXEL**2
    scene = background + sky + flux * shifted_star(night["spectrum"], move * cos, move * sin)
    photons = PHOTONS_AT_ZERO * 10 ** (-0.4 * BH3_MAG) * 3600 * hours
    observed = rng.poisson(np.clip(scene, 0, None) * photons) / photons

    fit = night["fitter"] @ observed.ravel()
    return (fit[1] * cos + fit[2] * sin) / fit[0] * PIXEL * 1e6


def position_error(nights, star, glare, pairs, rng):
    errors = []
    for _ in range(pairs):
        first, second = rng.choice(len(nights), 2, replace=False)
        before = measure_position(nights[first], star, 0, glare, rng)
        after = measure_position(nights[second], star, star["shift"], glare, rng)
        errors.append(after - before - star["shift"])
    return np.sqrt(np.mean(np.square(errors)) / 2)


def measured_offset(night, true_image, star, glare, rng, angle):
    x = int(np.rint(CENTER + star["separation"] / PIXEL * np.cos(angle)))
    y = int(np.rint(CENTER + star["separation"] / PIXEL * np.sin(angle)))
    flux = 10 ** (-0.4 * (star["mag"] - BH3_MAG))
    sky = 10 ** (-0.4 * (SKY_MAG - BH3_MAG)) * PIXEL**2
    scene = glare * cut_box(true_image, x, y, HALF_BOX) + sky
    scene = scene + flux * cut_box(true_image, CENTER, CENTER, HALF_BOX)
    photons = PHOTONS_AT_ZERO * 10 ** (-0.4 * BH3_MAG) * 3600
    observed = rng.poisson(np.clip(scene, 0, None) * photons) / photons
    fit = night["fitter"] @ observed.ravel()
    return fit[1:3] / fit[0] * PIXEL * 1e6


def mismatch_test(nights, share, rng, trials=300):
    names = list(STARS)
    same, different = np.zeros((2, trials, len(names), 2))
    for i in range(trials):
        order = rng.permutation(len(nights))
        assumed = nights[order[0]]
        angles = rng.uniform(0, 2 * np.pi, len(names))
        for j, name in enumerate(names):
            for store, pick in ((same, order[1]), (different, order[1 + j])):
                truth = (1 - share) * assumed["image"] + share * nights[pick]["image"]
                store[i, j] = measured_offset(assumed, truth, STARS[name], 1, rng, angles[j])
    for label, values in (("same for every star", same), ("different for each star", different)):
        absolute = np.sqrt(np.mean(values**2, axis=(0, 2)))
        relative = np.sqrt(np.mean((values - values[:, -1:]) ** 2, axis=(0, 2)))[:-1]
        print(f"mismatch {label}: absolute", absolute.round(1), " relative to star D", relative.round(1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=CONDITIONS, default="normal")
    parser.add_argument("--nights", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=400)
    parser.add_argument("--glare", type=float, default=1.0)
    parser.add_argument("--mismatch", type=float, default=0.0)
    args = parser.parse_args()

    nights = []
    for seed in range(1, args.nights + 1):
        image = simulate_night(seed, CONDITIONS[args.condition])
        nights.append(prepare_night(image))

    rng = np.random.default_rng(5)
    print(f"{args.condition}, glare x{args.glare:g}")
    for name, star in STARS.items():
        error = position_error(nights, star, args.glare, args.pairs, rng)
        print(f"star {name}: {error:.2f} uas per visit")
    for separation in CANDIDATE_SEPARATIONS:
        star = {"separation": separation, "mag": CANDIDATE_MAG, "shift": 360 / separation}
        error = position_error(nights, star, args.glare, args.pairs, rng)
        print(f"candidate at {separation} arcsec: {error:.1f} uas per visit", flush=True)
    if args.mismatch:
        mismatch_test(nights, args.mismatch, rng)


if __name__ == "__main__":
    main()
