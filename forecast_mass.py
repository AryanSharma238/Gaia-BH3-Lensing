import csv
import numpy as np

EPOCH = 2017.5
BH3_MOTION = np.array([-28.2142, -155.3603])


def load_stars(path="data/forecast_stars.csv"):
    with open(path) as f:
        return [
            {key: float(value) for key, value in row.items() if key != "source_id"}
            for row in csv.DictReader(f)
        ]


def visits(start, end):
    return np.arange(start, end + 0.01, 0.5)


def shift_size(separation, einstein_radius, mass_factor):
    root = np.sqrt(separation**2 + 4 * mass_factor * einstein_radius**2)
    return (root - separation) / 2 * 1000


def mass_signal(star, times):
    start = np.array([star["x"], star["y"]])
    motion = np.array([star["pmra"], star["pmdec"]]) - BH3_MOTION
    offset = start + motion * (times[:, None] - EPOCH)
    separation = np.hypot(offset[:, 0], offset[:, 1])

    step = 0.01
    upper = shift_size(separation, star["einstein_radius"], 1 + step)
    lower = shift_size(separation, star["einstein_radius"], 1 - step)
    slope = (upper - lower) / (2 * step)
    return slope[:, None] * offset / separation[:, None]


def remove_straight_line(signal, times):
    design = np.column_stack([np.ones_like(times), times - times.mean()])
    fit, *_ = np.linalg.lstsq(design, signal, rcond=None)
    return signal - design @ fit


def mass_error(stars, times, precision):
    information = 0
    for star in stars:
        leftover = remove_straight_line(mass_signal(star, times), times)
        information += np.sum(leftover**2) / precision**2
    return 100 / np.sqrt(information)


def main():
    stars = load_stars()
    print("Mass error in 2070 (%)")
    print("start  50 uas  20 uas")
    for start in range(2030, 2061, 5):
        times = visits(start, 2070)
        errors = [mass_error(stars, times, p) for p in (50, 20)]
        print(f"{start}   {errors[0]:5.1f}   {errors[1]:5.1f}")

    split = np.concatenate([visits(2030, 2034.5), visits(2055, 2070)])
    errors = [mass_error(stars, split, p) for p in (50, 20)]
    print(f"2030-2034.5 and 2055-2070: {errors[0]:.1f}, {errors[1]:.1f}")


if __name__ == "__main__":
    main()
