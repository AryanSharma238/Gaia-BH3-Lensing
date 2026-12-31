import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

import simulate_glare as glare
from forecast_mass import LENS_MOTION, catalogue_errors, mass_error, star_parameters, visits
from predict_passes import EPOCH, load_stars, predict_pass

COLORS = {"A": "#0a62a6", "B": "#c65102", "C": "#007a5e", "D": "#6a3d9a"}
LINES = {"A": "-", "B": "--", "C": "-.", "D": ":"}
PRECISIONS = [(100, "#555555", "-"), (50, "#c65102", "--"), (20, "#007a5e", "-."), (10, "#0a62a6", ":")]
GLARE_TESTS = [
    ("normal", 1, "Normal night", "o", "#1b6ca8", 8),
    ("poor_air", 1, "Poor air", "s", "#5b9bc8", 4),
    ("rough_mirror", 1, "Rough mirror", "^", "#0b3c5d", 4),
    ("rough_mirror", 10, "Rough mirror, 10x glare", "D", "#d07a1e", 4),
]


def label_panels(*axes):
    for letter, ax in zip("ab", axes):
        ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontsize=10, weight="bold")


def draw_passes(stars):
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.9, 3.1), layout="constrained")
    path = LENS_MOTION * (np.array([[2017.5], [2075]]) - EPOCH) / 1000
    left.plot(path[:, 0], path[:, 1], color="#444444", lw=2)
    for year in range(2020, 2071, 10):
        x, y = LENS_MOTION * (year - EPOCH) / 1000
        left.plot(x, y, "o", color="#444444", ms=4)
        left.text(x + 0.25, y, str(year), ha="right", va="center")
    left.text(2.4, 0.75, "Gaia BH3 path")

    years = np.linspace(2018, 2085, 135)
    places = {"A": (2030, 146), "B": (2062, 118), "C": (2057, 199), "D": (2074, 196)}
    moves = {"A": (-0.35, 0), "B": (-0.35, 0.45), "C": (-0.35, -0.45), "D": (0.35, 0)}
    for star in stars:
        name = star["name"]
        x, y = star_parameters(star, np.random.default_rng(1))[:2] / 1000
        side = "right" if name == "D" else "left"
        left.plot(x, y, "*", color=COLORS[name], ms=10)
        left.text(x + moves[name][0], y + moves[name][1], name, color=COLORS[name], weight="bold", ha=side, va="center")
        low, middle, high = predict_pass(star, np.random.default_rng(1), years)["curve"].T
        right.fill_between(years, low, high, color=COLORS[name], alpha=0.15, lw=0)
        right.plot(years, middle, LINES[name], color=COLORS[name], lw=1.8)
        right.text(*places[name], name, color=COLORS[name], weight="bold", ha="center")
    left.set(xlim=(4.2, -6), ylim=(-10, 1.5), xlabel="East offset (arcsec)", ylabel="North offset (arcsec)")
    left.set_aspect("equal")
    right.set(xlim=(2018, 2085), ylim=(0, 235), xlabel="Year", ylabel="Predicted shift (µas)")
    label_panels(left, right)
    fig.savefig("figures/fig1_passes.png")


def draw_forecast(stars):
    rng = np.random.default_rng(1)
    everyone = [(star_parameters(s, rng), catalogue_errors(s)) for s in stars]
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.9, 2.6), layout="constrained")
    ends, starts = np.arange(2036, 2081), np.arange(2031, 2061)
    for precision, color, line in PRECISIONS:
        errors = [mass_error(everyone, visits(2031, end - 1), precision=precision) for end in ends]
        left.plot(ends, errors, line, color=color)
        left.text(2081, errors[-1], f"{precision} µas", color=color, va="center")
    for precision, color, line in PRECISIONS[1:3]:
        errors = [mass_error(everyone, visits(start, 2069), precision=precision) for start in starts]
        right.plot(starts, errors, line, color=color)
        right.text(2060.7, errors[-1], f"{precision} µas", color=color, va="center")
    late = visits(2055, 2069)
    before = mass_error(everyone, late)
    after = mass_error(everyone, np.concatenate([visits(2031, 2031), late]))
    arrow = {"arrowstyle": "->", "color": "#c65102", "lw": 1.2}
    right.plot(2055, after, "D", color="#c65102", ms=6)
    right.annotate("", (2055, after * 1.15), (2055, before * 0.96), arrowprops=arrow)
    right.annotate(
        "50 µas, with two\nvisits added in 2031",
        (2055, after * 0.9),
        (2051, 3.2),
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "-", "lw": 0.6, "color": "#555555"},
    )
    left.axvspan(2063.9, 2067.8, color="#dddddd", lw=0)
    left.text(2063, 1.25, "passes B, C, D", ha="right")
    left.set(xlim=(2035, 2090), ylim=(1, 300), xlabel="Monitoring ends (starts 2031)")
    right.set(xlim=(2029, 2067), ylim=(2, 100), xlabel="Monitoring starts (ends 2069)")
    for ax, ticks in ((left, [1, 3, 10, 30, 100, 300]), (right, [2, 5, 10, 20, 50, 100])):
        ax.set(yscale="log", ylabel="Error on lens mass (%)")
        ax.set_yticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
    label_panels(left, right)
    fig.savefig("figures/fig2_start_year.png")


def draw_glare():
    nights = {}
    for condition, _, _, _, _, count in GLARE_TESTS:
        if condition not in nights:
            images = [glare.simulate_night(seed, glare.CONDITIONS[condition]) for seed in range(1, count + 1)]
            nights[condition] = [glare.prepare_night(image) for image in images]
    night = nights["normal"][0]["image"]
    scene = night.copy()
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 3.3), layout="constrained")
    for (name, star), angle in zip(glare.STARS.items(), np.radians([140, 35, 250, 320])):
        flux = 10 ** (-0.4 * (star["mag"] - glare.BH3_MAG))
        x, y = star["separation"] * np.cos(angle), star["separation"] * np.sin(angle)
        column = int(np.rint(glare.CENTER + x / glare.PIXEL))
        row = int(np.rint(glare.CENTER + y / glare.PIXEL))
        box = glare.cut_box(night, glare.CENTER, glare.CENTER, 60)
        scene[row - 60 : row + 61, column - 60 : column + 61] += flux * box
        left.plot(x, y, "o", mfc="none", mec="white", ms=11)
        left.text(x + 0.25, y + 0.22, name, color="white", fontsize=9)
    small = scene.reshape(256, 8, 256, 8).max(axis=(1, 3)) / night.max()
    edge = glare.CENTER * glare.PIXEL
    shown = left.imshow(small, origin="lower", extent=[-edge, edge, -edge, edge], norm=LogNorm(1e-7, 1e-2), cmap="magma")
    left.set(xlim=(-3.4, 3.4), ylim=(-3.4, 3.4), xlabel="Offset from BH3 (arcsec)", ylabel="Offset (arcsec)")
    left.set_title("Simulated image", loc="left")
    fig.colorbar(shown, ax=left, label="Brightness relative to BH3's peak", shrink=0.85)

    for i, (condition, strength, label, marker, color, _) in enumerate(GLARE_TESTS):
        rng = np.random.default_rng(5)
        errors = [glare.position_error(nights[condition], s, strength, 400, rng) for s in glare.STARS.values()]
        print(label, *[f"{e:.2f}" for e in errors])
        right.plot(np.arange(4) + (i - 1.5) * 0.13, errors, marker, color=color, ms=5.5, label=label)
    right.axhline(50, color="#444444", lw=1, ls="--")
    right.text(3.45, 56, "50: pass mark", ha="right")
    ticks = [0.5, 1, 2, 5, 10, 20, 50, 100]
    right.set(yscale="log", ylim=(0.3, 120), xlim=(-0.5, 3.5), xlabel="Star", ylabel="Position error from glare (µas)")
    right.set_xticks(range(4), list(glare.STARS))
    right.set_yticks(ticks, [str(t) for t in ticks])
    right.minorticks_off()
    right.grid(axis="y", color="#dddddd", lw=0.5)
    right.set_axisbelow(True)
    right.set_title("Error per visit", loc="left")
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2, frameon=False)
    label_panels(left, right)
    fig.savefig("figures/fig3_glare.png")


def main():
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9, "savefig.dpi": 400})
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})
    stars = load_stars()
    draw_passes(stars)
    draw_forecast(stars)
    draw_glare()


if __name__ == "__main__":
    main()
