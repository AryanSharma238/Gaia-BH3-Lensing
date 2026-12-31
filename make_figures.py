import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from campaigns import GLARE_ERROR, GLARE_SEPARATION, POOR_GLARE_ERROR
from measure_candidate import CUTOUTS, IMAGES, bh3_position, gaia_position, remove_glare
from predict_passes import load_candidate, load_stars, predict_pass

COLORS = {"A": "#0072B2", "B": "#B85C00", "C": "#00795A", "D": "#6A3D9A", "E": "#C00000"}
STYLES = {"A": "-", "B": "--", "C": "-.", "D": ":", "E": "-"}
FOLDER = Path("figures")
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "savefig.dpi": 400,
    }
)


def letter(axes, text):
    axes.text(-0.02, 1.04, text, transform=axes.transAxes, fontsize=10, fontweight="bold", ha="right")


def cleaned_image(index):
    cutouts = np.load(CUTOUTS)
    image, x, y = [cutouts[f"{key}{index}"].astype(float) for key in ("image", "x", "y")]
    cleaned, _, noise = remove_glare(image, x, y, IMAGES[index][1])
    return cleaned / noise, x, y


def stacked_image():
    side = np.arange(-9.6, 5.8, 0.2)
    x, y = np.meshgrid(side, np.arange(-9.6, 0, 0.2))
    total = np.zeros_like(x)
    for index in range(len(IMAGES)):
        cleaned, x_old, y_old = cleaned_image(index)
        total += griddata((x_old.ravel(), y_old.ravel()), cleaned.ravel(), (x, y), method="linear")
    return total / np.sqrt(len(IMAGES)), x, y


def draw_field(axes, index, name):
    if index is None:
        image, x, y = stacked_image()
        label, year, top = "all four images", 2008.9, 14
    else:
        image, x, y = cleaned_image(index)
        band, year = IMAGES[index]
        label, top = f"{band}, {int(year)}", 7
    axes.pcolormesh(x, y, image, cmap="gray_r", vmin=-top / 5, vmax=top, shading="nearest", rasterized=True)
    for star in load_stars():
        place = gaia_position(star, year)
        axes.plot(*place, "o", mfc="none", mec=COLORS[star["name"]], ms=11, mew=1)
        side = {"A": -0.8, "B": -0.8, "C": 0.1, "D": 0.8}[star["name"]]
        axes.text(place[0] + side, place[1] - 0.8, star["name"], color=COLORS[star["name"]], ha="center", va="center", fontweight="bold")
    axes.plot([-1.75, -2.35], [-6.15, -6.15], color=COLORS["E"], lw=1.5)
    axes.plot([-1.34, -1.34], [-6.6, -7.2], color=COLORS["E"], lw=1.5)
    axes.text(-2.0, -5.5, "E", color=COLORS["E"], ha="center", va="center", fontweight="bold")
    path = np.array([bh3_position(t) for t in (2030, 2070)])
    axes.plot(path[:, 0], path[:, 1], color="#222222", lw=0.9)
    for t in (2030, 2040, 2050, 2060, 2070):
        spot = bh3_position(t)
        axes.plot(*spot, "o", color="#222222", ms=2.5)
        if name and t in (2050, 2070):
            axes.text(spot[0] + 0.3, spot[1], str(t), fontsize=7, ha="right", va="center")
    axes.set_aspect("equal")
    axes.set_xlim(2.8, -5.6)
    axes.set_ylim(-9.4, -1)
    axes.set_xlabel("East offset (arcsec)")
    axes.text(0.03, 0.03, label, transform=axes.transAxes, fontsize=7)


def figure_passes():
    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.65), width_ratios=[1, 1, 1.25], layout="constrained")
    draw_field(axes[0], None, True)
    draw_field(axes[1], 3, False)
    axes[0].set_ylabel("North offset (arcsec)")
    axes[1].set_yticklabels([])
    years = np.arange(2020, 2086, 0.5)
    ends = {}
    for star in [*load_stars(), load_candidate()]:
        name = star["name"]
        curve = predict_pass(star, np.random.default_rng(1), years)["curve"]
        axes[2].fill_between(years, curve[:, 0], curve[:, 2], color=COLORS[name], alpha=0.15, lw=0)
        axes[2].plot(years, curve[:, 1], STYLES[name], color=COLORS[name], lw=1.5)
        ends[name] = curve[:, 1].max()
    axes[2].set_yscale("log")
    axes[2].set_ylim(30, 4000)
    axes[2].set_yticks([50, 100, 200, 500, 1000, 2000], ["50", "100", "200", "500", "1000", "2000"])
    axes[2].minorticks_off()
    for name, x, y in (("A", 2032, 160), ("B", 2071, 96), ("C", 2076, 260), ("D", 2082, 175), ("E", 2050, 1000)):
        axes[2].text(x, y, name, color=COLORS[name], fontweight="bold", ha="center")
    axes[2].set_xlim(2020, 2085)
    axes[2].set_xlabel("Year")
    axes[2].set_ylabel("Predicted shift (µas)")
    for axis, text in zip(axes, "abc"):
        letter(axis, text)
    figure.savefig(FOLDER / "fig1_passes.png", bbox_inches="tight")
    return figure


def figure_schedule():
    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), layout="constrained")
    years = np.arange(2031, 2055)
    for name, color, style, label, height in (
        ("without", "#0072B2", "-", "Stars A to D", 28.6),
        ("with", COLORS["E"], "--", "Stars A to E", 7.6),
    ):
        table = np.loadtxt(f"data/pairs_{name}_candidate.csv", delimiter=",")
        axes[0].plot(years, table[0], style, color=color, lw=1.6, marker="o", ms=2.5)
        axes[0].text(2032, height, label, color=color)
    axes[0].axvline(2049.95, color="#6B6B6B", lw=0.8, ls=":")
    axes[0].text(2049.2, 14.5, "camera\nchange", color="#555555", fontsize=7, ha="right", va="center")
    axes[0].set_ylim(0, 32)
    axes[0].set_xticks([2030, 2040, 2050])
    axes[0].set_xlabel("Year of second early visit")
    axes[0].set_ylabel("Error on lens mass (%)")

    axes[1].plot(GLARE_SEPARATION, GLARE_ERROR, "-o", color="#222222", ms=3, lw=1.3)
    axes[1].plot(GLARE_SEPARATION, POOR_GLARE_ERROR, "--s", color="#6B6B6B", ms=2.5, lw=1)
    axes[1].text(1.03, 60, "poor seeing", color="#555555", fontsize=7)
    axes[1].text(0.62, 6.5, "normal\nnight", color="#222222", fontsize=7, ha="center")
    axes[1].axhline(50, color="#0072B2", lw=0.8, ls=":")
    axes[1].text(3.2, 33, "50 µas", color="#0072B2", fontsize=7, ha="right")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlim(0.27, 3.4)
    axes[1].set_ylim(0.7, 1500)
    axes[1].set_xticks([0.3, 0.5, 1, 2, 3], ["0.3", "0.5", "1", "2", "3"])
    axes[1].set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    axes[1].minorticks_off()
    axes[1].set_xlabel("Separation from BH3 (arcsec)")
    axes[1].set_ylabel("Error from glare (µas)")

    with open("data/closest_usable.csv") as f:
        rows = [row for row in csv.DictReader(f) if row["case"] == "all problems"]
    limits = [float(row["separation"]) for row in rows]
    for key, color, style, label, x, y in (
        ("late", "#B85C00", "-o", "2055-69 only", 0.63, 29),
        ("two_early", "#00795A", "--s", "+ 2031 and 2049", 0.66, 17.5),
        ("yearly", "#222222", ":^", "every year", 0.77, 1.6),
    ):
        axes[2].plot(limits, [float(row[key]) for row in rows], style, color=color, ms=3, lw=1.4)
        axes[2].text(x, y, label, color=color, fontsize=7, ha="right" if key == "late" else "left")
    axes[2].set_ylim(0, 42)
    axes[2].set_xlabel("Closest usable separation (arcsec)")
    axes[2].set_ylabel("Error, stars A to E (%)")
    for axis, text in zip(axes, "abc"):
        letter(axis, text)
    figure.savefig(FOLDER / "fig2_schedule.png", bbox_inches="tight")
    return figure


if __name__ == "__main__":
    FOLDER.mkdir(exist_ok=True)
    figure_passes()
    figure_schedule()
