import numpy as np
import forecast_mass
from campaigns import ACCELERATIONS, DEFAULT_BINARIES, LATE, build_problem, candidate_star, component_weights, fit_components, gaia_stars
from predict_passes import LENS_MASS
from forecast_mass import visits

EARLY_YEARS = np.arange(2031, 2055)


class Search:
    def __init__(self, use_candidate, drift=25, offset=100, change=2050, tracks=9, seed=1):
        self.rng = np.random.default_rng(seed)
        self.problem = {"drift": drift, "offset": offset}
        self.change = change
        self.stars = gaia_stars(self.rng)
        self.candidates = []
        if use_candidate:
            self.candidates = [(*candidate_star(self.rng), None) for _ in range(tracks)]
        full = visits(2031, 2069)
        self.chances = {
            id(s): component_weights(s[0], full, self.rng, DEFAULT_BINARIES) for s in [*self.stars, *self.candidates]
        }

    def information(self, star, times):
        design, noise, curves, _ = build_problem(*star[:2], times, star[2], **self.problem)
        chances = self.chances[id(star)]
        parts = fit_components(design, noise, curves, ACCELERATIONS)
        return sum(c / p["variance"] for c, p in zip(chances / chances.sum(), parts))

    def error(self, times):
        forecast_mass.NEW_INSTRUMENT_YEAR = self.change
        times = np.sort(times)
        base = sum(self.information(s, times) for s in self.stars)
        if self.candidates:
            extra = [self.information(s, times) for s in self.candidates]
            return np.median(100 / LENS_MASS[0] / np.sqrt(base + np.array(extra)))
        return 100 / LENS_MASS[0] / np.sqrt(base)

    def best_pair(self):
        table = np.full((len(EARLY_YEARS), len(EARLY_YEARS)), np.nan)
        for i, first in enumerate(EARLY_YEARS):
            for j in range(i, len(EARLY_YEARS)):
                second = EARLY_YEARS[j]
                pair = [first + 0.32, first + 0.78] if i == j else [first + 0.78, second + 0.78]
                table[i, j] = self.error(np.concatenate([pair, LATE]))
        return table

    def grow(self, times, count, slots):
        times = list(times)
        history = []
        for _ in range(count):
            free = [s for s in slots if s not in times]
            errors = [self.error(np.array([*times, s])) for s in free]
            times.append(free[int(np.argmin(errors))])
            history.append((times[-1], min(errors)))
        return history


def describe(table):
    i, j = np.unravel_index(np.nanargmin(table), table.shape)
    return f"best {EARLY_YEARS[i]} and {EARLY_YEARS[j]}: {table[i, j]:.1f}"


def main():
    slots = np.concatenate([EARLY_YEARS + 0.32, EARLY_YEARS + 0.78])
    for use_candidate in (False, True):
        print("\nwith the candidate" if use_candidate else "\nstars A to D")
        search = Search(use_candidate)
        table = search.best_pair()
        np.savetxt(f"data/pairs_{'with' if use_candidate else 'without'}_candidate.csv", table, delimiter=",", fmt="%.3f")
        print("30 late visits only:", round(search.error(LATE), 1), " both in 2031:", round(table[0, 0], 1), describe(table), flush=True)
        steps = search.grow(LATE, 10, slots)
        print("best extra visits, one at a time:", [(round(float(t), 1), round(e, 1)) for t, e in steps], flush=True)
        spread = np.linspace(2031.78, 2069.78, 32)
        print("32 visits spread evenly 2031-69:", round(search.error(np.floor(spread) + 0.78), 1), flush=True)
    print("\nother assumptions, stars A to D: late only, both 2031, best pair")
    for drift, offset, change in ((0, 0, 2050), (25, 100, 2040), (25, 100, 2060), (25, 0, 2050), (0, 100, 2050), (50, 100, 2050), (25, 200, 2050)):
        search = Search(False, drift, offset, change)
        table = search.best_pair()
        print(f"drift {drift} offset {offset} new camera {change}:", round(search.error(LATE), 1), round(table[0, 0], 1), describe(table), flush=True)


if __name__ == "__main__":
    main()
