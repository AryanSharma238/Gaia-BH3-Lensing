import csv
from urllib.parse import quote
from urllib.request import urlopen
import numpy as np

TWO_MASS = "https://irsa.ipac.caltech.edu/TAP/sync?FORMAT=csv&QUERY="
UKIDSS = "http://tap.roe.ac.uk/wsa/sync?REQUEST=doQuery&LANG=ADQL&FORMAT=csv&QUERY="
BRIGHT = (
    "select ra,dec from fp_psc where contains(point('ICRS',ra,dec),circle('ICRS',294.82785,14.93092,1.6))=1 "
    "and k_m between 8.8 and 9.35 and j_m-k_m between 0.4 and 1.2"
)
RINGS = [(2, 4), (4, 6), (6, 7), (7, 9), (9, 12), (12, 20), (20, 30)]
FIELDS = 45


def read(url):
    return list(csv.DictReader(urlopen(url, timeout=90).read().decode().splitlines()))


def faint_distances(ra, dec):
    size = 30 / 3600
    wide = size / np.cos(np.radians(dec))
    query = (
        "SELECT ra,dec,jAperMag3,hAperMag3,k_1AperMag3,mergedClass,priOrSec,frameSetID FROM UKIDSSDR11PLUS.gpsSource "
        f"WHERE ra BETWEEN {ra - wide} AND {ra + wide} AND dec BETWEEN {dec - size} AND {dec + size}"
    )
    rows = read(UKIDSS + quote(query))
    if len(rows) < 10:
        return None
    found = []
    for row in rows:
        primary = row["priOrSec"] == "0" or row["priOrSec"] == row["frameSetID"]
        j, h, k = [float(row[name]) for name in ("jAperMag3", "hAperMag3", "k_1AperMag3")]
        if primary and j > 0 and h > 0 and 17 < k < 18.7:
            east = (float(row["ra"]) - ra) * np.cos(np.radians(dec))
            found.append((np.hypot(east, float(row["dec"]) - dec) * 3600, int(float(row["mergedClass"])) == 1))
    return found


def main():
    stars = read(TWO_MASS + quote(BRIGHT))
    order = np.random.default_rng(1).permutation(len(stars))
    distances, used = [], 0
    for i in order:
        found = faint_distances(float(stars[i]["ra"]), float(stars[i]["dec"]))
        if found is not None:
            distances += found
            used += 1
        if used == FIELDS:
            break
    distances, extended = np.array(distances).T
    print("faint J, H and K detections around", used, "bright stars, per 1000 square arcsec")
    for inner, outer in RINGS:
        chosen = (distances > inner) & (distances < outer)
        count = chosen.sum()
        area = np.pi * (outer**2 - inner**2) * used
        print(f"{inner}-{outer} arcsec: {1000 * count / area:.1f} +- {1000 * np.sqrt(count) / area:.1f}  ({count}), {100 * extended[chosen].mean() if count else 0:.0f}% classed as extended")


if __name__ == "__main__":
    main()
