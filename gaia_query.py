import csv
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
import numpy as np
from predict_passes import BH3_DEC, BH3_PARALLAX, BH3_PMDEC, BH3_PMRA, BH3_RA, EPOCH, LENS_CONSTANT, LENS_MASS

ARCHIVE = "https://gea.esac.esa.int/tap-server/tap/sync?"
COLUMNS = (
    "source_id, ra, ra_error, dec, dec_error, parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error, "
    "phot_g_mean_mag, bp_rp, ruwe, visibility_periods_used"
)
QUERY = f"""
SELECT {COLUMNS} FROM gaiadr4.gaia_source
WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', 294.82785022, 14.93091911, 20.0 / 3600))
ORDER BY phot_g_mean_mag
"""
FIELD = Path("data/gaia_field.csv")
WIDE_QUERY = """
SELECT source_id, ra, dec, parallax, parallax_error, pmra, pmra_error, pmdec, pmdec_error, phot_g_mean_mag, bp_rp, ruwe
FROM gaiadr4.gaia_source
WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', 294.82785022, 14.93091911, 0.05))
AND pmra IS NOT NULL AND ruwe < 1.4
"""
WIDE_FIELD = Path("data/gaia_wide_field.csv")


def download(query, path):
    if not path.exists():
        options = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}
        path.write_text(urlopen(ARCHIVE + urlencode(options), timeout=120).read().decode())


def main():
    download(QUERY, FIELD)
    download(WIDE_QUERY, WIDE_FIELD)
    with open(FIELD) as f:
        sources = list(csv.DictReader(f))
    print(len(sources), "sources within 20 arcsec,", sum(bool(s["pmra"]) for s in sources), "with a measured motion")
    print("closest approach within 4 arcsec before 2075; largest possible shift for a very distant star")
    for source in sources:
        if source["source_id"] == "4318465066420528000":
            continue
        x = (float(source["ra"]) - BH3_RA) * np.cos(np.radians(BH3_DEC)) * 3600
        y = (float(source["dec"]) - BH3_DEC) * 3600
        vx, vy = [float(source[k] or typical) / 1000 for k, typical in (("pmra", -2.7), ("pmdec", -5.3))]
        vx, vy = vx - BH3_PMRA[0] / 1000, vy - BH3_PMDEC[0] / 1000
        time = -(x * vx + y * vy) / (vx**2 + vy**2)
        separation = np.hypot(x + vx * time, y + vy * time)
        if separation < 4 and 2026 < EPOCH + time < 2075:
            most = LENS_CONSTANT * LENS_MASS[0] * BH3_PARALLAX[0] / separation
            motion = "measured motion" if source["pmra"] else "no measured motion"
            print(source["source_id"], f"G {float(source['phot_g_mean_mag']):.2f}  {EPOCH + time:.1f}  {separation:.2f} arcsec  {most:.0f} uas  {motion}, {source['visibility_periods_used']} periods")


if __name__ == "__main__":
    main()
