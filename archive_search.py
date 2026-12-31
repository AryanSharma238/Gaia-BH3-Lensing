import csv
import json
import math
from collections import Counter
from datetime import datetime, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from predict_passes import BH3_DEC, BH3_RA

RADIUS_ARCSEC = 60
RADIUS = RADIUS_ARCSEC / 3600
CROWDED_FIELD = (266.4168, -29.0078)
KECK_TABLES = ["koa_nirc2", "koa_osiris", "koa_nirspec", "koa_nires", "koa_hires", "koa_esi"]


def fetch(url, data=None):
    with urlopen(Request(url, data=data), timeout=90) as response:
        return response.read().decode("utf-8", "replace")


def count_rows(text, column):
    return Counter(row[column] or "unnamed" for row in csv.DictReader(text.splitlines()))


def search_mast(ra, dec):
    request = {
        "service": "Mast.Caom.Cone",
        "params": {"ra": ra, "dec": dec, "radius": RADIUS},
        "format": "json",
        "pagesize": 5000,
        "page": 1,
    }
    url = "https://mast.stsci.edu/api/v0/invoke"
    reply = json.loads(fetch(url, urlencode({"request": json.dumps(request)}).encode()))
    if reply.get("status") != "COMPLETE":
        raise ValueError(reply.get("msg") or reply.get("status"))
    return url + " " + json.dumps(request), Counter(r["obs_collection"] for r in reply["data"])


def search_eso(ra, dec):
    width = RADIUS / math.cos(math.radians(dec))
    query = (
        "SELECT instrument, COUNT(*) AS n_frames FROM dbo.raw "
        f"WHERE ra BETWEEN {ra - width:.6f} AND {ra + width:.6f} "
        f"AND dec BETWEEN {dec - RADIUS:.6f} AND {dec + RADIUS:.6f} GROUP BY instrument"
    )
    options = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}
    url = "https://archive.eso.org/tap_obs/sync?" + urlencode(options)
    rows = csv.DictReader(fetch(url).splitlines())
    return url, Counter({row["instrument"]: int(row["n_frames"]) for row in rows})


def search_keck(ra, dec):
    found, urls = Counter(), []
    for table in KECK_TABLES:
        query = (
            f"select koaid from {table} where "
            f"contains(point('J2000', ra, dec), circle('J2000', {ra}, {dec}, {RADIUS:.6f})) = 1"
        )
        options = {"QUERY": query, "FORMAT": "csv", "MAXREC": 5000}
        url = "https://koa.ipac.caltech.edu/TAP/sync?" + urlencode(options)
        text = fetch(url)
        if not text.lower().startswith("koaid"):
            raise ValueError(f"{table}: {text[:80]!r}")
        total = len(text.strip().splitlines()) - 1
        if total:
            found[table] = total
        urls.append(url)
    return " ; ".join(urls), found


def search_gemini(ra, dec):
    url = f"https://archive.gemini.edu/jsonsummary/canonical/science/ra={ra}/dec={dec}/sr={RADIUS_ARCSEC}"
    return url, Counter(row["instrument"] for row in json.loads(fetch(url)))


SEARCHES = {
    "MAST": search_mast,
    "ESO": search_eso,
    "Keck": search_keck,
    "Gemini": search_gemini,
}


def main():
    fields = {"Gaia BH3": (BH3_RA, BH3_DEC), "Galactic Centre check": CROWDED_FIELD}
    rows = []
    for field, (ra, dec) in fields.items():
        for archive, search in SEARCHES.items():
            now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
            try:
                query, found = search(ra, dec)
                result = "; ".join(f"{k}: {v}" for k, v in found.most_common()) or "nothing found"
            except Exception as problem:
                query, result = "", f"search failed: {problem}"
            print(f"{field:22s} {archive:7s} {result[:150]}")
            rows.append([now, field, ra, dec, RADIUS_ARCSEC, archive, "all instruments, no filter or date limit", result, query])
    with open("data/archive_search.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["utc_time", "field", "ra", "dec", "radius_arcsec", "archive", "limits", "result", "query"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
