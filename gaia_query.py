from urllib.parse import urlencode
from urllib.request import urlopen

ARCHIVE = "https://gea.esac.esa.int/tap-server/tap/sync?"
QUERY = """
SELECT * FROM gaiadr4.gaia_source
WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', 294.82785022, 14.93091911, 20.0 / 3600))
ORDER BY phot_g_mean_mag
"""

if __name__ == "__main__":
    options = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": QUERY}
    text = urlopen(ARCHIVE + urlencode(options), timeout=120).read().decode()
    with open("data/gaia_field.csv", "w") as f:
        f.write(text)
    print(len(text.splitlines()) - 1, "sources within 20 arcsec")
