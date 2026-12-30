"""Where a Solar System object is, how bright and how fast, from JPL Horizons.

    track = horizons("C/2017 K2", "2018-03-10", "2022-06-10", cache=folder / "k2.txt")
    ra, dec = track.radec(jd)

Times are Julian dates in UT and positions are astrometric ICRS degrees seen from the
observatory. The cache holds the answer of Horizons itself behind one line with the request,
so a picture can be rebuilt offline and a changed request is noticed.

The default step is 3 hours because of the parallax of the observatory. It swings a comet at
2 au by 4 arcsec to each side every day, and a step of 12 hours cannot follow that.
"""

import json
import re
from pathlib import Path

import numpy as np
from astropy.coordinates import get_sun
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.interpolate import CubicSpline

URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
PALOMAR = "675"
# Astrometric RA and Dec, magnitudes, distance to the Sun, distance to us, tail directions.
QUANTITIES = "1,9,19,20,27"
# Names in the table without their underscores, whose number follows the precision asked for.
COLUMNS = {
    "ra": ("R.A.(ICRF)", "R.A.(ICRF/J2000.0)"),
    "dec": ("DEC(ICRF)", "DEC(ICRF/J2000.0)"),
    "mag": ("T-mag", "APmag"),
    "sun": ("r",),
    "earth": ("delta",),
    "trail": ("PsAMV",),
}


def command(name, before=None):
    """The Horizons search for a small body, from a designation, number or name.

    Horizons keeps one orbit per apparition of a periodic comet. CAP picks the latest, or
    the last one before the year `before`, and NOFRAG leaves its fragments out. Text with a
    semicolon is passed on unchanged.
    """
    if ";" in name:
        return name
    if re.match(r"^(\d+[PDI]|[PCDXAI]/)", name):
        name = re.sub(r"^(\d+[PDI])/.*", r"\1", name)
        return f"DES={name};CAP{f'<{before}' if before else ''};NOFRAG"
    if re.match(r"^\d{4} [A-Z]{2}\d*$", name):
        return f"DES={name};"
    return f"{name};"


def request(name, start, stop, step="3 h", site=PALOMAR, before=None):
    """Parameters of the query. They hold nothing about who asks."""
    values = {
        "COMMAND": command(name, before),
        "EPHEM_TYPE": "OBSERVER",
        "CENTER": f"{site}@399",
        "START_TIME": str(start),
        "STOP_TIME": str(stop),
        "STEP_SIZE": step,
        "QUANTITIES": QUANTITIES,
        "CAL_FORMAT": "JD",
        "ANG_FORMAT": "DEG",
        "EXTRA_PREC": "YES",
        "CSV_FORMAT": "YES",
    }
    return {"format": "text", **{k: f"'{v}'" for k, v in values.items()}}


def horizons(name, start, stop, step="3 h", site=PALOMAR, before=None, cache=None, refresh=False):
    """The Track of a small body, from `cache` if it holds the same request."""
    ask = request(name, start, stop, step, site, before)
    first = "# " + json.dumps(ask, sort_keys=True)
    cache = Path(cache) if cache else None
    if cache and cache.exists() and not refresh:
        text = cache.read_text()
        if text.partition("\n")[0] != first:
            raise ValueError(f"{cache} answers another request. Use refresh=True or another file")
        return parse(text)
    import requests

    answer = requests.get(URL, params=ask, timeout=120)
    answer.raise_for_status()
    track = parse(answer.text)  # an answer without a table never reaches the cache
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(f"{first}\n{answer.text}")
    return track


def number(text):
    try:
        return float(text)
    except ValueError:
        return np.nan


def parse(text):
    """The Track in a comma separated Horizons answer, with calendar dates or Julian ones."""
    if "$$SOE" not in text:
        raise ValueError("Horizons sent no table:\n" + text[-1500:])
    head, _, rest = text.partition("$$SOE")
    names = [n.strip().replace("_", "") for n in head.strip().splitlines()[-2].split(",")]
    rows = [r.split(",") for r in rest.partition("$$EOE")[0].strip().splitlines()]
    dates = [r[0].strip() for r in rows]
    if "JD" in names[0]:
        jd = np.array(dates, float)
    else:
        month = dict(zip("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), range(1, 13)))
        iso = [re.sub(r"-(\w{3})-", lambda m: f"-{month[m[1]]:02d}-", d) for d in dates]
        jd = Time(iso, scale="utc").jd
    values = {}
    for key, options in COLUMNS.items():
        for k in (names.index(o) for o in options if o in names):
            values[key] = np.array([number(r[k]) for r in rows])
    if not {"ra", "dec"} <= set(values):
        raise ValueError(f"No positions among the columns {names}")
    return Track(jd, **values)


def unit(ra, dec):
    a, d = np.deg2rad(ra), np.deg2rad(dec)
    return np.stack([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], -1)


def angles(v):
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    ra = np.rad2deg(np.arctan2(v[..., 1], v[..., 0])) % 360
    return ra, np.rad2deg(np.arcsin(np.clip(v[..., 2], -1, 1)))


def axes(v):
    """Unit vectors to the east and to the north at the unit vectors v."""
    east = np.stack([-v[..., 1], v[..., 0], np.zeros_like(v[..., 0])], -1)
    east /= np.linalg.norm(east, axis=-1, keepdims=True)
    return east, np.cross(v, east)


def direction(v, towards):
    """Position angle in degrees, north through east, of the vector `towards` seen at v."""
    east, north = axes(v)
    return np.rad2deg(np.arctan2((towards * east).sum(-1), (towards * north).sum(-1))) % 360


class Track:
    """Positions between the samples of an ephemeris. Every method takes one time or an array.

    Unit vectors are interpolated, so RA 360 to 0 and the poles need no care. Times outside
    the samples are an error.
    """

    def __init__(self, jd, ra, dec, mag=None, **more):
        self.jd = np.asarray(jd, float)
        self._path = CubicSpline(self.jd, unit(ra, dec))
        more = {"mag": mag, **more}
        self._more = {k: np.asarray(v, float) for k, v in more.items() if v is not None}

    def _inside(self, jd):
        jd = np.asarray(jd, float)
        if jd.size and not (self.jd[0] <= jd.min() and jd.max() <= self.jd[-1]):
            raise ValueError(f"The ephemeris covers JD {self.jd[0]} to {self.jd[-1]} only")
        return jd

    def radec(self, jd):
        return angles(self._path(self._inside(jd)))

    def value(self, name, jd):
        """`mag`, or the distances `sun` and `earth` in au."""
        jd = self._inside(jd)
        if name not in self._more:
            raise ValueError(f"The ephemeris has no {name}")
        v = self._more[name]
        ok = np.isfinite(v)
        if not ok.any():
            raise ValueError(f"The ephemeris has no {name}")
        return np.interp(jd, self.jd[ok], v[ok])

    def mag(self, jd):
        """Total magnitude as predicted by Horizons."""
        return self.value("mag", jd)

    def motion(self, jd):
        """Rate on the sky in arcsec per hour and its position angle."""
        jd = self._inside(jd)
        p, step = self._path(jd), self._path(jd, 1)
        size = np.linalg.norm(p, axis=-1, keepdims=True)
        v = p / size
        step = (step - (step * v).sum(-1, keepdims=True) * v) / size
        return np.rad2deg(np.linalg.norm(step, axis=-1)) * 3600 / 24, direction(v, step)

    def antisolar(self, jd):
        """Position angle away from the Sun, where the gas tail points."""
        jd = self._inside(jd)
        v = unit(*self.radec(jd))
        sun = get_sun(Time(jd, format="jd"))
        return (direction(v, unit(sun.ra.deg, sun.dec.deg)) + 180) % 360

    def trail(self, jd):
        """Position angle opposite to the orbital motion, near which old dust lies."""
        jd = self._inside(jd)
        if "trail" not in self._more:
            raise ValueError("The ephemeris has no trail")
        a = np.deg2rad(self._more["trail"])
        y, x = (np.interp(jd, self.jd, f(a)) for f in (np.sin, np.cos))
        return np.rad2deg(np.arctan2(y, x)) % 360

    def times(self, start, stop, step=0.5):
        """Julian dates from start to stop, both given as a Julian date or as text."""
        a, b = (Time(t).jd if isinstance(t, str) else float(t) for t in (start, stop))
        return np.linspace(a, b, max(int(np.ceil((b - a) / step)), 1) + 1)


def header(ra, dec, scale, shape):
    """Stereographic north-up header, `scale` in arcsec per pixel at the frame centre."""
    h = fits.Header()
    h["NAXIS"], h["NAXIS1"], h["NAXIS2"] = 2, int(shape[1]), int(shape[0])
    h["CTYPE1"], h["CTYPE2"] = "RA---STG", "DEC--STG"
    h["CRVAL1"], h["CRVAL2"] = float(ra), float(dec)
    h["CRPIX1"], h["CRPIX2"] = shape[1] / 2 + 0.5, shape[0] / 2 + 0.5
    h["CDELT1"], h["CDELT2"] = -scale / 3600, scale / 3600
    h["CUNIT1"], h["CUNIT2"], h["RADESYS"] = "deg", "deg", "ICRS"
    return h


def frame(ra, dec, scale, margin, aspect=None, right=0.5, top=0.5):
    """Header of a frame around a path, with the projection centred on the frame.

    scale: arcsec per pixel. margin: least room around the path in degrees. aspect: width
    over height. The side that is too short for it grows, and `right` and `top` are the
    shares of all the free room, margins included, on those sides. Distortion grows with the
    distance from the projection centre, so that point is moved until it is the middle.
    """
    n = scale / 3600
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    c = angles(unit(ra, dec).mean(0))
    for _ in range(50):
        w = WCS(header(*c, scale, (2, 2)))
        x, y = (v * n for v in w.all_world2pix(ra, dec, 0))
        wide, high = np.ptp(x) + 2 * margin, np.ptp(y) + 2 * margin
        if aspect:
            wide, high = max(wide, high * aspect), max(high, wide / aspect)
        r = np.clip(right * (wide - np.ptp(x)), margin, wide - np.ptp(x) - margin)
        t = np.clip(top * (high - np.ptp(y)), margin, high - np.ptp(y) - margin)
        middle = (x.max() + r - wide / 2) / n, (y.max() + t - high / 2) / n
        c = [float(v) for v in w.all_pix2world(*middle, 0)]
        if np.hypot(middle[0] - 0.5, middle[1] - 0.5) < 1e-3:
            break
    return header(*c, scale, (round(high / n), round(wide / n)))
