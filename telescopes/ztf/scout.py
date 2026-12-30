"""Search the ZTF exposures along the track of an object and keep those that contain it.

A track is any object with radec(jd) -> (ra, dec) in degrees and mag(jd), both vectorised.
"""

import importlib
import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from telescopes.ztf import settings
from telescopes.ztf.selection import inside

DAY = 86400.0


class TableTrack:
    """A track from a table with the columns jd, ra, dec and mag, for the command line.

    Straight lines between the rows. The parallax of the observatory moves an object by
    several arcsec within a day, so the table needs steps of 3 hours or less.
    """

    def __init__(self, jd, ra, dec, mag):
        order = np.argsort(jd)
        self.jd, ra, dec = (np.asarray(v, float)[order] for v in (jd, ra, dec))
        self.values = np.asarray(mag, float)[order]
        self.turn, self.dec = np.degrees(np.unwrap(np.radians(ra))), dec

    def _at(self, jd, values):
        jd = np.asarray(jd, float)
        if jd.size and (jd.min() < self.jd[0] or jd.max() > self.jd[-1]):
            raise ValueError("The track does not cover the requested dates")
        return np.interp(jd, self.jd, values)

    def radec(self, jd):
        return self._at(jd, self.turn) % 360, self._at(jd, self.dec)

    def mag(self, jd):
        return self._at(jd, self.values)


def load_track(spec):
    """A CSV file for TableTrack, or package.module:NAME of a track or of a function making one."""
    if not str(spec).endswith(".csv"):
        module, _, attribute = str(spec).partition(":")
        track = getattr(importlib.import_module(module), attribute)
        return track if hasattr(track, "radec") and not isinstance(track, type) else track()
    t = pd.read_csv(spec)
    return TableTrack(t["jd"], t["ra"], t["dec"], t["mag"])


def box(track, start, stop):
    """Centre and size in degrees of the region that the object crosses."""
    ra, dec = track.radec(np.linspace(start, stop, 21))
    ra = np.degrees(np.unwrap(np.radians(ra)))
    wide = np.ptp(ra) * np.cos(np.radians(np.mean(dec)))
    centre = ((ra.min() + ra.max()) / 2) % 360, (dec.min() + dec.max()) / 2
    return centre, (max(wide, 0.02), max(np.ptp(dec), 0.02))


def parse(text):
    """Metadata table of one answer, or None if it is not one.

    An empty answer has only the header. Box searches may put their own columns before pid.
    Some answers hold text in numeric columns, which becomes NaN here.
    """
    first = text.lstrip().split("\n", 1)[0].split(",")
    if "pid" not in [c.strip() for c in first]:
        return None
    t = pd.read_csv(io.StringIO(text))
    number = [c for c in t.columns if c != "filtercode"]
    t[number] = t[number].apply(pd.to_numeric, errors="coerce")
    return t


def query(track, start, stop, session, wait=settings.WAIT_SEC):
    """CSV text for one stretch of the track. Raises when IRSA keeps failing."""
    (ra, dec), (wide, high) = box(track, start, stop)
    params = {
        "POS": f"{ra:.4f},{dec:.4f}",
        "SIZE": f"{wide:.4f},{high:.4f}",
        "INTERSECT": "OVERLAPS",
        "WHERE": f"obsjd>={start} AND obsjd<{stop}",
        "ct": "csv",
        "COLUMNS": settings.COLUMNS,
    }
    error = None
    for attempt in range(settings.ATTEMPTS):
        if attempt:
            time.sleep(wait * attempt)
        try:
            answer = session.get(settings.SEARCH_URL, params=params, timeout=80)
        except requests.RequestException as problem:
            error = type(problem).__name__
            continue
        if answer.ok and parse(answer.text) is not None:
            return answer.text
        error = answer.status_code
    raise RuntimeError(f"IRSA search {start:.0f} to {stop:.0f} failed: {error}")


def contain(table, track):
    """Exposures with the object inside the quadrant, with its place at mid exposure."""
    t = table.dropna(subset=["obsjd", "exptime", "ra1", "dec1"]).drop_duplicates("pid").copy()
    middle = t["obsjd"].to_numpy() + t["exptime"].to_numpy() / 2 / DAY
    t["ra"], t["dec"] = track.radec(middle)
    t["mag"] = track.mag(middle)
    return t[inside(t)].sort_values("obsjd").reset_index(drop=True)


def scout(track, start, stop, cache=None, session=None, wait=settings.WAIT_SEC):
    """All ZTF exposures between two Julian dates that contain the object.

    cache: folder for the raw answers. A repeated search asks only for what is missing. All
    stretches are tried before a failure is raised, so nothing is lost silently.
    """
    session = session or requests.Session()
    edges = np.append(np.arange(start, stop, settings.SEARCH_DAYS), stop)
    if cache:
        cache = Path(cache)
        cache.mkdir(parents=True, exist_ok=True)

    def one(pair):
        saved = cache / f"{pair[0]:.2f}-{pair[1]:.2f}.csv" if cache else None
        if saved and saved.exists():
            return parse(saved.read_text())
        try:
            text = query(track, *pair, session, wait)
        except RuntimeError as problem:
            return problem
        if saved:
            part = saved.with_suffix(".part")
            part.write_text(text)
            part.replace(saved)
        return parse(text)

    with ThreadPoolExecutor(settings.CONNECTIONS) as pool:
        parts = list(pool.map(one, zip(edges[:-1], edges[1:])))
    failed = [str(p) for p in parts if isinstance(p, Exception)]
    if failed:
        raise RuntimeError("\n".join(failed))
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=[*settings.COLUMNS.split(","), "ra", "dec", "mag"])
    return contain(pd.concat(parts, ignore_index=True), track)
