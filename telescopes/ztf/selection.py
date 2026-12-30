"""Which exposures contain the object, how far it is from the chip edge, and the best per night."""

import numpy as np

from telescopes.ztf import settings

CORNERS = (1, 2, 3, 4)


def offsets(table):
    """Quadrant corners relative to the object, arcmin east and north, shape (n, 4) each.

    `ra` and `dec` are the object at mid exposure, `ra1` to `dec4` the corners, in degrees.
    """
    scale = 60 * np.cos(np.radians(table["dec"].to_numpy()))[:, None]
    ra = np.stack([table[f"ra{k}"].to_numpy() for k in CORNERS], 1)
    dec = np.stack([table[f"dec{k}"].to_numpy() for k in CORNERS], 1)
    turn = (ra - table["ra"].to_numpy()[:, None] + 180) % 360 - 180
    return turn * scale, (dec - table["dec"].to_numpy()[:, None]) * 60


def inside(table):
    """True where the object lies within the quadrant. Counts crossings of a ray to the east."""
    x, y = offsets(table)
    u, v = np.roll(x, -1, 1), np.roll(y, -1, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        crossing = ((y > 0) != (v > 0)) & (x - (u - x) * y / (v - y) > 0)
    return crossing.sum(1) % 2 == 1


def room(table):
    """Distance from the object to the nearest quadrant edge, arcmin. For objects inside."""
    x, y = offsets(table)
    u, v = np.roll(x, -1, 1), np.roll(y, -1, 1)
    return np.min(np.abs(x * v - y * u) / np.hypot(u - x, v - y), axis=1)


def usable(table, filters=settings.FILTERS, min_maglimit=settings.MIN_MAGLIMIT):
    """Calibrated without a warning, deep enough and in a wanted filter.

    infobits == 0 does not promise a clean picture, so the cleaned image is scored again.
    """
    return (
        (table["infobits"] == 0)
        & (table["maglimit"] > min_maglimit)
        & table["filtercode"].isin(list(filters))
    ).to_numpy()


def per_exposure(value, table):
    """A number for all exposures, or a function of (jd, mag) for an object that grows."""
    if callable(value):
        value = value(table["obsjd"].to_numpy(), table["mag"].to_numpy())
    return np.broadcast_to(np.asarray(value, float), len(table)).copy()


def name(row):
    """File name of one exposure, also its identity: time, filter, field, chip, quadrant."""
    return (
        f"{int(row.filefracday)}-{row.filtercode}-{int(row.field):06d}"
        f"-c{int(row.ccdid):02d}-q{int(row.qid)}"
    )


def rank(
    table,
    need=settings.ROOM_ARCMIN,
    size=settings.CUTOUT_DEG,
    filters=settings.FILTERS,
    min_maglimit=settings.MIN_MAGLIMIT,
):
    """Usable exposures with room, need, size, score and name, best first within each night.

    need: free space in arcmin that the object wants. size: cutout width in degrees. Both may
    be functions of (jd, mag).
    """
    t = table[usable(table, filters, min_maglimit)].copy()
    t["room"] = room(t)
    t["need"] = per_exposure(need, t)
    t["size"] = per_exposure(size, t)
    short = np.clip(1 - t["room"] / t["need"], 0, 1)
    t["score"] = t["maglimit"] - settings.SEEING_COST * t["seeing"] - settings.ROOM_COST * short
    t["name"] = [name(row) for row in t.itertuples()]
    return t.sort_values(["nid", "score"], ascending=[True, False]).reset_index(drop=True)


def best(ranked, per_night=1):
    """The best exposures of each night and filter, in order of time.

    With per_night above 1 the spare exposures can replace one that a star or a trail ruined.
    """
    order = ranked.groupby(["nid", "filtercode"]).cumcount()
    return ranked[order < per_night].sort_values("obsjd").reset_index(drop=True)


def demote(ranked, scores):
    """Move exposures that failed to the end of their night, the least bad first.

    scores: {name: score of the cleaned image}. A night with nothing better keeps its best.
    """
    t = ranked.copy()
    found = t["name"].map(scores)
    t["score"] = np.where(found.notna(), found.fillna(0) - 100, t["score"])
    return t.sort_values(["nid", "score"], ascending=[True, False]).reset_index(drop=True)
