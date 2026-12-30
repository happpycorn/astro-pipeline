"""Carry a linear map beyond the edge of its survey, with other surveys of the same light.

    inside = distance(ours)                       # pixels from the edge, 0 outside
    whole, report = extend(ours, [other], inside)

Everything happens on linear maps and before any tone step. Two parts that go through
different steps keep different blacks and grain, and no later correction hides that.
"""

import cv2
import numpy as np

from .color import smoothstep


def blur(a, s):
    return cv2.GaussianBlur(np.ascontiguousarray(a).astype("f4"), (0, 0), s)


def distance(ours):
    """Pixels from the edge of the finite part, 0 outside."""
    return cv2.distanceTransform(np.uint8(np.isfinite(ours)), cv2.DIST_L2, 5)


def structure(a, sigma):
    """What is finer than sigma pixels. For a survey that lost its broad light with the sky."""
    seen = np.isfinite(a).astype("f4")
    return a - blur(np.nan_to_num(a), sigma) / np.maximum(blur(seen, sigma), 1e-3)


def robust(columns, y, percent=False, rounds=10):
    """Least squares in which outliers count little. One factor per column.

    percent: dark places count as much as bright ones.
    """
    a = np.stack(columns, 1).astype("f8")
    if percent:
        level = np.maximum(y, 0.2 * np.median(np.abs(y)))
        a, y = a / level[:, None], y / level
    w = np.ones(len(y))
    for _ in range(rounds):
        p = np.linalg.lstsq(a * w[:, None], y * w, rcond=None)[0]
        e = np.abs(a @ p - y)
        w = 1 / np.sqrt(1 + (e / (2 * np.median(e) + 1e-9)) ** 2)
    return p


def extend(ours, others, inside, reach=600, feather=200, wide=100, shapes=False):
    """`ours` where it exists, elsewhere a linear fit of `others`, made where both exist.

    The fit uses the pixels 10 to `reach` from the edge. What is left of the smooth difference
    along the edge is added too and fades over `wide` pixels. The two maps pass into each other
    over `feather` pixels. shapes: the first of `others` holds only `structure`, for
    example because its survey removed the broad light. A dark cloud then takes a share of the light
    of the rest, never more than all of it.

    Returns the map and a dictionary with the factors, constant last, and the correlation in
    the overlap. A line fitted from another line is an estimate, not an observation.
    """
    ones = np.ones(ours.shape, "f4")
    ours = np.nan_to_num(ours)
    use = (inside > 10) & (inside < reach) & np.all([np.isfinite(o) for o in others], 0)
    terms = [np.nan_to_num(o) for o in others] + [ones]
    p = robust([blur(t, 4)[use][::9] for t in terms], blur(ours, 4)[use][::9], percent=shapes)
    fit = sum(k * t for k, t in zip(p.astype("f4"), terms))
    both = ((inside > 4) & (inside < feather)).astype("f4")
    miss = ours - fit
    limit = np.percentile(np.abs(miss[both > 0]), 95)  # a bright knot counts for itself only
    fit = fit + blur(np.clip(miss, -limit, limit) * both, wide) / (blur(both, wide) + 0.02)
    if shapes:
        part = p[0].astype("f4") * terms[0]
        broad = np.maximum(fit - part, 0.1)
        share = np.where(part < 0, np.exp(np.minimum(part, 0) / broad), 1 + part / broad)
        fit = broad * share
    w = smoothstep((inside - 4) / feather)
    r = np.corrcoef(blur(fit, 2)[use], blur(ours, 2)[use])[0, 1]
    whole = np.where(inside > 4, ours * w + fit * (1 - w), fit).astype("f4")
    return whole, {"factors": p.tolist(), "r": float(r)}
