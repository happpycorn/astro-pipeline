"""Pixels of an exposure or a difference image that must not be used."""

import cv2
import numpy as np

from Toolkit.repair import grow
from telescopes.ztf import settings
from telescopes.ztf.subtract import blur, spread

# Values of the MASK plane in the output.
OUTSIDE, SATURATED, BAD, OUTLIER, TRAIL, FILLED = 1, 2, 4, 8, 16, 32
MEANING = {
    OUTSIDE: "outside the chip or the reference",
    SATURATED: "saturated star or its bleeding column",
    BAD: "bad pixel in the ZTF mask",
    OUTLIER: "leftover of a star, cosmic ray, other source",
    TRAIL: "satellite or aircraft",
    FILLED: "value from another exposure of the night",
}


def bits(mask, which):
    out = np.zeros(mask.shape, bool)
    for bit in which:
        out |= (mask.astype("i4") >> bit) & 1 > 0
    return out


def saturated(a, limit):
    """Saturated pixels, grown with the size of the blot. Worse wings are found by `outliers`."""
    hot = np.isfinite(a) & (a > limit)
    n, label, stats, _ = cv2.connectedComponentsWithStats(hot.astype("uint8"), connectivity=8)
    out = np.zeros(a.shape, bool)
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        reach = int(min(3 + 0.3 * np.sqrt(area), 40))
        s = np.s_[max(0, y - reach) : y + h + reach, max(0, x - reach) : x + w + reach]
        out[s] |= grow(label[s] == k, reach)
    return out


def smooth(a, ok, s):
    """Gaussian mean of the good pixels, and how much of the kernel they filled."""
    near = blur(ok, s)
    return blur(np.where(ok, a, 0), s) / np.maximum(near, 1e-3), near


def outliers(d, ok, sigma, core, reach):
    """Leftovers sharper than the object, bright or dark, outside `reach` pixels of the core.

    sigma: expected noise per pixel, a map. Coma and tail are smooth on the 3 pixel scale used
    here and stay. A wide dark patch cannot be the object, so those are found as well. They
    come from ghosts and moving sources in the reference.
    """
    found = np.zeros(d.shape, bool)
    y, x = np.ogrid[: d.shape[0], : d.shape[1]]
    far = np.hypot(y - core[0], x - core[1]) > reach
    good = ok.copy()
    for _ in range(3):
        wide, _ = smooth(d, good, 3.0)
        fine, _ = smooth(d - wide, good, 1.0)
        limit = settings.OUTLIER_SIGMA * sigma * spread((fine / sigma)[good]) + 0.1 * np.abs(wide)
        new = good & far & (np.abs(fine) > limit)
        if not new.any():
            break
        found |= grow(new, 3) & far
        good = ok & ~found
    broad, near = smooth(d, good, 5.0)
    dark = good & far & (near > 0.3)
    base, noise = np.median(broad[good]), spread(broad[good])
    seed = dark & (broad - base < -settings.OUTLIER_SIGMA * noise)
    if seed.any():
        label = cv2.connectedComponents((dark & (broad - base < -2 * noise)).astype("uint8"))[1]
        hole = np.isin(label, np.setdiff1d(np.unique(label[seed]), [0]))
        found |= grow(hole, 6) & far
    return found


def halos(d, ok, hot, core, reach):
    """Wide light that is not the object: halos of saturated stars and small ghosts.

    Halos are followed down to twice the noise. One that joins the object is cut off where it
    falls below five times the noise, so that a star beside the core does not take the object
    with it. Other patches go only if they are small, since a large one may be a part of the
    tail behind a masked column.
    """
    broad, near = smooth(d, ok, 5.0)
    use = ok & (near > 0.3)
    if not use.any():
        return np.zeros(d.shape, bool)
    value = (broad - np.median(broad[use])) / max(spread(broad[use]), 1e-9)
    y, x = np.ogrid[: d.shape[0], : d.shape[1]]
    middle = np.hypot(y - core[0], x - core[1]) < reach
    touch = grow(hot, 5)
    out = np.zeros(d.shape, bool)
    for limit in (2, 5):
        part = (use & (value > limit) & ~out).astype("uint8")
        label, stats = cv2.connectedComponentsWithStats(part)[1:3]
        bright = np.unique(label[touch & use & (value > 5)])
        if limit == 2:
            small = np.flatnonzero(stats[:, 4] < settings.GHOST_PIXELS)
            peaks = np.unique(label[use & (value > 6)])
            bright = np.union1d(bright, np.intersect1d(small, peaks))
        own = np.unique(label[middle])
        out |= np.isin(label, np.setdiff1d(bright, np.append(own, 0)))
    return grow(out, 5) & ~middle if out.any() else out


def stray(d, ok, body):
    """Wide light outside the finished area of the object: glowing strips, halos, reflections.

    The object is followed to a lower level than this one, so its tail is not touched unless
    a wide gap separates it.
    """
    broad, near = smooth(d, ok, 5.0)
    use = ok & ~body & (near > 0.3)
    if use.sum() < 500:
        return np.zeros(d.shape, bool)
    value = (broad - np.median(broad[use])) / max(spread(broad[use]), 1e-9)
    label = cv2.connectedComponents((use & (value > 2)).astype("uint8"))[1]
    bright = np.setdiff1d(np.unique(label[use & (value > 6)]), [0])
    return grow(np.isin(label, bright), 5) & ~body


POINTS = 25.0  # Pixels. A line that misses the core by less than this points at it.
SPANS = ((0, 4), (0, 2), (1, 3), (2, 4))  # Quarters of the image that a line may cover.


def _line(z, m, norm):
    """Strongest straight line in a map of significance `z` with weights `m`."""
    side = int(np.ceil(np.hypot(*z.shape))) // 4 * 4 + 4
    step, best = side // 4, (0.0,)
    for angle in np.arange(0, 90, 0.5):
        turn = cv2.getRotationMatrix2D((z.shape[1] / 2, z.shape[0] / 2), angle, 1)
        turn[:, 2] += side / 2 - z.shape[1] / 2, side / 2 - z.shape[0] / 2
        both = [cv2.warpAffine(q, turn, (side, side)) for q in (z, m)]
        for flip in (False, True):  # Columns and rows, so a quarter turn is enough.
            total, count = (
                np.stack([q[i:j].sum(0) for i, j in SPANS])
                for q in ((v.T if flip else v).reshape(4, step, side).sum(1) for v in both)
            )
            for n, noise in norm.items():
                s, c = (
                    cv2.blur(q, (n, 1), borderType=cv2.BORDER_CONSTANT) * n for q in (total, count)
                )
                value = np.where(c > 40 * n, s / np.sqrt(np.maximum(c, 1)), 0) / noise
                k = int(value.argmax())
                if value.flat[k] <= best[0]:
                    continue
                span, column = divmod(k, side)
                i, j = SPANS[span]
                ends = np.array([[column, i * step], [column, j * step]], float)
                ends = np.c_[ends[:, ::-1] if flip else ends, [1, 1]]
                ends = ends @ cv2.invertAffineTransform(turn).T
                best = (float(value.flat[k]), angle + 90 * flip, n, j - i == 4, ends)
    return best


def strength(a):
    """Mean of a sample and its significance. A sample of a few pixels tells nothing."""
    return (float(a.mean()), float(a.mean() * np.sqrt(a.size))) if a.size > 100 else (0.0, 0.0)


def trails(d, ok, sigma, core, body, near, widths=(2, 4, 7)):
    """Straight lines across the image. Returns the mask and a list of the lines.

    The image is turned in half-degree steps and summed along columns, over its length and
    over halves of it. The first `near` pixels around the core are left out, and a line found
    beside them is masked across them. body: the area of the object. A line there may be its
    tail. If it points at the core it is masked only if it goes on beyond with a similar
    strength, otherwise only if it is sharp, such as a detector column, or is also seen
    outside the object. A line that is kept is reported. Where the object is much brighter
    than the line, nothing is masked: the line cannot be seen there, and a cut through the
    core would be worse.

    widths: bins of 2 pixels, or of 4 in a large cutout.
    """
    b = 2 if max(d.shape) < 1000 else 4
    h, w = (n // b * b for n in d.shape)
    wide, _ = smooth(d, ok, 10.0)
    glow, _ = smooth(d, ok, 4.0)
    rest = (d - wide) / sigma
    yy, xx = np.mgrid[: d.shape[0], : d.shape[1]]
    use = ok & (np.hypot(yy - core[0], xx - core[1]) > near)

    def half(a):
        return a[:h, :w].reshape(h // b, b, w // b, b).mean((1, 3)).astype("f4")

    z, m = half(np.where(use, np.clip(rest, -3, 4), 0)) * b, half(use)
    # Leftover structure is correlated, so the noise of a long sum is measured, not assumed.
    norm = {}
    for n in widths:
        s, c = (cv2.boxFilter(q, -1, (n, 48), normalize=False)[::24, ::24] for q in (z, m))
        full = c > 0.6 * n * 48
        noise = spread(s[full] / np.sqrt(c[full])) if full.sum() > 30 else 1.0
        norm[n] = max(noise, 0.7)
    out, lines = np.zeros(d.shape, bool), []
    for _ in range(8):
        value, *line = _line(z, m, norm)
        if value < settings.TRACK_SIGMA:
            break
        angle, n, whole, ends = line
        (x0, y0), (x1, y1) = ends * b
        length = np.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / length, (y1 - y0) / length
        across = np.abs((xx - x0) * uy - (yy - y0) * ux)
        along = (xx - x0) * ux + (yy - y0) * uy
        hit = across <= n * b / 2 + 3
        if not whole:
            hit &= (along > -20) & (along < length + 20)
        miss = float(abs((core[1] - x0) * uy - (core[0] - y0) * ux))
        close = use & (across < n * b / 2 + 1) & hit
        if not close.any():
            break
        tail = body[close].mean() > 0.15
        if tail and miss < POINTS:
            at = (core[1] - x0) * ux + (core[0] - y0) * uy
            sides = [strength(rest[close & ((along - at) * sign > 0)]) for sign in (-1, 1)]
            low, high = min(sides), max(sides)
            tail = low[0] < 0.4 * high[0] or low[1] < 3
        elif tail:
            beside = use & (across > n * b / 2 + 4) & (across < n * b / 2 + 10)
            sharp = rest[beside].mean() < 0.3 * rest[close].mean() if beside.any() else False
            tail = strength(rest[close & ~body])[1] < 4 and not sharp
        lines.append({"sigma": value, "angle": float(angle), "miss": miss, "tail": bool(tail)})
        if not tail:
            peak = 2 * strength(rest[close])[0] * sigma
            out |= hit & (glow < 5 * peak)
        small = half(hit) > 0
        z[small], m[small] = 0, 0
    return out, lines


def ripple(d, ok, sigma, s=6.0):
    """Unevenness on a scale of `s` pixels over that of pure noise. 1 is perfect."""
    a, near = smooth(d, ok, s)
    use = near > 0.7
    if use.sum() < 500:
        return np.nan
    return spread(a[use][::7]) / (sigma / (2 * np.sqrt(np.pi) * s))
