"""Remove what is left of the sky without touching the faint light of the object."""

import cv2
import numpy as np

from telescopes.ztf import settings
from telescopes.ztf.subtract import blur, spread


def blocks(d, ok, n):
    """Medians of n x n blocks with at least half of their pixels, else NaN."""
    h, w = (v // n * n for v in d.shape)
    a = np.where(ok, d, np.nan)[:h, :w].reshape(h // n, n, w // n, n).swapaxes(1, 2)
    a = a.reshape(h // n, w // n, n * n)
    many = np.isfinite(a).sum(2) >= n * n / 2
    out = np.full(many.shape, np.nan)
    if many.any():
        out[many] = np.nanmedian(a[many], axis=1)
    return out


def steady(design, value, r):
    """True if near and far blocks show the same slope. A tail or halo fades outwards, a sky
    gradient does not."""
    near = r < np.median(r)
    one, two, both = (
        np.linalg.lstsq(design[k], value[k], rcond=None)[0][1:]
        for k in (near, ~near, np.ones(len(r), bool))
    )
    return np.hypot(*(one - two)) < 0.35 * np.hypot(*both)


def level(d, ok, core, radius, order=1, n=settings.SKY_BLOCK):
    """Sky as a plane, and the blocks that belong to the object.

    The object is grown from its core on a smoothed map until nothing more is found, and
    widened, because light just below the threshold would lift the sky. A slope is used only
    if it is significant. Where a side of the core has no blocks, as at a chip edge, near and
    far blocks must also agree on it. If they do not, the record says `uncertain`.

    Returns the sky image, the object mask and a record.
    """
    a = blocks(d, ok, n)
    have = np.isfinite(a)
    y, x = np.mgrid[: a.shape[0], : a.shape[1]]
    cy, cx = (c / n - 0.5 for c in core)
    r = np.hypot(y - cy, x - cx) * n
    size = max(a.shape)
    u, v = (x - cx) / size, (y - cy) / size
    near = r < radius
    body = near.copy()
    record = {"order": 0, "blocks": 0, "error": np.nan}
    for _ in range(12):
        use = have & ~body
        if use.sum() < 40:  # The object fills the frame. Take the farthest quarter.
            use = have & (r > np.quantile(r[have], 0.75))
            record["crowded"] = True
        sides = np.histogram(np.arctan2(v[use], u[use]), bins=4, range=(-np.pi, np.pi))[0]
        one_sided, full = sides.min() <= 0.08 * use.sum(), order == 1
        record["uncertain"] = False
        design = np.stack([np.ones(use.sum()), u[use], v[use]], 1)[:, : 3 if full else 1]
        value, keep = a[use], np.ones(use.sum(), bool)
        for _ in range(5):
            found = np.linalg.lstsq(design[keep], value[keep], rcond=None)[0]
            rest = value - design @ found
            noise = spread(rest[keep])
            keep = np.abs(rest - np.median(rest[keep])) < 3 * max(noise, 1e-9)
        cover = np.linalg.inv(design[keep].T @ design[keep]) * noise**2
        if full:
            slope = found[1:] @ np.linalg.solve(cover[1:, 1:], found[1:])
            weak = slope < 25  # Under five sigma. Blocks are not quite independent.
            if not weak and one_sided:
                weak = not steady(design[keep], value[keep], r[use][keep])
                record["uncertain"] = bool(weak)
            if weak:
                found, full = np.array([np.median(value[keep])]), False
                cover = cover[:1, :1]
        p = np.zeros(3)
        p[: len(found)] = found
        record.update(
            order=int(full), blocks=int(keep.sum()), error=float(np.sqrt(cover[0, 0])), noise=noise
        )
        rest = np.where(have, a - (p[0] + p[1] * u + p[2] * v), 0)
        weight = blur(have, 1.5)
        soft = np.where(weight > 0.2, blur(rest, 1.5) / np.maximum(weight, 0.2), 0)
        faint = spread(soft[use])
        above = (soft > 2 * faint) | near
        label = cv2.connectedComponents(above.astype("uint8"), connectivity=8)[1]
        mine = np.isin(label, np.unique(label[near]))
        reach = 2 * int(np.clip(0.15 * np.sqrt(mine.sum() / np.pi), 2, 8)) + 1
        new = cv2.dilate(mine.astype("uint8"), np.ones((reach, reach), "uint8")) > 0
        new |= body
        if (new == body).all():
            break
        body = new
    yy, xx = np.ogrid[: d.shape[0], : d.shape[1]]
    uu, vv = ((xx + 0.5) / n - 0.5 - cx) / size, ((yy + 0.5) / n - 0.5 - cy) / size
    image = (p[0] + p[1] * uu + p[2] * vv).astype("f4")
    whole = cv2.resize(body.astype("uint8"), d.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    record["object_blocks"] = int((mine & have).sum())
    return image, whole, record
