"""Fill the masked pixels of one exposure from others of the same night.

The images are centred on the core, so a star that hides a part of the coma in one exposure
lies elsewhere in the next, or is at least measured again. Only real pixels are used. They
are scaled to the brightness of the first exposure, which removes the color of the object,
and are marked with masks.FILLED.
"""

from pathlib import Path

import numpy as np
from astropy.io import fits

from telescopes.ztf import masks
from telescopes.ztf.subtract import blur


def load(path):
    with fits.open(path) as f:
        return f["SCI"].data, f["WEIGHT"].data, f["MASK"].data, f["SCI"].header


def ratio(a, wa, b, wb, noise):
    """Brightness of a over b where both see the object well, or None."""
    use = (wa > 0.7) & (wb > 0.7)
    x = blur(np.where(use, np.nan_to_num(b), 0), 2) / np.maximum(blur(use, 2), 1e-3)
    y = blur(np.where(use, np.nan_to_num(a), 0), 2) / np.maximum(blur(use, 2), 1e-3)
    use &= x > 2 * noise
    if use.sum() < 30:
        return None
    found = float(np.sum(x[use] * y[use]) / np.sum(x[use] ** 2))
    return found if 0.2 < found < 5 else None


def fill(first, *others):
    """Each argument is (image, weight, mask, noise). Returns image, weight, mask, used ratios.

    The value is the weighted mean where the first exposure fades out, so no step appears.
    Where it has full weight it stays as it is.
    """
    image, weight, code, _ = first
    image, weight, code = image.copy(), weight.copy(), code.copy()
    if any(q[0].shape != image.shape for q in others):
        raise ValueError("The images of one night need the same size")
    ratios = []
    for other, there, _, noise in others:
        k = ratio(image, weight, other, there, noise)
        ratios.append(k)
        if k is None:
            continue
        extra = np.where(np.isfinite(other), there, 0) * (1 - weight)
        total = weight + extra
        use = extra > 0.02
        mean = np.nan_to_num(image) * weight + np.nan_to_num(other) * k * extra
        image[use] = (mean / np.maximum(total, 1e-6))[use]
        weight[use] = np.minimum(total, 1)[use]
        code[use] |= masks.FILLED
    return image, weight, code, ratios


def merge(paths, out):
    """Fill the best file of a night from the others, best first, and write it with a record."""
    parts = [load(p) for p in paths]
    parts.sort(key=lambda q: -q[3]["SCORE"])
    data = [(i, w, m, h["NOISE"]) for i, w, m, h in parts]
    image, weight, code, ratios = fill(*data)
    head = parts[0][3].copy()
    n = image.shape[0] // 2
    y, x = np.ogrid[-n : n + 1, -n : n + 1]
    area = np.hypot(y, x) * head["CDELT2"] * 3600 < max(head["CORERAD"], 30)
    before = head["COVER"]
    head["REFILL"] = round(float((code[area] & masks.FILLED > 0).mean()), 6)
    head["COVER"] = round(float(weight[area].mean()), 6)
    head["COVER0"] = (before, "COVER before the filling")
    for i, (part, k) in enumerate(zip(parts[1:], ratios), 1):
        head[f"FILL{i}"] = (part[3]["EXPOSURE"], "exposure used for filling")
        head[f"FRATIO{i}"] = (round(k, 5) if k else -1.0, "its scale, -1: not used")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with fits.open(paths[0]) as f:
        bits = f["MASK"].header.copy()
    part = out.with_suffix(".part")
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(image, head, "SCI"),
            fits.ImageHDU(weight, None, "WEIGHT"),
            fits.ImageHDU(code, bits, "MASK"),
        ]
    ).writeto(part, overwrite=True)
    part.replace(out)
    return dict(head)
