"""Contact sheet: each exposure before and after cleaning, all with one stretch."""

from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from telescopes.ztf import settings
from telescopes.ztf.clean import read
from telescopes.ztf.subtract import blur, on_grid

RANGE = (-6.0, 60.0)  # Flux units per pixel shown from black to white.


def tone(a, low=RANGE[0], high=RANGE[1], knee=3.0):
    """The same asinh curve for every image, so that nights can be compared."""
    z = np.arcsinh(np.nan_to_num(a) / knee)
    lo, hi = np.arcsinh(low / knee), np.arcsinh(high / knee)
    return np.uint8(np.clip((z - lo) / (hi - lo), 0, 1) * 255 + 0.5)


def before(sci, grid, shape):
    """The exposure on the output grid with only a constant sky removed."""
    a, h, w = read(sci)
    a = on_grid(a, w, grid, shape) * 10 ** (0.4 * (settings.ZEROPOINT - h["MAGZP"]))
    return a - np.nanmedian(a) if np.isfinite(a).any() else a


def cell(a, width, soften=0.8):
    a = blur(np.nan_to_num(a), soften)[::-1]
    return cv2.resize(a, (width, width), interpolation=cv2.INTER_AREA)


def sheet(cleaned, originals, out, width=300, columns=6, half=None):
    """Write a PNG with the original above the cleaned image times its weight.

    cleaned, originals: lists of files in the same order. half: crop, output pixels.
    """
    tiles = []
    for done, sci in zip(cleaned, originals):
        with fits.open(done) as f:
            image, weight, h = f["SCI"].data, f["WEIGHT"].data, f["SCI"].header
        top = before(sci, WCS(h), image.shape)
        low = np.where(weight > 0, np.nan_to_num(image), 0) * weight
        if half and half < image.shape[0] // 2:
            c = image.shape[0] // 2
            cut = np.s_[c - half : c + half + 1, c - half : c + half + 1]
            top, low = top[cut], low[cut]
        text = np.zeros((36, width), "uint8")
        for i, line in enumerate(
            (f"{h['DATE-OBS'][:10]} {h['FILTER']}  {h['SCORE']:.2f}", h["FLAGS"])
        ):
            cv2.putText(text, line, (4, 14 + 17 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, 230, 1)
        tile = np.vstack([text, tone(cell(top, width)), tone(cell(low, width))])
        tiles.append(np.pad(tile, 2, constant_values=90))
    while len(tiles) % columns:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows))
    return out
