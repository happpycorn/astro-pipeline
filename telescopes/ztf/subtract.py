"""Put the reference on the pixels of the exposure, match flux and sharpness, subtract.

The kernel is free in each pixel (Alard and Lupton 1998, with the delta basis of Bramich
2008) and held smooth. Its sum corrects the flux scale of the headers. An exposure sharper
than the reference is blurred first, because a kernel cannot sharpen without ringing.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter

from telescopes.ztf import settings


def on_grid(a, source, target, shape, step=32):
    """Cubic samples of `a` on another WCS, NaN where a neighbour was not observed.

    ZTF distortion reaches 0.06 px over 24 arcmin, beyond the affine maps of
    Toolkit/resample.py. The positions are exact on a coarse lattice and linear in between.
    """
    rows = np.append(np.arange(0, shape[0] - 1, step), shape[0] - 1)
    cols = np.append(np.arange(0, shape[1] - 1, step), shape[1] - 1)
    yy, xx = np.meshgrid(rows, cols, indexing="ij")
    sky = target.all_pix2world(xx.ravel(), yy.ravel(), 0)
    x, y = source.all_world2pix(*sky, 0)

    def dense(v):
        v = v.reshape(yy.shape)
        v = np.stack([np.interp(np.arange(shape[1]), cols, r) for r in v])
        at = np.interp(np.arange(shape[0]), rows, np.arange(len(rows)))
        low = np.minimum(at.astype(int), len(rows) - 2)
        part = (at - low)[:, None]
        return v[low] * (1 - part) + v[low + 1] * part

    at = [dense(y), dense(x)]
    good = np.isfinite(a)
    coef = spline_filter(np.where(good, a, np.nanmedian(a)), 3, output="f4")
    out = map_coordinates(coef, at, order=3, prefilter=False, mode="nearest", output="f4")
    hit = map_coordinates(good.astype("f4"), at, order=1, cval=0)
    return np.where(hit > 0.999, out, np.nan).astype("f4")


def blur(a, s):
    return cv2.GaussianBlur(np.asarray(a, "f4"), (0, 0), s, borderType=cv2.BORDER_REFLECT)


def spread(a):
    """Robust standard deviation of the finite values."""
    a = a[np.isfinite(a)]
    return float(1.4826 * np.median(np.abs(a - np.median(a)))) if a.size else np.nan


def sky_noise(a, ok):
    """Noise per pixel from neighbour differences, so that gradients and stars count little."""
    d = np.where(ok, a, np.nan)
    return spread(d[:, 2:] - d[:, :-2]) / np.sqrt(2)


def stars(ref, ok, avoid, limit, sigma):
    """Brightest isolated enough peaks of the reference, below `limit`, away from `avoid`."""
    half = settings.STAMP_HALF + settings.KERNEL_HALF
    level = np.median(ref[ok])
    a = np.where(ok, ref - level, 0).astype("f4")
    peak = (a == cv2.dilate(a, np.ones((9, 9), "uint8"))) & (a > 15 * sigma)
    whole = cv2.erode((ok & ~avoid).astype("uint8"), np.ones((2 * half + 1,) * 2, "uint8")) > 0
    bright = cv2.dilate(np.where(ok, ref, limit).astype("f4"), np.ones((25, 25), "uint8")) >= limit
    y, x = np.nonzero(peak & whole & ~bright)
    use = (y >= half) & (x >= half) & (y < a.shape[0] - half) & (x < a.shape[1] - half)
    y, x = y[use], x[use]
    top = np.argsort(-a[y, x])[: settings.MAX_STARS]
    return np.stack([y[top], x[top]], 1)


@dataclass
class Kernel:
    """Kernel at the middle of the frame and its change along x and y."""

    terms: np.ndarray  # (1 or 3, n, n)
    shape: tuple
    stars: int

    @property
    def scale(self):
        return float(self.terms[0].sum())

    def apply(self, a):
        y, x = (np.linspace(-1, 1, n, dtype="f4") for n in self.shape)
        out = np.zeros(self.shape, "f4")
        for k, by in zip(self.terms, (1, x[None, :], y[:, None])):
            # filter2D correlates, which is how the fit below indexes the reference.
            out += by * cv2.filter2D(a, cv2.CV_32F, k.astype("f4"), borderType=cv2.BORDER_REFLECT)
        return out


def fit(ref, sci, var, places, prior=1.0):
    """Kernel that turns the reference into the exposure, from stamps around stars.

    Each stamp has its own level and slope, so coma, tail and sky do not enter. Stamps that
    disagree, such as variable stars, are dropped in three rounds.
    """
    k, h = settings.KERNEL_HALF, settings.STAMP_HALF
    n = 2 * k + 1
    flat = Kernel(np.zeros((1, n, n)), ref.shape, len(places))
    flat.terms[0, k, k] = prior
    if len(places) < 4:
        return flat
    yy, xx = np.mgrid[-h : h + 1, -h : h + 1]
    plane = np.stack([np.ones(yy.size), yy.ravel() / h, xx.ravel() / h], 1)
    varying = len(places) >= settings.VARYING_STARS
    squares, sides, own = [], [], []
    for y, x in places:
        cut = np.s_[y - h : y + h + 1, x - h : x + h + 1]
        around = ref[y - h - k : y + h + k + 1, x - h - k : x + h + k + 1].astype("f8")
        w = 1 / np.sqrt(var[cut].ravel())
        a = np.lib.stride_tricks.sliding_window_view(around, (n, n)).reshape(yy.size, -1)
        q = np.linalg.qr(plane * w[:, None])[0]
        a = a * w[:, None]
        a -= q @ (q.T @ a)
        b = sci[cut].ravel() * w
        b = b - q @ (q.T @ b)
        if varying:
            u, v = 2 * x / (ref.shape[1] - 1) - 1, 2 * y / (ref.shape[0] - 1) - 1
            f = np.array([1, u, v])
        else:
            f = np.array([1.0])
        one, side = a.T @ a, a.T @ b
        squares.append((f, one))
        sides.append(side)
        own.append(b @ b)
    # Neighbouring pixels of the kernel should be alike. A heavier weight than the one below
    # loses flux: 11 percent at 1e-4, on synthetic stars of known brightness.
    lap = np.zeros((n * n, n * n))
    index = np.arange(n * n).reshape(n, n)
    for p, r in ((index[1:], index[:-1]), (index[:, 1:], index[:, :-1])):
        for i, j in zip(p.ravel(), r.ravel()):
            lap[[i, j], [i, j]] += 1
            lap[[i, j], [j, i]] -= 1
    size = len(squares[0][0])
    keep = np.ones(len(places), bool)
    for _ in range(4):
        left = np.zeros((size * n * n,) * 2)
        right = np.zeros(size * n * n)
        for use, (f, one), side in zip(keep, squares, sides):
            if use:
                left += np.kron(np.outer(f, f), one)
                right += np.kron(f, side)
        weight = 1e-7 * np.trace(left[: n * n, : n * n]) / (n * n)
        reg = np.kron(np.diag([1.0, 10, 10][:size]), lap + 0.01 * np.eye(n * n))
        found = np.linalg.solve(left + weight * reg, right)
        chi = []
        for (f, one), side, b2 in zip(squares, sides, own):
            z = np.tensordot(f, found.reshape(size, -1), 1)
            chi.append((b2 - 2 * z @ side + z @ one @ z) / yy.size)
        chi = np.array(chi)
        middle = np.median(chi[keep])
        new = chi < max(3 * middle, 3)
        if (new == keep).all() or new.sum() < 4:
            break
        keep = new
    return Kernel(found.reshape(size, n, n), ref.shape, int(keep.sum()))


def sharpen_limit(sci_fwhm, ref_fwhm):
    """Gaussian sigma that makes the exposure slightly softer than the reference."""
    wanted = (1.05 * ref_fwhm) ** 2 - sci_fwhm**2
    return float(np.sqrt(wanted) / 2.3548) if wanted > 0.3 else 0.0
