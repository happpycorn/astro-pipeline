"""Draw the path and the nightly images of a moving object on a wide picture.

    frame = Frame(header)                          # the canvas is any (rows, columns, 3) array
    nights = [clean(stamp) for stamp in stamps]    # small, so all nights fit in memory
    nights = averaged([coarser(s, pixel) for s in filled(nights)])  # several telescopes
    scale = levels(nights, frame, enlarge)         # one brightness mapping for every night
    seen = footprint(frame, nights, enlarge, scale)
    dashes(canvas, frame, track, gaps(times, 3, start, stop), avoid=seen)
    place(canvas, frame, nights, enlarge, scale)   # or ribbon(...), a continuous band
    text = labels(frame, items, font, avoid=seen)
    draw(canvas, frame, text)                      # or save_layer(path, frame, text)

A canvas is a stretched picture, float 0..1 or unsigned integer, in memory or a memmap. Only
the pixels under the path are read and written. For a canvas that is made in blocks, pass
`frame.block(...)` with each block. The pixels come out the same as for the whole picture.

Lengths of dashes and letters are in thousandths of the frame height, so that a preview and
the full size look alike. Positions x, y are pixels of the whole frame, centre of the first
pixel at 0.
"""

import copy
import warnings
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import tifffile
from astropy.wcs import WCS
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt, label, map_coordinates, spline_filter
from scipy.spatial import cKDTree
from skimage.morphology import reconstruction

from . import denoise
from .color import blur, smoothstep, step
from .ephemeris import angles, axes, unit
from .tone import shoulder

ICE = (0.70, 0.94, 1.0)
PALE = (0.70, 0.90, 1.0)
CORE = 10.0  # arcsec of path that count once in a ribbon, about the size of a coma core


# ------------------------------------------------------------------- frame
class Frame:
    """The sky under a canvas. `top_first` is False for arrays in FITS order."""

    def __init__(self, header, top_first=True):
        self.wcs = WCS(header).celestial
        self.height, self.width = int(header["NAXIS2"]), int(header["NAXIS1"])
        self.top_first = top_first
        self.box = (0, self.height, 0, self.width)

    @property
    def unit(self):
        """Pixels in one thousandth of the height."""
        return self.height / 1000

    def block(self, y0, y1, x0, x1):
        """The same frame for an array that holds only these rows and columns."""
        part = copy.copy(self)
        part.box = (y0, y1, x0, x1)
        return part

    def pixel(self, ra, dec):
        x, y = self.wcs.all_world2pix(ra, dec, 0)
        return x, self.height - 1 - y if self.top_first else y

    def local(self, ra, dec, step=30.0):
        """Pixels per arcsec at one position or many. Columns: to the east and to the north."""
        v = unit(ra, dec)
        d = np.deg2rad(step / 3600)
        ends = np.stack([v + s * d * a for a in axes(v) for s in (1, -1)])
        x, y = self.pixel(*angles(ends))
        m = np.array([[x[0] - x[1], x[2] - x[3]], [y[0] - y[1], y[2] - y[3]]]) / (2 * step)
        return np.moveaxis(m, (0, 1), (-2, -1))

    def cut(self, y0, y1, x0, x1):
        """The part of a box that this canvas holds, or None."""
        a, b, c, d = self.box
        y0, y1, x0, x1 = max(y0, a), min(y1, b), max(x0, c), min(x1, d)
        return (y0, y1, x0, x1) if y0 < y1 and x0 < x1 else None

    def view(self, canvas, box):
        """The pixels of a box from `cut`, without a copy."""
        want = self.box[1] - self.box[0], self.box[3] - self.box[2]
        if canvas.shape[:2] != want or canvas.shape[2] != 3:
            raise ValueError(f"The canvas is {canvas.shape}, the frame expects {want} and RGB")
        y0, y1, x0, x1 = box
        a, _, c, _ = self.box
        return canvas[y0 - a : y1 - a, x0 - c : x1 - c]


def _get(view):
    if view.dtype.kind == "f":
        return np.asarray(view, "f4")
    return np.asarray(view, "f4") / np.iinfo(view.dtype).max


def _put(view, a):
    if view.dtype.kind == "f":
        view[:] = a
    else:
        top = np.iinfo(view.dtype).max
        view[:] = np.clip(a, 0, 1).astype("f8") * top + 0.5


# ------------------------------------------------------------------ images
class Stamp:
    """A small linear, signed image of the object on one night.

    data: rows go north and columns go west, as in FITS. weight: 0 where nothing was
    observed, elsewhere proportional to the depth (inverse variance). scale: arcsec per
    pixel. core: x, y of the object, by default the middle. gain: factor to the flux unit
    that all nights share. color: RGB of its faint light, by default the one of the drawing.
    """

    def __init__(self, data, ra, dec, scale, weight=None, core=None, jd=None, gain=1.0, color=None):
        self.data = np.asarray(data, "f4") * np.float32(gain)
        ok = np.isfinite(self.data)
        weight = np.ones(self.data.shape, "f4") if weight is None else np.asarray(weight, "f4")
        self.weight = np.where(ok & (weight > 0), weight, 0).astype("f4")
        self.data = np.where(ok, self.data, 0).astype("f4")
        h, w = self.data.shape
        self.core = tuple(core) if core is not None else ((w - 1) / 2, (h - 1) / 2)
        self.ra, self.dec, self.scale, self.jd, self.color = ra, dec, scale, jd, color
        self.noise = self.peak = None
        self._coef = {}

    def coef(self, sigma=0.0, order=3):
        """Padded pixels for `map_coordinates`, after a blur of sigma pixels, and the padding.

        Kept for the next tile.
        """
        key = round(float(sigma), 4), order
        if key not in self._coef:
            r = int(np.ceil(4 * key[0])) + 4
            a = cv2.copyMakeBorder(self.data, r, r, r, r, cv2.BORDER_CONSTANT, value=0)
            if key[0]:
                a = cv2.GaussianBlur(a, (0, 0), key[0], borderType=cv2.BORDER_CONSTANT)
            if order > 1:
                a = spline_filter(a, order, output="f4", mode="mirror")
            self._coef[key] = a, r
        return self._coef[key]

    def __getstate__(self):
        return {**self.__dict__, "_coef": {}}


def _mad(a):
    return 1.4826 * float(np.median(np.abs(a - np.median(a)))) if a.size else 0.0


def _borders(ok, core, edge, hole):
    """1 inside the data, falling to 0 at its border and at gaps."""
    pad = hole + 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * hole + 1,) * 2)
    seen = cv2.copyMakeBorder(ok.astype("u1"), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    void = (cv2.morphologyEx(seen, cv2.MORPH_CLOSE, disk) == 0) & (seen == 0)
    parts, _ = label(void)
    outside = parts == parts[0, 0]
    gap = void & ~outside
    inner = np.s_[pad:-pad, pad:-pad]
    away = distance_transform_edt(~outside)[inner] - 1
    x, y = (int(np.clip(round(c), 0, n - 1)) for c, n in zip(core, ok.shape[::-1]))
    out = smoothstep(away / max(min(edge * min(ok.shape), 0.7 * away[y, x]), 1))
    if gap.any():
        out = out * smoothstep((distance_transform_edt(~gap)[inner] - 1) / hole)
    return out


def _downhill(a, x, y, radius, n=1):
    """The lowest light on the best way back to the core, for every pixel.

    It equals the picture where light only falls away from the core. What stands above it is
    another peak behind a valley, such as the remains of a star. n: work on n by n means,
    enough for a picture that is blurred by more than n pixels.
    """
    h, w = a.shape
    size = (-(-w // n), -(-h // n))
    b = cv2.resize(a, size, interpolation=cv2.INTER_AREA) if n > 1 else a
    v, u = np.ogrid[: b.shape[0], : b.shape[1]]
    x, y = (x + 0.5) * size[0] / w - 0.5, (y + 0.5) * size[1] / h - 0.5
    seed = np.where(np.hypot(u - x, v - y) <= max(radius / n, 1), b, b.min())
    b = reconstruction(seed, b).astype("f4")
    return np.minimum(a, cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)) if n > 1 else b


def clean(stamp, low=1.0, high=4.0, reach=(3, 10), edge=0.12, hole=6, alone=True, grain=0.25):
    """The object alone: noise shrunk, and light fading to exactly 0 around it.

    The light is judged after a blur, in units of the noise at that blur. Below `low` nothing
    is left, above `high` everything. reach: the blurs in pixels, short ones first. A longer
    one finds the faint outer coma and tail, which then feather out instead of ending.
    alone: keep only light that falls away from the core, so remains of stars do not show,
    near it or far from it. Light also fades toward the border of the data, over `edge` of
    the shorter side or less if the core is close to it, and over `hole` pixels toward wider
    gaps. Gaps up to twice `hole` across are filled from their rim. grain: share of the
    insignificant fine detail that stays.
    Returns a Stamp cut to what is left, or None if no object is seen at the core.
    """
    ok = stamp.weight > 0
    if ok.sum() < 100:
        return None
    a, _ = denoise.fill(np.where(ok, stamp.data, np.nan))
    typical = np.median(stamp.weight[ok])
    shallow = np.sqrt(typical / np.maximum(blur(stamp.weight, 2), 0.05 * typical))
    x, y = (int(round(c)) for c in stamp.core)
    core = np.s_[max(y - 3, 0) : y + 4, max(x - 3, 0) : x + 4]
    if not ok[core].any():
        return None
    veil, wide = np.zeros_like(a), a
    for r in reach:
        wide = blur(wide, r)
        noise = max(_mad(wide[ok]), 1e-20) * shallow
        if r == reach[0] and (wide / noise)[core].max() < high:
            return None
        seen = _downhill(wide, x, y, 2 * r, max(int(r / 1.5), 1)) if alone else wide
        veil = np.maximum(veil, blur(step(seen / noise, low, high), r))
        # What is clear already must not spill over its surroundings in the next blur.
        wide = np.minimum(wide, 2 * high * noise)
    veil = veil * _borders(ok, stamp.core, edge, hole)
    rows, columns = (np.flatnonzero((veil > 3e-3).any(k)) for k in (1, 0))
    if not len(rows):
        return None

    planes, _ = denoise.starlet(a)
    y0, x0 = max(rows[0] - 40, 0), max(columns[0] - 40, 0)  # room for the filters
    at = np.s_[y0 : rows[-1] + 41, x0 : columns[-1] + 41]
    maps = [np.maximum(_mad(p[ok]) * shallow[at], 1e-20) for p in planes]
    light = denoise.multiscale(a[at], maps, floor=grain)
    if alone:
        cap = _downhill(light, x - x0, y - y0, reach[0])
        light = np.minimum(light, 1.1 * np.maximum(cap, 0) + maps[0])
    light = (light * veil[at]).astype("f4")
    out = Stamp(
        light[rows[0] - y0 : rows[-1] + 1 - y0, columns[0] - x0 : columns[-1] + 1 - x0],
        stamp.ra,
        stamp.dec,
        stamp.scale,
        core=(stamp.core[0] - columns[0], stamp.core[1] - rows[0]),
        jd=stamp.jd,
        color=stamp.color,
    )
    out.weight = None
    out.noise = _mad(planes[0][ok] + planes[1][ok])
    out.peak = float(blur(a, 1.5)[core].max())
    return out


# -------------------------------------------------------------- brightness
def core_light(stamp, radius=8.0):
    """The light within `radius` arcsec of the core."""
    y, x = np.indices(stamp.data.shape)
    near = np.hypot(x - stamp.core[0], y - stamp.core[1]) * stamp.scale < radius
    return float(stamp.data[near].sum() * stamp.scale**2)


def _saw(stamp):
    """1 where the stamp has an observation. A cleaned stamp is known everywhere."""
    if stamp.weight is None:
        return np.ones(stamp.data.shape, "f4")
    return np.float32(stamp.weight > 0)


def _changed(stamp, data, scale, core):
    """The same night with other pixels, all of them observed."""
    new = Stamp(data, stamp.ra, stamp.dec, scale, core=core, jd=stamp.jd, color=stamp.color)
    y, x = (int(round(v)) for v in core[::-1])
    new.peak, new.noise = float(data[y, x]), stamp.noise
    return new


def filled(stamps, days=10.0, sigma=5.0):
    """Every stamp with its unseen parts taken from the nights within `days`.

    The neighbours lie on the core, are brought to the light of this night (`core_light`) and
    count by a Gaussian of `sigma` days. The border fades over a few pixels. That part is
    another night, not an observation of this one. What no neighbour saw becomes 0.
    """
    light = {id(s): core_light(s) for s in stamps}
    out = []
    for c in stamps:
        saw = _saw(c)
        if saw.min() > 0 or saw.mean() > 0.995:
            out.append(c)
            continue
        height, width = saw.shape
        total, mass = np.zeros((2, height, width), "f4")
        for q in stamps:
            apart = abs(q.jd - c.jd)
            if q is c or apart > days:
                continue
            k = c.scale / q.scale
            matrix = np.float32(
                [[k, 0, q.core[0] - k * c.core[0]], [0, k, q.core[1] - k * c.core[1]]]
            )

            how = {"flags": cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP}
            edge = 1.0 if q.weight is None else 0.0  # outside a cleaned stamp there is no light
            part = cv2.warpAffine(_saw(q), matrix, (width, height), borderValue=edge, **how)
            part = part * np.exp(-0.5 * (apart / sigma) ** 2)
            there = cv2.warpAffine(
                np.ascontiguousarray(q.data, "f4"), matrix, (width, height), **how
            )
            total += part * there * (light[id(c)] / light[id(q)])
            mass += part
        own = np.clip(2 * np.minimum(cv2.GaussianBlur(saw, (0, 0), 2.0), saw) - 1, 0, 1)
        known = mass > 1e-3
        own = np.where(known, own, saw)
        other = np.where(known, total / np.maximum(mass, 1e-6), 0)
        new = copy.copy(c)
        new.data, new._coef = (own * c.data + (1 - own) * other).astype("f4"), {}
        out.append(new)
    return out


def coarser(stamp, pixel):
    """The stamp at `pixel` arcsec, for a drawing that cannot show more.

    The new box reaches the farthest corner on every side. A box of equal halves around the
    core would cut a tail, because the core is rarely in the middle.
    """
    f = pixel / stamp.scale
    if f <= 1.2:
        return stamp
    height, width = stamp.data.shape
    x, y = (float(v) for v in stamp.core)
    sides = x, width - 1 - x, y, height - 1 - y
    left, right, low, high = (int(np.ceil(v / f)) + 2 for v in sides)
    soft = cv2.GaussianBlur(
        np.ascontiguousarray(stamp.data, "f4"), (0, 0), 0.42 * f, borderType=cv2.BORDER_CONSTANT
    )
    data = cv2.warpAffine(
        soft,
        np.float32([[f, 0, x - left * f], [0, f, y - low * f]]),
        (left + right + 1, low + high + 1),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
    )
    return _changed(stamp, data, pixel, (left, low))


def averaged(stamps, days=10.0, sigma=5.0):
    """Every night as the mean of the nights within `days`, on the core.

    One telescope then passes into the next without a step. The stamps need one scale and one
    flux unit. A night without neighbours stays alone. Say next to the picture that a night
    is an average: only its position belongs to that date.
    """
    if len({round(s.scale, 3) for s in stamps}) > 1:
        raise ValueError("The stamps have different scales. Use coarser first")
    out = []
    for c in stamps:
        near = [(q, np.exp(-0.5 * ((q.jd - c.jd) / sigma) ** 2)) for q in stamps]
        near = [(q, g) for q, g in near if abs(q.jd - c.jd) <= days]
        at = [[int(round(v)) for v in q.core] for q, _ in near]
        left, low = (max(a[i] for a in at) for i in (0, 1))
        right, high = (
            max(q.data.shape[1 - i] - a[i] for (q, _), a in zip(near, at)) for i in (0, 1)
        )
        total = np.zeros((low + high, left + right), "f4")
        for (q, g), (x, y) in zip(near, at):
            height, width = q.data.shape
            total[low - y : low - y + height, left - x : left - x + width] += g * q.data
        total /= sum(g for _, g in near)
        out.append(_changed(c, total, c.scale, (left, low)))
    return out


def levels(
    stamps,
    frame,
    enlarge,
    *,
    spread=0.0,
    track=None,
    show=0.4,
    bright=95.0,
    faint=1.0,
    even=0.0,
):
    """One brightness mapping for all nights, as the dictionary that `brightness` takes.

    It is made for the light as it is drawn, because a canvas pixel averages all the sky it
    covers. At true size a small coma loses most of its height that way, so the mapping
    belongs to one frame, `enlarge` and `spread`. It lifts brightness only, never the size.

    top: the `bright` percentile of the nights' cores, drawn close to white. soft: where the
    curve turns from linear to logarithmic. It is lowered until the core of a faint night
    (10th percentile) reaches the brightness `show`, 0..1, but not below `faint` times the
    noise in a canvas pixel. track: give it for `ribbon`, whose light is summed along the path.
    even: 0 shows the true order of brightness. Above 0 each night is multiplied by
    (typical / own core) ** even, and 1 makes all cores equal. Say so next to the picture.
    """
    own = np.array([s.peak for s in stamps])
    typical = float(np.median(own))
    k = {"typical": typical, "floor": 1e-3 * typical, "even": even}
    drawn, noise = [], []
    for s in stamps:
        matrix = frame.local(s.ra, s.dec)
        size = 1 / np.sqrt(abs(np.linalg.det(matrix))) / enlarge  # arcsec on the comet
        if track is None:
            peak = sample(s, (0, 0), matrix, enlarge, (0, 1, 0, 1), spread * frame.unit)[0, 0]
        else:
            peak = _ridge(s, size, float(track.motion(s.jd)[1]), spread * frame.unit)
        drawn.append(float(peak) * _evened(s, k))
        # A canvas pixel and the blur average this many stamp pixels.
        wide = (size / s.scale) ** 2 * (1 + 4 * np.pi * (spread * frame.unit) ** 2)
        noise.append(s.noise / np.sqrt(max(wide, 1)))
    low, top = (max(float(np.percentile(drawn, q)), 1e-12) for q in (10, bright))
    a, b = np.log(1e-9 * low), np.log(top)
    for _ in range(60):  # a smaller soft shows the faint nights brighter
        middle = (a + b) / 2
        good = np.arcsinh(low / np.exp(middle)) / np.arcsinh(top / np.exp(middle)) > show
        a, b = (middle, b) if good else (a, middle)
    return {"soft": max(float(np.exp(a)), faint * float(np.median(noise))), "top": top, **k}


def _ridge(stamp, size, angle, spread=0.0):
    """Light of a ribbon where the core passes: the sum along the motion."""
    a = np.deg2rad(angle)
    matrix = np.array([[np.sin(a), np.cos(a)], [np.cos(a), -np.sin(a)]]) / size
    n = int(np.ceil(max(stamp.data.shape) * stamp.scale / size + 4 * spread)) + 1
    row = sample(stamp, (0, 0), matrix, 1, (0, 1, -n, n + 1), spread)
    return row.sum() * size / CORE


def _evened(stamp, k):
    if not k.get("even"):
        return 1.0
    return (k["typical"] / max(stamp.peak or 0, k["floor"])) ** k["even"]


def brightness(light, k):
    """Linear light to 0..1: arcsinh, with a shoulder instead of a clip above 0.8."""
    x = np.arcsinh(np.maximum(light, 0) / k["soft"]) / np.arcsinh(k["top"] / k["soft"])
    return shoulder(x, 0.8)


# ------------------------------------------------------------------ placing
def _shape(stamp, matrix, enlarge, spread=0.0):
    """Map from canvas offsets to stamp offsets, stamp pixels per canvas pixel, bounding box."""
    back = np.linalg.inv(np.asarray(matrix) * enlarge) / stamp.scale
    back = np.array([-back[0], back[1]])  # columns go west
    ratio = float(np.sqrt(abs(np.linalg.det(back))))
    r = 4 * spread * ratio + 2
    h, w = stamp.data.shape
    corners = np.array([[x, y] for x in (-r, w - 1 + r) for y in (-r, h - 1 + r)])
    ends = (corners - np.array(stamp.core)) @ np.linalg.inv(back).T
    return back, ratio, ends.min(0) - 1, ends.max(0) + 1


def sample(stamp, centre, matrix, enlarge, box, spread=0.0, order=3):
    """Linear light of a stamp on canvas pixels, 0 outside it.

    centre: x, y of the core, fractions included. matrix: canvas pixels per arcsec from
    `Frame.local`. The surface brightness stays, so the total grows with the drawn area. A
    canvas pixel larger than a stamp pixel holds the mean over its own area, so the flux of
    an object smaller than one canvas pixel is right as well. spread: sigma in canvas pixels
    of a Gaussian blur that keeps the flux but makes the object larger than it is. order: of
    the spline between stamp pixels. 1 is used anyway where a canvas pixel covers several.
    """
    back, ratio, _, _ = _shape(stamp, matrix, enlarge)
    n = int(np.ceil(ratio - 0.02))
    order = order if n < 3 else 1
    data, r = stamp.coef(spread * ratio, order)
    part = (np.arange(n) + 0.5) / n - 0.5
    y = (np.arange(box[0], box[1])[:, None] - centre[1] + part).ravel()[:, None]
    x = (np.arange(box[2], box[3])[:, None] - centre[0] + part).ravel()[None]
    at = np.broadcast_arrays(
        back[1, 0] * x + back[1, 1] * y + stamp.core[1] + r,
        back[0, 0] * x + back[0, 1] * y + stamp.core[0] + r,
    )
    out = map_coordinates(data, at, order=order, prefilter=False, mode="constant", cval=0)
    if n > 1:
        out = out.reshape(box[1] - box[0], n, box[3] - box[2], n).mean((1, 3))
    return out


def _spots(frame, stamps, ra, dec, enlarge, spread, share=None):
    """What to draw: stamp, centre, local matrix, whole-pixel box and share of the light."""
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    x, y = frame.pixel(ra, dec)
    matrix = frame.local(ra, dec)
    out = []
    for i, s in enumerate(stamps):
        if not np.isfinite([x[i], y[i]]).all():
            continue
        _, _, low, high = _shape(s, matrix[i], enlarge, spread)
        box = (
            int(np.floor(low[1] + y[i])),
            int(np.ceil(high[1] + y[i])) + 1,
            int(np.floor(low[0] + x[i])),
            int(np.ceil(high[0] + x[i])) + 1,
        )
        centre = float(x[i]), float(y[i])
        out.append((s, centre, matrix[i], box, 1.0 if share is None else float(share[i])))
    return out


def place(
    canvas,
    frame,
    stamps,
    enlarge,
    scale,
    *,
    spread=0.0,
    combine="mean",
    power=2.0,
    color=ICE,
    white=3.0,
    strength=1.0,
    tile=1024,
    workers=4,
):
    """Draw all nights on the canvas, each turned to the north of its own place.

    enlarge: 1 is the true size on the sky, 20 is 20 times larger. scale: from `levels` with
    the same frame, `enlarge` and `spread`. spread: optional blur in thousandths of the frame
    height, for a picture that is viewed much smaller than it is. It makes the comet larger
    than true, so it is 0 unless asked for.

    With v the brightness of one night, 0..1, overlapping nights are combined before they
    meet the canvas:

    mean        sum v^(1+power) / sum v^power. The brighter night leads, noise of
                overlapping nights averages, and the result never exceeds the brightest.
    brightest   the largest v. Crisp, but it picks the upward noise of every night.
    soft        (sum v^power)^(1/power), between adding (1) and the brightest (large).
    screen      1 - product(1 - v). Overlaps pile up toward white.

    The light then goes over the canvas with Screen, so stars shine through the coma.
    `color` turns to white where the light is strong, the later the larger `white` is.
    Pass every night to every block, or the overlaps at block edges are lost.
    """
    if combine not in ("mean", "brightest", "soft", "screen"):
        raise ValueError(f"unknown combination: {combine}")
    ra, dec = [s.ra for s in stamps], [s.dec for s in stamps]
    spots = _spots(frame, stamps, ra, dec, enlarge, spread * frame.unit)
    look = combine, power, color, white, strength
    _paint(canvas, frame, spots, enlarge, scale, spread * frame.unit, tile, workers, look)


def ribbon(
    canvas,
    frame,
    track,
    stamps,
    enlarge,
    scale,
    longest,
    *,
    spread=0.0,
    color=ICE,
    white=3.0,
    strength=1.0,
    fade=0.25,
    fine=0.5,
    tile=1024,
    workers=4,
):
    """Join the nights into one band of light along the track.

    Linear light is summed along the path as in one long exposure, and only the sum goes
    through `brightness`, whose shoulder never reaches white. Every piece of path counts by
    its length, so the density of nights does not show. Between two nights up to `longest`
    days apart the images of both move along the ephemeris and fade into each other. That
    part is interpolated, not observed. Longer gaps stay open, for `dashes`. scale: from
    `levels` with this track. fade: how softly a piece of the band ends, in units of the
    drawn size of the comet there. 0 is a clean cut. fine: distance of the drawn positions,
    in units of the core.
    """
    use, ra, dec, share = [], [], [], []

    def add(stamp, t, length):
        a, d = track.radec(t)
        use.extend([stamp] * len(t))
        ra.extend(a)
        dec.extend(d)
        share.extend(length / CORE)

    nights = sorted(stamps, key=lambda s: s.jd)
    jd = np.array([s.jd for s in nights])
    joined = np.diff(jd) <= longest
    for i, s in enumerate(nights):
        if not (joined[i - 1 : i].any() or joined[i : i + 1].any()):
            add(s, jd[i : i + 1], np.array([CORE]))
    pixel = 1 / np.sqrt(abs(np.linalg.det(frame.local(*track.radec(jd)))))
    long = np.zeros(len(joined))  # arcsec between neighbours
    for i in np.flatnonzero(joined):
        p = unit(*track.radec(np.linspace(jd[i], jd[i + 1], 9)))
        long[i] = np.rad2deg(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) * 3600
    at = np.r_[0, np.cumsum(long)]
    first = np.flatnonzero(joined & ~np.r_[False, joined[:-1]])
    last = np.flatnonzero(joined & ~np.r_[joined[1:], False]) + 1
    for a, b in zip(first, last):
        whole = at[b] - at[a]
        size = [max(nights[k].data.shape) * nights[k].scale * enlarge for k in (a, b)]
        rise, fall = (max(min(fade * v, whole / 2), 1e-6) for v in size)
        for i in range(a, b):
            step = max(fine * max(CORE / 4 * enlarge, pixel[i]), 1e-3)
            n = max(int(np.ceil(long[i] / step)), 1)
            u = (np.arange(n) + 0.5) / n
            here = at[i] - at[a] + u * long[i]
            ends = smoothstep(here / rise) * smoothstep((whole - here) / fall)
            # Lengths on the comet, so that the sum does not depend on the enlargement.
            length = ends * long[i] / n / enlarge
            for s, part in ((nights[i], 1 - u), (nights[i + 1], u)):
                add(s, jd[i] + u * (jd[i + 1] - jd[i]), part * length)
    spots = _spots(frame, use, ra, dec, enlarge, spread * frame.unit, share)
    look = "add", 1.0, color, white, strength
    _paint(canvas, frame, spots, enlarge, scale, spread * frame.unit, tile, workers, look)


def _paint(canvas, frame, spots, enlarge, scale, spread, tile, workers, look):
    combine, power, color, white, strength = look
    jobs = {}
    for spot in spots:
        box = frame.cut(*spot[3])
        if not box:
            continue
        for j in range(box[0] // tile, (box[1] - 1) // tile + 1):
            for i in range(box[2] // tile, (box[3] - 1) // tile + 1):
                jobs.setdefault((j, i), []).append(spot)

    def run(job):
        (j, i), items = job
        part = frame.cut(j * tile, (j + 1) * tile, i * tile, (i + 1) * tile)
        shape = part[1] - part[0], part[3] - part[2]
        total, mass = np.zeros(shape, "f4"), np.zeros(shape, "f4")
        tint = np.zeros((*shape, 3), "f4")
        for s, centre, matrix, (y0, y1, x0, x1), share in items:
            y0, y1 = max(y0, part[0]), min(y1, part[1])
            x0, x1 = max(x0, part[2]), min(x1, part[3])
            if y0 >= y1 or x0 >= x1:
                continue
            # A ribbon sums so many positions that a cubic spline would change nothing.
            order = 1 if combine == "add" else 3
            light = sample(s, centre, matrix, enlarge, (y0, y1, x0, x1), spread, order)
            light = light * np.float32(share * _evened(s, scale))
            at = np.s_[y0 - part[0] : y1 - part[0], x0 - part[2] : x1 - part[2]]
            if combine == "add":
                v, w = light, np.maximum(light, 0)
            else:
                v = brightness(light, scale)
                w = v**power
            mass[at] += w
            tint[at] += w[..., None] * np.array(s.color or color, "f4")
            if combine == "mean":
                total[at] += w * v
            elif combine == "brightest":
                total[at] = np.maximum(total[at], v)
            elif combine == "screen":
                total[at] = 1 - (1 - total[at]) * (1 - v)
            elif combine == "add":
                total[at] += v
        if not mass.any():
            return
        safe = np.maximum(mass, 1e-20)
        if combine == "mean":
            total /= safe
        elif combine == "soft":
            total = np.minimum(mass ** (1 / power), 1)
        elif combine == "add":
            total = brightness(total, scale)
        hot = (total**white)[..., None]
        light = strength * total[..., None] * (tint / safe[..., None] * (1 - hot) + hot)
        view = frame.view(canvas, part)
        rows, columns = (np.flatnonzero(mass.any(k)) for k in (1, 0))
        at = np.s_[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
        _put(view[at], 1 - (1 - _get(view[at])) * (1 - light[at]))

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, sorted(jobs.items(), key=lambda job: job[0])))


def footprint(frame, stamps, enlarge, scale, spread=0.0, visible=0.05):
    """Circles x, y, radius over the visible part of the nights, tails included.

    Labels and dashes stay out of them. visible: brightness 0..1 that counts.
    """
    rows = [np.zeros((0, 3))]
    spread = spread * frame.unit
    spots = _spots(frame, stamps, [s.ra for s in stamps], [s.dec for s in stamps], enlarge, spread)
    for s, centre, matrix, box, _ in spots:
        light = sample(s, centre, matrix, enlarge, box, spread) * _evened(s, scale)
        seen = brightness(light, scale) > visible
        n = max(int(np.ceil(max(seen.shape) / 24)), 1)
        h, w = (-(-k // n) * n for k in seen.shape)
        seen = np.pad(seen, ((0, h - seen.shape[0]), (0, w - seen.shape[1])))
        y, x = np.nonzero(seen.reshape(h // n, n, w // n, n).any((1, 3)))
        at = np.stack([x, y], -1) * n + (n - 1) / 2 + [box[2], box[0]]
        rows.append(np.column_stack([at, np.full(len(at), 0.71 * n)]))
    return np.concatenate(rows)


# -------------------------------------------------------------------- path
def gaps(jd, longest, start=None, stop=None):
    """Spans of time without an observation for more than `longest` days."""
    t = np.sort(np.asarray(jd, float))
    if start is not None:
        t = np.r_[start, t[t > start]]
    if stop is not None:
        t = np.r_[t[t < stop], stop]
    wide = np.diff(t) > longest
    return list(zip(t[:-1][wide], t[1:][wide]))


def route(frame, track, start, stop, step=0.25, radius=0.0):
    """Points x, y, radius along the path, for `avoid`."""
    x, y = frame.pixel(*track.radec(track.times(start, stop, step)))
    return np.column_stack([x, y, np.full(len(x), radius)])


def _free(points, avoid, room):
    """Which points are farther than `room` from every circle."""
    out = np.ones(len(points), bool)
    if avoid is None or not len(avoid):
        return out
    for r in np.unique(np.round(avoid[:, 2], 1)):
        circles = avoid[np.round(avoid[:, 2], 1) == r, :2]
        near, _ = cKDTree(circles).query(points, distance_upper_bound=r + room)
        out &= ~np.isfinite(near)
    return out


def dashes(
    canvas,
    frame,
    track,
    spans,
    on=2.0,
    off=2.0,
    width=0.3,
    color=PALE,
    opacity=0.5,
    avoid=None,
    room=1.5,
    step=0.1,
):
    """A dashed line along the track during `spans`, pairs of Julian dates.

    on, off, width and room are in thousandths of the frame height. The line keeps `room`
    from the circles in `avoid`. The spacing is adjusted a little so every piece of the line
    begins and ends with a whole dash. step: days between the points of the curve.
    Returns the number of dashes on the whole frame.
    """
    on, off, half, room = (v * frame.unit for v in (on, off, width / 2, room))
    count = 0
    for a, b in spans:
        x, y = frame.pixel(*track.radec(track.times(a, b, step)))
        s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
        if not np.isfinite(s[-1]) or s[-1] < on:
            continue
        fine = np.linspace(0, s[-1], int(np.ceil(s[-1] / min(on / 8, 1))) + 1)
        at = np.column_stack([np.interp(fine, s, x), np.interp(fine, s, y)])
        free = np.r_[False, _free(at, avoid, room), False]
        turn = np.flatnonzero(np.diff(free.astype("i1")))
        for i, j in zip(turn[::2], turn[1::2] - 1):
            length = fine[j] - fine[i]
            n = int(round((length + off) / (on + off)))
            if n < 1 or length < on:
                continue
            period = (length + off) / n
            for q in fine[i] + period * np.arange(n):
                end = q + on * period / (on + off)
                inner = s[(s > q) & (s < end)]
                t = np.r_[q, inner, end]
                _stroke(canvas, frame, np.interp(t, s, x), np.interp(t, s, y), half, color, opacity)
                count += 1
    return count


def _stroke(canvas, frame, x, y, half, color, opacity):
    """One smooth-edged line through a few points."""
    r = half + 1.5
    box = frame.cut(
        int(np.floor(y.min() - r)),
        int(np.ceil(y.max() + r)) + 1,
        int(np.floor(x.min() - r)),
        int(np.ceil(x.max() + r)) + 1,
    )
    if not box:
        return
    v, u = np.mgrid[box[0] : box[1], box[2] : box[3]].astype("f8")
    far, along = np.full(u.shape, np.inf), np.zeros(u.shape)
    steps = np.hypot(np.diff(x), np.diff(y))
    ends, last = np.r_[0, np.cumsum(steps)], len(steps) - 1
    for i, size in enumerate(steps):
        if size < 1e-6:
            continue
        dx, dy = (x[i + 1] - x[i]) / size, (y[i + 1] - y[i]) / size
        t = (u - x[i]) * dx + (v - y[i]) * dy
        # The first and last piece go on past their ends, which are cut straight below.
        t = np.clip(t, 0 if i else -np.inf, size if i < last else np.inf)
        d = np.hypot(u - x[i] - t * dx, v - y[i] - t * dy)
        along = np.where(d < far, ends[i] + t, along)
        far = np.minimum(far, d)

    def share(low, high, at):  # of a pixel-wide box at `at` that lies between low and high
        return np.clip(np.minimum(at + 0.5, high) - np.maximum(at - 0.5, low), 0, 1)

    cover = share(-half, half, far) * share(0, ends[-1], along)
    a = (opacity * cover).astype("f4")[..., None]
    view = frame.view(canvas, box)
    _put(view, _get(view) * (1 - a) + np.array(color, "f4") * a)


# ------------------------------------------------------------------ labels
def write(text, font, size, color=(0.86, 0.92, 0.96), opacity=0.9, halo=0.6):
    """A word as RGBA 0..1, `size` pixels high, over a soft dark halo of that opacity."""
    face = ImageFont.truetype(str(font), max(int(round(size)), 4))
    x0, y0, x1, y1 = face.getbbox(text)
    pad = int(np.ceil(0.35 * size)) + 1
    mask = Image.new("L", (int(x1 - x0) + 2 * pad, int(y1 - y0) + 2 * pad))
    ImageDraw.Draw(mask).text((pad - x0, pad - y0), text, font=face, fill=255)
    ink = np.asarray(mask, "f4") / 255 * opacity
    dark = np.clip(2 * blur(ink, max(0.09 * size, 0.6)), 0, 1) * halo
    alpha = ink + dark * (1 - ink)
    rgb = ink[..., None] * np.array(color, "f4") / np.maximum(alpha, 1e-6)[..., None]
    return np.dstack([rgb, alpha]).astype("f4"), pad


def labels(
    frame,
    items,
    font,
    size=10.0,
    avoid=None,
    away=(0.8, 1.2, 1.8, 2.7, 4.0),
    margin=12.0,
    **style,
):
    """Words next to places on the sky, clear of the path and of each other.

    items: (text, ra, dec), with an optional dictionary of `size`, `color`, `opacity`,
    `halo`, `font` or `away` for one of them. Earlier items choose first. avoid: circles
    x, y, radius from `footprint` and `route`. size and margin are in thousandths of the
    frame height, away in letter heights from the place. If no free spot exists, the one
    that covers least is used and a warning says so. Returns patches (x, y, RGBA) for
    `draw` and `save_layer`, always in pixels of the whole frame.
    """
    avoid = np.zeros((0, 3)) if avoid is None else np.asarray(avoid, float)
    patches, taken = [], []
    edge = margin * frame.unit
    turn = np.deg2rad(np.arange(0, 360, 15))
    for text, ra, dec, *own in items:
        own = {"size": size, "font": font, "away": away, **style, **(own[0] if own else {})}
        px, far = own.pop("size") * frame.unit, own.pop("away")
        word, pad = write(text, own.pop("font"), px, **own)
        h, w = word.shape[0] - 2 * pad, word.shape[1] - 2 * pad
        x, y = (float(v) for v in frame.pixel(ra, dec))
        span = w + h + (max(far) + 2) * px + avoid[:, 2]
        near = avoid[np.hypot(avoid[:, 0] - x, avoid[:, 1] - y) < span]
        best = None
        for k in far:
            for a in turn:
                # The box touches a circle of radius k letters around the place.
                c, s = np.cos(a), np.sin(a)
                reach = k * px + min(w / 2 / max(abs(c), 1e-6), h / 2 / max(abs(s), 1e-6))
                cx, cy = x + reach * c, y + reach * s
                x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
                gap = 0.25 * px
                dx = np.maximum(np.maximum(x0 - near[:, 0], near[:, 0] - x1), 0)
                dy = np.maximum(np.maximum(y0 - near[:, 1], near[:, 1] - y1), 0)
                hit = int((np.hypot(dx, dy) < near[:, 2] + gap).sum())
                hit += 1000 * sum(
                    x0 < b[1] + gap and b[0] < x1 + gap and y0 < b[3] + gap and b[2] < y1 + gap
                    for b in taken
                )
                if x0 < edge or y0 < edge or x1 > frame.width - edge or y1 > frame.height - edge:
                    hit += 10000
                # Beside the place reads better than above it, and right better than left.
                cost = (hit, k - 0.25 * abs(c) - 0.05 * c)
                if best is None or cost < best[0]:
                    best = cost, (x0, x1, y0, y1)
        if best[0][0]:
            warnings.warn(f"No free spot for the label {text!r}")
        taken.append(best[1])
        patches.append((int(round(best[1][0])) - pad, int(round(best[1][2])) - pad, word))
    return patches


def draw(canvas, frame, patches):
    """Put patches (x, y, RGBA) on the canvas."""
    for x, y, a in patches:
        box = frame.cut(y, y + a.shape[0], x, x + a.shape[1])
        if box:
            part = a[box[0] - y : box[1] - y, box[2] - x : box[3] - x]
            view = frame.view(canvas, box)
            _put(view, _get(view) * (1 - part[..., 3:]) + part[..., :3] * part[..., 3:])


def save_layer(path, frame, patches, tile=1024):
    """The patches alone as a transparent 8-bit RGBA TIFF of the whole frame, tile by tile."""

    def tiles():
        for y in range(0, frame.height, tile):
            for x in range(0, frame.width, tile):
                out = np.zeros((tile, tile, 4), "f4")
                for u, v, a in patches:
                    y0, y1 = max(v, y), min(v + a.shape[0], y + tile)
                    x0, x1 = max(u, x), min(u + a.shape[1], x + tile)
                    if y0 < y1 and x0 < x1:
                        new = a[y0 - v : y1 - v, x0 - u : x1 - u]
                        old = out[y0 - y : y1 - y, x0 - x : x1 - x]
                        alpha = new[..., 3:] + old[..., 3:] * (1 - new[..., 3:])
                        light = new[..., :3] * new[..., 3:]
                        light = light + old[..., :3] * old[..., 3:] * (1 - new[..., 3:])
                        old[..., :3] = light / np.maximum(alpha, 1e-6)
                        old[..., 3:] = alpha
                yield np.uint8(np.clip(out, 0, 1) * 255 + 0.5)

    tifffile.imwrite(
        path,
        tiles(),
        shape=(frame.height, frame.width, 4),
        dtype="u1",
        tile=(tile, tile),
        photometric="rgb",
        extrasamples=["unassalpha"],
        compression="zlib",
        metadata=None,
    )


# ------------------------------------------------------------------ insets
def strip(
    stamps,
    scale,
    font,
    height,
    field,
    captions=None,
    bar=None,
    color=ICE,
    white=3.0,
    gap=0.04,
):
    """Chosen nights side by side at one scale, north up, on black.

    height: pixels of the images. field: arcsec from the top to the bottom of each.
    captions: one text per night. bar: (arcsec, text) of the scale bar in the last image.
    The mapping is that of the picture. Black is neutral to Screen, so the strip can go on a
    canvas with `screen_on`, or be saved as a picture of its own. Returns RGB 0..1.
    """
    matrix = np.eye(2) * -height / field  # east left, north up, top row first
    space, size = int(round(gap * height)), 0.075 * height
    foot = int(round(0.16 * height)) if captions else 0
    out = np.zeros((height + foot, len(stamps) * (height + space) - space, 3), "f4")
    middle = ((height - 1) / 2, (height - 1) / 2)
    rim = np.minimum(np.arange(height), np.arange(height)[::-1]) / (0.08 * height)
    rim = smoothstep(np.minimum(rim[:, None], rim[None])).astype("f4")
    for i, s in enumerate(stamps):
        light = sample(s, middle, matrix, 1.0, (0, height, 0, height)) * _evened(s, scale)
        v = (brightness(light, scale) * rim)[..., None]
        x = i * (height + space)
        c = np.array(s.color or color, "f4")
        out[:height, x : x + height] = v * (c * (1 - v**white) + v**white)
        if captions:
            word, pad = write(captions[i], font, size, halo=0)
            left, top = (height - word.shape[1]) // 2, (foot - word.shape[0]) // 2
            _ink(out, x + left, height + top, word)
    if bar:
        length = max(int(round(bar[0] * height / field)), 1)
        x1, y = out.shape[1] - int(0.08 * height), int(0.90 * height)
        thick = max(int(round(0.006 * height)), 1)
        out[y : y + thick, x1 - length : x1] = 0.85
        word, pad = write(bar[1], font, size, halo=0)
        _ink(out, x1 - length // 2 - word.shape[1] // 2, y - word.shape[0] + pad // 2, word)
    return out


def _ink(out, x, y, word):
    h, w = out.shape[:2]
    y0, y1, x0, x1 = max(y, 0), min(y + word.shape[0], h), max(x, 0), min(x + word.shape[1], w)
    part = word[y0 - y : y1 - y, x0 - x : x1 - x]
    out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - part[..., 3:]) + part[..., :3] * part[..., 3:]


def screen_on(canvas, frame, light, x, y):
    """Screen a block of RGB light, such as a strip, with its first pixel at x, y."""
    box = frame.cut(y, y + light.shape[0], x, x + light.shape[1])
    if box:
        view = frame.view(canvas, box)
        part = light[box[0] - y : box[1] - y, box[2] - x : box[3] - x]
        _put(view, 1 - (1 - _get(view)) * (1 - part))
