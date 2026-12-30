"""One exposure to a star-free image of the object: north up, east left, core in the middle.

The output is a FITS file with three planes of the same shape:

  SCI     signed linear flux per pixel at zero point settings.ZEROPOINT, sky at zero.
          NaN where nothing was observed
  WEIGHT  0 to 1. Falls softly to 0 at masked pixels and at chip edges
  MASK    why a pixel has no weight, bits listed in masks.MEANING

No pixel is ever estimated. Use np.where(w > 0, image, 0) * w. The header of SCI is described
in HEADER.
"""

import time
import warnings
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS, FITSFixedWarning
from scipy.ndimage import map_coordinates

from Toolkit.color import smoothstep
from Toolkit.repair import enclosed, grow
from telescopes.ztf import masks, settings, sky, subtract
from telescopes.ztf.subtract import blur, spread

HEADER = {
    "DATE-OBS": "middle of the exposure, UTC",
    "OBSJD": "middle of the exposure, Julian date",
    "FILTER": "ZTF filter code",
    "EXPOSURE": "name of the exposure",
    "MAGZP": "magnitude of 1 unit",
    "PREDRA": "predicted RA, deg",
    "PREDDEC": "predicted Dec, deg",
    "COREFIT": "T: centred on the measured core, F: on the prediction",
    "DCOREE": "measured minus predicted core, arcsec east",
    "DCOREN": "measured minus predicted core, arcsec north",
    "CORESNR": "signal to noise within 5 arcsec",
    "CORERAD": "radius of the area that was kept out of the sky fit, arcsec",
    "NOISE": "noise per pixel before resampling, in units of SCI",
    "SBLIM": "3 sigma in 10 x 10 arcsec, measured, mag per square arcsec",
    "SKYORDER": "0 constant, 1 plane",
    "SKYERR": "formal error of the sky at the core",
    "REFSCALE": "flux of the exposure over the reference after both zero points",
    "PRESMTH": "sigma of the blur put on the exposure, pixels",
    "KERSTARS": "stars used for the kernel",
    "SEEING": "FWHM of the exposure before that blur, arcsec",
    "RIPPLE": "large-scale unevenness over pure noise, 1 is perfect",
    "COVER": "mean weight within the object area",
    "COREOK": "mean weight within 5 arcsec",
    "GHOST": "part of the object area that ZTF marks as ghost or halo",
    "TRAILS": "lines removed",
    "TAILLINE": "lines that end at the core and were kept",
    "HASMASK": "a ZTF mask was used",
    "SELFREF": "the reference includes exposures of the same time",
    "REFILL": "part of the object area filled from another exposure",
    "SCORE": "quality, 0 to 1",
    "FLAGS": "problems found",
}


def read(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        a, h = fits.getdata(path, header=True)
        return a.astype("f4"), h, WCS(h)


def find_core(d, ok, sigma, at, reach):
    """Centre of the brightest smooth peak near `at` (y, x), and its signal to noise."""
    y, x = np.mgrid[: d.shape[0], : d.shape[1]]
    near = np.hypot(y - at[0], x - at[1])
    if not ok[near < reach].any():
        return at, 0.0
    a, solid = masks.smooth(d, ok, 2.0)
    ring = ok & (near > 4 * reach) & (near < 6 * reach)
    base = float(np.median(d[ring])) if ring.sum() > 50 else 0.0
    a = np.where((near < reach) & (solid > 0.3), a, -np.inf)
    cy, cx = np.unravel_index(a.argmax(), a.shape)
    value = np.where(ok, d - base, 0)
    for _ in range(8):
        w = np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * 2.5**2)) * value
        w = np.where(np.hypot(y - cy, x - cx) < 6, w, 0)
        total = w.sum()
        if total <= 0:
            return at, 0.0
        # Twice the step, because the window halves the shift of a source as wide as itself.
        sy, sx = 2 * ((w * (y - cy)).sum() / total), 2 * ((w * (x - cx)).sum() / total)
        cy, cx = cy + np.clip(sy, -2, 2), cx + np.clip(sx, -2, 2)
        if np.hypot(cy - at[0], cx - at[1]) > reach + 2:
            return at, 0.0
        if np.hypot(sy, sx) < 0.01:
            break
    use = ok & (np.hypot(y - cy, x - cx) < 5)
    snr = value[use].sum() / (sigma * np.sqrt(max(use.sum(), 1)))
    return (float(cy), float(cx)), float(snr)


def north_up(ra, dec, half, pixel):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra, dec]
    w.wcs.crpix = [half + 1, half + 1]
    w.wcs.cdelt = [-pixel / 3600, pixel / 3600]
    w.wcs.radesys = "ICRS"
    return w


def taper(bad, width):
    """0 at the bad pixels, 1 from `width` pixels on, smooth between."""
    far = cv2.distanceTransform((~bad).astype("uint8"), cv2.DIST_L2, 5)
    return smoothstep(np.clip((far - 0.5) / (width - 0.5), 0, 1)).astype("f4")


def score(info):
    """One number for a night's choice. Coverage and an intact core matter most.

    A ripple up to 1.5 is normal. Star leftovers, ghosts and bands raise it. The ghosts of the
    ZTF mask count little, because most of them turn out to be subtracted well.
    """
    rough = info["RIPPLE"] if np.isfinite(info["RIPPLE"]) else 10
    value = info["COVER"] * info["COREOK"] * (1 - 0.2 * info["GHOST"])
    value /= 1 + (max(rough - 1.5, 0) / 2) ** 2
    return float(value)


def flags(info):
    """Names of the problems. WIDE: the object seems to cover half of the frame, so it does, or
    a ghost has joined it. Compare CORERAD with the nights before and after.
    """
    out = {
        "EDGE": info["edge"] > 0.05,
        "CORE": info["COREOK"] < 0.7,
        "HOLES": info["COVER"] < 0.7 and info["edge"] <= 0.05,
        "UNEVEN": not info["RIPPLE"] < 3,
        "GHOST": info["GHOST"] > 0.2,
        "WIDE": info["part"] > 0.45,
        "TRAIL": info["TRAILS"] > 0,
        "SKY": info["uncertain"],
        "FAINT": not info["COREFIT"],
        "KERNEL": info["KERSTARS"] < 8,
    }
    return ",".join(k for k, bad in out.items() if bad)


def process(sci, ref, radec, jd=None, msk=None, half=None, radius=settings.OBJECT_ARCSEC):
    """Clean one exposure. Returns image, weight, mask, WCS and the header values.

    sci, ref, msk: files. radec: predicted place in degrees. half: half width of the output
    in pixels, from the size of the cutout by default. radius: arcsec around the core that is
    always kept out of the sky fit. A larger object is found by itself.
    """
    a, h, w = read(sci)
    b, k, v = read(ref)
    unit, unit_ref = (10 ** (0.4 * (settings.ZEROPOINT - q["MAGZP"])) for q in (h, k))
    pixel = float(np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))) * 3600
    limit = settings.SATURATED * h["SATURATE"]
    hot = masks.saturated(a, limit)
    bad = np.zeros(a.shape, bool)
    ghost = np.zeros(a.shape, bool)
    track = np.zeros(a.shape, bool)
    if msk is not None:
        m = fits.getdata(msk)
        if m.shape != a.shape:
            raise ValueError(f"The mask has another shape: {msk}")
        bad = masks.bits(m, settings.BAD_BITS)
        ghost = masks.bits(m, settings.GHOST_BITS)
        track = grow(masks.bits(m, [settings.TRACK_BIT]), 4)

    r = subtract.on_grid(b, v, w, a.shape)
    seen = np.isfinite(a)
    have_ref = np.isfinite(r)
    # Holes of the reference are saturated stars if they are small, else missing coverage.
    n, label, stats, _ = cv2.connectedComponentsWithStats((~have_ref).astype("uint8"))
    big = np.isin(label, 1 + np.flatnonzero(stats[1:, 4] > 0.01 * a.size))
    hot |= grow(~have_ref & ~big, 4)
    hot |= masks.saturated(np.where(have_ref, r, np.nan), settings.SATURATED * k["SATURATE"])
    outside = ~seen | grow(big, settings.KERNEL_HALF)
    ok = ~(outside | hot | bad | track)
    if ok.mean() < 0.05:
        raise ValueError("Almost no pixel has both an exposure and a reference")

    s = np.where(seen, a, np.nanmedian(a)) * unit
    r = np.where(have_ref, r, np.nanmedian(r)) * unit_ref
    r -= np.median(r[ok])
    fwhm, fwhm_ref = h["SEEING"], k["MEDFWHM"] * 3600 * abs(k["CD1_1"]) / pixel
    soften = subtract.sharpen_limit(fwhm, fwhm_ref)
    if soften:
        s = blur(s, soften)
    raw = subtract.sky_noise(a * unit, ok)
    sigma = subtract.sky_noise(s, ok)
    gain = h["GAIN"] / unit

    px, py = w.all_world2pix(radec[0], radec[1], 0)
    guess = (float(py), float(px))
    yy, xx = np.ogrid[: a.shape[0], : a.shape[1]]
    far = np.hypot(yy - guess[0], xx - guess[1])
    if not (0 <= guess[0] < a.shape[0] and 0 <= guess[1] < a.shape[1]):
        raise ValueError("The object is outside the cutout")
    top = min(limit * unit, settings.SATURATED * k["SATURATE"] * unit_ref) * 0.7
    places = subtract.stars(r, ok, far < 30 / pixel, top, subtract.sky_noise(r, ok))
    # A larger last term gives bright cores less say and leaves 10 percent of every peak.
    var = sigma**2 + np.maximum(r, 0) / gain + (0.005 * r) ** 2
    kernel = subtract.fit(r, s, var, places)
    model = kernel.apply(r.astype("f4"))
    d = (s - model).astype("f4")
    d -= np.median(d[ok])

    # Star light that the kernel cannot match, as a part of the star. Measured, not assumed.
    wide, _ = masks.smooth(d, ok, 8.0)
    on = ok & (model > 30 * sigma) & (far > 30 / pixel)
    miss = float(np.clip(spread(((d - wide) / np.maximum(model, 1e-6))[on]), 0.01, 0.3))
    if on.sum() < 50:
        miss = 0.05
    noise = np.sqrt(sigma**2 + np.maximum(model, 0) / gain + (miss * model) ** 2).astype("f4")

    core, snr = find_core(d, ok, raw, guess, settings.SEARCH_ARCSEC / pixel)
    fitted = snr > settings.CORE_SIGMA
    if not fitted:
        core = guess
    r_core = settings.CORE_ARCSEC / pixel
    leftover = masks.outliers(d, ok, noise, core, r_core)
    leftover |= masks.halos(d, ok & ~leftover, hot, core, r_core)
    # Islands within a masked area, such as the flat inside of a bleeding column.
    leftover |= enclosed(ok & ~leftover, 500) & (np.hypot(yy - core[0], xx - core[1]) > r_core)
    calm = ok & ~leftover & (noise < 3 * sigma)
    back, body, record = sky.level(d, calm, core, radius / pixel)
    other = masks.stray(d - back, calm, body)
    leftover |= other
    calm &= ~other
    lines, found = masks.trails(d - back, calm, sigma, core, body, radius / pixel)
    if lines.any() or other.any():
        calm &= ~lines
        back, body, record = sky.level(d, calm, core, radius / pixel)
    track |= lines
    d = d - back

    # Everything onto the output grid.
    ra, dec = (float(q) for q in w.all_pix2world(core[1], core[0], 0))
    east = (ra - radec[0] + 180) % 360 - 180
    offset = east * 3600 * np.cos(np.radians(dec)), (dec - radec[1]) * 3600
    out_pixel = settings.PIXEL_ARCSEC
    half = half or int(round(max(a.shape) * pixel / out_pixel / 2))
    grid = north_up(ra, dec, half, out_pixel)
    shape = (2 * half + 1,) * 2
    # NaN only where the chip did not see anything. Masked pixels keep their value here so
    # that the interpolation next to them stays clean, and get no weight below.
    image = subtract.on_grid(np.where(seen, d, np.nan), w, grid, shape)
    image *= (out_pixel / pixel) ** 2
    gx, gy = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    x, y = w.all_world2pix(*grid.all_pix2world(gx.ravel(), gy.ravel(), 0), 0)
    at = [y.reshape(shape), x.reshape(shape)]

    def carry(plane, outer=0.0, order=1):
        return map_coordinates(plane.astype("f4"), at, order=order, cval=outer)

    edge = (carry(outside, 1.0) > 0.01) | ~np.isfinite(image)
    code = np.zeros(shape, "uint8")
    for bit, plane in (
        (masks.SATURATED, hot),
        (masks.BAD, bad),
        (masks.OUTLIER, leftover),
        (masks.TRAIL, track),
    ):
        code[carry(plane) > 0.01] |= bit
    rim = np.pad(edge, 1, constant_values=True)
    soft = taper(rim, settings.EDGE_TAPER)[1:-1, 1:-1]
    weight = soft * taper(code > 0, settings.SPOT_TAPER)
    # Star leftovers count against the sky noise, or against the object where it is brighter.
    glow, _ = masks.smooth(d, calm, 4.0)
    scale = sigma**2 + (0.1 * np.where(body, np.maximum(glow, 0), 0)) ** 2
    weight *= np.clip(carry(scale / (scale + noise**2 - sigma**2)), 0, 1)
    code[edge] |= masks.OUTSIDE
    weight[code > 0] = 0

    r_out = np.hypot(gx - half, gy - half) * out_pixel
    mine = carry(body, order=0) > 0.5
    # The area is cut where the frame ends, so count the missing part of its disk too.
    size = np.sqrt(max((mine & ~edge).sum(), 1) / np.pi) * out_pixel
    area = r_out < max(size, radius / 2)
    info = {
        "PREDRA": radec[0],
        "PREDDEC": radec[1],
        "COREFIT": bool(fitted),
        "DCOREE": offset[0],
        "DCOREN": offset[1],
        "CORESNR": snr,
        "CORERAD": size,
        "NOISE": raw,
        "SKYORDER": record["order"],
        "SKYERR": record["error"],
        "REFSCALE": kernel.scale,
        "PRESMTH": soften,
        "KERSTARS": kernel.stars,
        "SEEING": fwhm * pixel,
        "RIPPLE": masks.ripple(d, calm & ~body, raw),
        "COVER": float(weight[area].mean()),
        "COREOK": float(weight[r_out < 5].mean()),
        "GHOST": float((carry(ghost)[area] > 0.5).mean()),
        "TRAILS": sum(not q["tail"] for q in found) + int(track.any() and not lines.any()),
        "TAILLINE": sum(q["tail"] for q in found),
        "HASMASK": msk is not None,
        "REFILL": 0.0,
        "SBLIM": surface_limit(d, calm & ~body, pixel),
        "MAGZP": settings.ZEROPOINT,
        "edge": float((soft[area] < 0.5).mean()),
        "miss": miss,
        "part": float((mine & ~edge).sum() / max((~edge).sum(), 1)),
        "uncertain": record["uncertain"],
    }
    jd = jd or h["OBSJD"] + h.get("EXPOSURE", h.get("EXPTIME", 30.0)) / 172800
    info["OBSJD"] = float(jd)
    info["DATE-OBS"] = Time(jd, format="jd").isot
    info["SELFREF"] = bool(k.get("JDSTART", 0) - 0.02 <= jd <= k.get("JDEND", 0) + 0.02)
    info["FLAGS"] = flags(info)
    info["SCORE"] = score(info)
    return image.astype("f4"), weight.astype("f4"), code, grid, info


def surface_limit(d, ok, pixel, arcsec=10.0):
    """Measured 3 sigma limit in square boxes, mag per square arcsec."""
    n = round(arcsec / pixel)
    a = spread(sky.blocks(d, ok, n)) / pixel**2
    return float(settings.ZEROPOINT - 2.5 * np.log10(3 * a)) if a > 0 else 0.0


def write(path, image, weight, code, grid, info, exposure="", band=""):
    head = grid.to_header()
    info = {**info, "EXPOSURE": exposure, "FILTER": band}
    for key, text in HEADER.items():
        value = info[key]
        if isinstance(value, float):
            value = round(value, 6) if np.isfinite(value) else -1.0
        head[key] = (value, text[: max(0, 45)])
    plain = {f"BIT{int(np.log2(b))}": t for b, t in masks.MEANING.items()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    fits.HDUList(
        [
            fits.PrimaryHDU(),
            fits.ImageHDU(image, head, "SCI"),
            fits.ImageHDU(weight, grid.to_header(), "WEIGHT"),
            fits.ImageHDU(code, fits.Header(plain), "MASK"),
        ]
    ).writeto(part, overwrite=True)
    part.replace(path)
    return path


def run_one(job):
    """Clean and write one exposure in a process of a pool. Returns a row of the report.

    job: a row of the chosen table, its files, the output path and the radius.
    """
    cv2.setNumThreads(1)
    row, files, out, radius = job
    begin = time.time()
    try:
        mask = files["msk"] if files["msk"].exists() else None
        # The cutouts differ by a pixel, the outputs of one night must not.
        half = round(row.size * 1800 / settings.PIXEL_ARCSEC)
        got = process(
            files["sci"], files["ref"], (row.ra, row.dec), msk=mask, half=half, radius=radius
        )
        write(out, *got, row.name, row.filtercode)
        info = got[-1]
    except Exception as problem:  # One damaged file must not stop hundreds of others.
        info = {"SCORE": 0.0, "FLAGS": "ERROR", "error": f"{type(problem).__name__}: {problem}"}
    return {"name": row.name, "nid": row.nid, **info, "seconds": round(time.time() - begin, 2)}
