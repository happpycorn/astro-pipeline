"""Comet C/2017 K2 over the summer Milky Way, 2018 to 2022. Version 22 is the adopted picture."""

import csv
import json
import pickle

import cv2
import numpy as np
from astropy.io import fits
from astropy.time import Time
from PIL import Image

from Toolkit import ephemeris, extend, moving
from Toolkit import luminance as tone

# While the inputs are still in the trial folder: --data ~/scratch/c2017k2
FOLDER = "C2017K2"

# --- the comet ----------------------------------------------------------------
SOURCES = ("atlas", "ztf-early", "ztf-late", "others")  # tail/<source>/stamps.pkl
END = "2022-08-03"  # the path ends here
SKIP = ("2018-11-20", "2021-11-20")  # no usable comet
DAYS, SIGMA = 10, 5  # nights this near are averaged and joined. A longer gap stays empty
COLOR = (0.90, 1.0, 1.16)  # assigned, not measured
# The comet became so bright that the two parts need their own curve. Their brightness in the
# picture can therefore not be compared.
SPLIT = "2021-11-25"
PARTS = {"comet-2018-2021": (0.0653, 3140.7911), "comet-2022": (4.0, 40000.0)}  # soft, top
# At 25.8 arcsec per pixel the faint early comet needs a lower start.
FULL = {"comet-2018-2021": (0.03, 3140.7911), "comet-2022": (4.0, 40000.0)}

# --- the sky ------------------------------------------------------------------
CORNER = np.s_[1350:, 3150:]  # where StarNet ran on CTA-FRAM, south of NSNS
LUMA = np.array([0.2126, 0.7152, 0.0722], "f4")
WHITE = 1.36  # BP-RP
SHARE = {"gaia": 0.55, "clouds": 7.0, "lines": 0.25, "stars": 0.05}
HBETA, OIII = 0.2, 2.5  # H-beta follows H-alpha, [OIII] is shown stronger
FLOOR = 0.3  # light cannot be negative: a smooth bend near 0
BRIGHT = 150.0  # rayleigh. Above it line light grows by its logarithm
EVEN = 0.5  # orange looks darker than grey: give half of it back
SATURATION, STAR_SATURATION = 0.95, 0.8
TONE = {
    "hdr": {"levels": [4, 5, 6], "knee": 0.62, "amount": 0.6},
    "lhe": {"radius": 220, "limit": 2.5, "blend": 0.55, "dark": 0.35},
    "clouds": {"limit": 0.14, "gain": 1.3, "dark": 0.15, "star": 0},
}


def day(stamp):
    return Time(stamp.jd, format="jd").iso[:10]


def nights(p):
    """All stamps of the comet, on one light curve and in order of time."""
    out = []
    for name in SOURCES:
        folder = p.data / "tail" / name
        with open(folder / "stamps.pkl", "rb") as f:
            stamps = pickle.load(f)
        if name == "ztf-early":  # zg and zr nights
            with open(folder / "nights.csv") as f:
                gain = {r["date"]: float(r["to_curve"]) for r in csv.DictReader(f)}
            for s in stamps:
                s.data = (s.data * gain[day(s)]).astype("f4")
        out += stamps
    end = Time(END).jd
    out = sorted((s for s in out if s.jd < end and day(s) not in SKIP), key=lambda s: s.jd)
    for s in out:
        s.noise = s.noise or 1.0
    return out


def comet(p, size="small"):
    """Two layers of the comet, true position and true size. Option: full."""
    folder = "full" if size == "full" else "final"
    header = json.loads((p.data / folder / "wcs.json").read_text())
    frame = moving.Frame(header)
    pixel = 72 * 4500 / header["NAXIS1"]
    track = ephemeris.horizons(
        "C/2017 K2", "2018-03-10", "2022-08-20", cache=p.data / "final" / "k2.txt"
    )
    stamps = moving.filled(nights(p), DAYS, SIGMA)
    print(len(stamps), "images on", len({day(s) for s in stamps}), "dates")
    split = Time(SPLIT).jd
    for i, (name, (soft, top)) in enumerate((FULL if size == "full" else PARTS).items()):
        part = [s for s in stamps if (s.jd >= split) == bool(i)]
        part = moving.averaged([moving.coarser(s, 0.77 * pixel) for s in part], DAYS, SIGMA)
        scale = {**moving.levels(part, frame, 1.0, track=track), "soft": soft, "top": top}
        out = np.zeros((header["NAXIS2"], header["NAXIS1"], 3), "f4")
        moving.ribbon(
            out,
            frame,
            track,
            part,
            1.0,
            scale,
            DAYS,
            fine=1.0,
            color=COLOR,
            workers=4,
            spread=(0.8 if size == "full" else 0.0) / frame.unit,
        )
        p.work.mkdir(parents=True, exist_ok=True)
        np.save(p.work / f"{name}{'-full' if size == 'full' else ''}.npy", out.astype("f2"))
        print(name, len(part), "images", flush=True)


def layers(p):
    """Continuum, H-alpha, [OIII], [SII]: NSNS, and other surveys south of its edge. Linear."""
    d = p.data / "final"

    def nsns(band):
        return np.ascontiguousarray(
            fits.getdata(d / "mosaic" / f"{band}.fits").squeeze()[::-1].astype("f4")
        )

    ours = {b: nsns(b) for b in ("vc", "halpha", "oiii", "sii")}
    inside = np.load(d / "dist.npy")  # extend.distance of the NSNS mosaic
    fram = np.full(inside.shape, np.nan, "f4")
    fram[CORNER] = np.load(d / "net" / "starless.npy")
    # CTA-FRAM lost the broad Milky Way with its sky, so Gaia gives everything above 64 pixels.
    fram = extend.structure(fram, 64)
    gaia = enlarge(extend.blur(np.load(d / "gaia" / "colour.npz")["g"], 15), inside.shape)
    gaia /= np.median(gaia)
    shassa = np.load(d / "shassa.npy") / 10  # rayleigh

    def join(name, others, **more):
        whole, report = extend.extend(ours[name], others, inside, **more)
        print(name, np.round(report["factors"], 3), "r", round(report["r"], 3), flush=True)
        return whole

    cloud = join("vc", [fram, gaia], shapes=True)
    ha = join("halpha", [shassa])
    # No survey has these lines in the corner. There they are estimated from H-alpha.
    o3, s2 = join("oiii", [ha]), join("sii", [ha])
    p.work.mkdir(parents=True, exist_ok=True)
    np.save(p.work / "layers.npy", np.stack([cloud, ha, o3, s2]))


def enlarge(a, shape):
    return cv2.resize(a.astype("f4"), shape[::-1], interpolation=cv2.INTER_CUBIC)


def star_light(linear):
    """Brightness from the sum of the bands, colour from R/B alone, on the line of real stars."""
    y = extend.blur(linear @ np.array([0.3, 0.45, 0.25], "f4"), 0.6)
    y = np.maximum(1.5 * y - 9, 0) * SHARE["stars"]
    c = extend.blur(np.maximum(linear, 0), 1.3)
    t = 2.5 * np.log10((c[..., 0] + 1.5) / (c[..., 2] + 1.5))  # magnitudes, 0 is the Sun
    t = np.clip(t, -1.1, 2.0)
    t, k = np.where(t < 0, 0.6 * t, t), np.where(t < 0, 0.33, 0.43)
    hue = np.stack([10 ** (0.4 * k * t), np.ones_like(t), 10 ** (-0.4 * (1 - k) * t)], -1)
    hue = hue.astype("f4")
    hue /= (hue @ LUMA)[..., None]
    strength = STAR_SATURATION * (y / (y + 0.3))[..., None]
    out = 0.196 * np.arcsinh(0.3 * y)[..., None] * (1 + strength * (hue - 1))
    return np.clip(out / np.maximum(out.max(-1), 1)[..., None], 0, 1)


def picture(p):
    """Colour, tone, stars and comet. One rule for the whole frame."""
    d = p.data / "final"
    cloud, ha, o3, s2 = np.load(p.work / "layers.npy")
    cloud = 0.5 * (cloud + np.sqrt(cloud * cloud + FLOOR**2))
    o3 = cv2.medianBlur(np.ascontiguousarray(o3), 3)  # specks of one pixel, left by stars
    ha, o3, s2 = np.maximum(ha, 0.1), np.maximum(o3, 0), np.maximum(s2, 0)
    bent = BRIGHT * (1 + np.log(np.maximum(ha / BRIGHT, 1)))
    slow = np.where(ha > BRIGHT, bent, ha) / ha  # one factor for all three lines
    ha, o3, s2 = ha * slow, o3 * slow, s2 * slow
    # The light of the unresolved stars and its colour, from the Gaia flux maps.
    z = np.load(d / "gaia" / "colour.npz")
    light = enlarge(extend.blur(z["g"], 6) * 1.23e-6 / 1.8, ha.shape)
    hue = enlarge(extend.blur(z["bprp"], 6) - WHITE, ha.shape)
    tint = [10 ** (0.4 * 0.55 * hue), np.ones_like(hue), 10 ** (-0.4 * 0.78 * hue)]
    hb, o3 = HBETA * ha, OIII * o3
    rgb = (SHARE["gaia"] * light + SHARE["clouds"] * cloud)[..., None] * np.stack(tint, -1)
    rgb += SHARE["lines"] * np.stack([ha + s2, 0.35 * hb + 0.8 * o3, hb + 0.7 * o3], -1)
    rgb -= np.percentile(rgb[::5, ::5], 1, axis=(0, 1)).astype("f4")  # darkest sky is neutral
    top = np.maximum(rgb.max(-1), 1e-3)
    ratio = 1 - SATURATION * (top[..., None] - rgb) / (top[..., None] + 0.6)
    v = (0.055 + 0.196 * np.arcsinh(0.3 * top)).astype("f4")
    q = ratio @ LUMA
    ratio *= (np.median(q[::5, ::5]) / q)[..., None] ** EVEN
    del rgb, tint, light, hue, top
    use = {k: {**tone.SETTINGS[k], **changes} for k, changes in TONE.items()}
    v = tone.lhe(tone.hdr(v, use["hdr"]), use["lhe"])
    v = tone.clouds(v, v, use["clouds"])
    stars = star_light(np.load(d / "starlin.npy").astype("f4"))
    out = 1 - (1 - np.clip(v[..., None] * ratio, 0, 1)) * (1 - stars)
    save(p.work / "k2-sky.png", out)
    for name in PARTS:
        out = 1 - (1 - out) * (1 - np.load(p.work / f"{name}.npy").astype("f4").clip(0, 1))
    save(p.work / "k2.png", out)


def save(path, a):
    Image.fromarray(np.uint8(a.clip(0, 1) * 255 + 0.5)).save(path)


STEPS = (comet, layers, picture)
