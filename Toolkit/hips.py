"""Sky surveys published as HiPS tiles: which tiles a frame needs, download, one mosaic.

A survey is a `Survey` with a table of `Band`s, see telescopes/nsns and telescopes/fram. The
tiles are 512 pixels wide, on an ICRS HEALPix grid with nested numbers. The mosaic lies on any
celestial WCS and keeps the linear signed values of the tiles.

A position on the sphere is written as base face (0-11) and two fractions of that face: `a`
grows to the north-east and `b` to the north-west. Tiles and their pixels divide the face
evenly, so one fraction gives both. Tiles are kept as [a, b] arrays. The nested numbers
interleave the bits of a (even) and b (odd).

Each mosaic pixel is the mean of many samples inside it. A sample is a bilinear value of a tile
that carries one more pixel from its neighbours on every side, so nothing changes at a tile
edge. HEALPix pixels all have the same area, which makes the mean a surface brightness in the
unit of the tiles. PNG bands are averaged as they are stored, in display values.
"""

import argparse
import io
import json
import math
import os
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests
from astropy.coordinates import ICRS, SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import wcs_to_celestial_frame
from astropy_healpix import HEALPix
from PIL import Image

# Two CDS hosts with the same files. Both drop requests at times.
HOSTS = ("https://alasky.cds.unistra.fr", "https://alaskybis.cds.unistra.fr")
CONNECTIONS = 4
DOWNLOAD_RETRIES = 8
DOWNLOAD_TIMEOUT = 40
RETRY_WAIT_SEC = 2  # Multiplied by the number of the attempt.
ABSENT = "absent.json"  # Tiles that the survey does not have, one list per band folder

TILE_BITS = 9
TILE = 1 << TILE_BITS
SIDE = TILE + 2

# Samples lie at most this many tile pixels apart, and a pixel needs this share of observed
# samples to count as covered.
SAMPLE_SPACING = 0.5
MIN_COVERAGE = 0.5
BLOCK_SAMPLES = 640  # Side of a block, one per thread, in samples. Sets the memory in use.
CACHE_MB = 400  # Tiles kept in memory, all threads together

# Interpolating directions between nodes this far apart errs by less than 0.06 arcsec.
NODE_STEP = np.radians(5 / 60)


def read_header(path):
    """Frame header from a JSON file, a FITS image or a text header."""
    path = Path(path)
    if path.suffix == ".json":
        return fits.Header(json.loads(path.read_text()))
    if path.suffix in (".hdr", ".txt"):
        return fits.Header.fromtextfile(path)
    with fits.open(path) as h:
        return next(x.header for x in h if x.header.get("NAXIS", 0) >= 2).copy()


class Frame:
    """Celestial WCS and size of the output image."""

    def __init__(self, header):
        header = fits.Header(header)
        self.wcs = WCS(header).celestial
        self.shape = int(header["NAXIS2"]), int(header["NAXIS1"])
        self.sky = wcs_to_celestial_frame(self.wcs)

    def vectors(self, x, y):
        """ICRS unit vectors at zero-based pixels, NaN outside the projection."""
        x, y = np.broadcast_arrays(np.asarray(x, "f8"), np.asarray(y, "f8"))
        lon, lat = self.wcs.all_pix2world(x.ravel(), y.ravel(), 0)
        if not isinstance(self.sky, ICRS):
            c = SkyCoord(lon, lat, unit="deg", frame=self.sky).icrs
            lon, lat = c.ra.deg, c.dec.deg
        lon, lat = np.radians(lon), np.radians(lat)
        v = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        return v.reshape(3, *x.shape)

    def pixel_size(self):
        """Radians per pixel at the smallest of nine places in the frame."""
        y, x = np.meshgrid(*(np.linspace(0, n - 1, 3) for n in self.shape), indexing="ij")
        v = self.vectors(x, y)
        steps = [self.vectors(x + dx, y + dy) - v for dx, dy in ((1, 0), (0, 1))]
        return float(np.nanmin(np.linalg.norm(steps, axis=1)))


def spread(v):
    """Move bit k to bit 2k."""
    v = np.asarray(v, "i8")
    return sum(((v >> k) & 1) << 2 * k for k in range(16))


def gather(v):
    """Move bit 2k to bit k and drop the odd bits."""
    v = np.asarray(v, "i8")
    return sum(((v >> 2 * k) & 1) << k for k in range(16))


def faces(x, y, z):
    """Base face and the fractions a, b in [0, 1) of ICRS unit vectors."""
    turn = np.arctan2(y, x) * (2 / np.pi)
    turn = np.where(turn < 0, turn + 4, turn)
    turn = np.where(turn >= 4, 0, turn)  # Tiny negative angles round up to 4.
    # Belt between the polar caps.
    p, q = 0.5 + turn - 0.75 * z, 0.5 + turn + 0.75 * z
    ip, iq = np.floor(p), np.floor(q)
    face = np.where(ip == iq, ip % 4 + 4, np.where(ip < iq, ip, iq + 8))
    a, b = q - iq, 1 - (p - ip)
    cap = np.abs(z) > 2 / 3
    if cap.any():
        quarter, north = np.floor(turn[cap]), z[cap] > 0
        # hypot keeps full precision next to the pole, unlike 1 - |z|.
        size = np.hypot(x[cap], y[cap]) * np.sqrt(3 / (1 + np.abs(z[cap])))
        p = (turn[cap] - quarter) * size
        q = size - p
        face[cap] = np.where(north, quarter, quarter + 8)
        a[cap] = np.where(north, 1 - q, p)
        b[cap] = np.where(north, 1 - p, q)
    top = np.nextafter(1, 0)
    return face, np.clip(a, 0, top), np.clip(b, 0, top)


def numbers(v, order):
    """Nested tile numbers of unit vectors [3, ...]."""
    v = v[:, np.isfinite(v).all(axis=0)]
    face, a, b = faces(*v)
    n = 1 << order
    return (
        (face.astype("i8") << 2 * order)
        + spread((a * n).astype("i8"))
        + 2 * spread((b * n).astype("i8"))
    )


def tiles(header, order, margin=2):
    """Sorted numbers of all tiles that the frame touches.

    A tile either crosses the outline or lies inside. The outline is followed every half
    pixel, `margin` pixels outside the frame, so a tile that only pokes in with a corner is
    found too. A grid of a quarter tile finds those inside.
    """
    frame = Frame(header)
    (ny, nx), found = frame.shape, set()
    x0, y0, x1, y1 = -0.5 - margin, -0.5 - margin, nx - 0.5 + margin, ny - 0.5 + margin
    x, y = np.arange(x0, x1 + 0.5, 0.5), np.arange(y0, y1 + 0.5, 0.5)
    for px, py in ((x, y0), (x, y1), (x0, y), (x1, y)):
        found.update(np.unique(numbers(frame.vectors(px, py), order)).tolist())
    side = np.sqrt(np.pi / 3) / (1 << order)
    step = max(side / 4 / frame.pixel_size(), 0.5)
    x, y = (np.linspace(lo, hi, int((hi - lo) / step) + 2) for lo, hi in ((x0, x1), (y0, y1)))
    for part in np.array_split(y, max(1, len(x) * len(y) // 1_000_000)):
        found.update(np.unique(numbers(frame.vectors(x, part[:, None]), order)).tolist())
    return sorted(found)


def border(tile, order):
    """Pixels around a tile, across the edges of the base faces as well.

    Returns [a, b] places in an array with one more pixel on each side, and the tile and
    [a, b] place that each one comes from. At the eight points where only three base faces
    meet, a corner has no pixel and is left out.
    """
    pixels = HEALPix(TILE << order, order="nested")
    k, zero, last = np.arange(TILE), np.zeros(TILE, "i8"), np.full(TILE, TILE - 1)
    ends = np.array([0, TILE - 1])
    # Edge pixels, their outward step, and its index in the clockwise list from south-west.
    edges = [(zero, k, -1, 0, 0), (k, last, 0, 1, 2), (last, k, 1, 0, 4), (k, zero, 0, -1, 6)]
    corners = [(0, 1, -1, 1, 1), (1, 1, 1, 1, 3), (1, 0, 1, -1, 5), (0, 0, -1, -1, 7)]
    edges += [(ends[[i]], ends[[j]], *rest) for i, j, *rest in corners]
    places, sources = [], []
    for a, b, da, db, way in edges:
        inside = (int(tile) * TILE * TILE) + spread(a) + 2 * spread(b)
        with np.errstate(invalid="ignore"):  # The missing corners
            sources.append(np.asarray(pixels.neighbours(inside))[way])
        places.append(np.stack([a + da + 1, b + db + 1]))
    places, sources = np.concatenate(places, axis=1), np.concatenate(sources)
    places, sources = places[:, sources >= 0], sources[sources >= 0]
    low = sources % (TILE * TILE)
    return places, sources // (TILE * TILE), np.stack([gather(low), gather(low >> 1)])


@dataclass(frozen=True)
class Band:
    kind: str  # File type of the tiles, fits or png
    order: int  # Finest order on the server. Order 5 has 12.9 arcsec per pixel, order 6 has 6.44
    linear: bool  # False for finished 8-bit pictures with a tone curve
    stars: str  # What the survey did to the stars
    unit: str = ""  # Empty where the survey gives none
    resolution: float = 0  # Usable resolution in arcsec where known, coarser than the pixels
    release: str = ""


@dataclass(frozen=True)
class Survey:
    path: str  # Folder on the hosts, with {band} and {release}
    credit: str  # Goes into every mosaic
    bands: dict

    def release(self, band):
        return self.bands[band].release.replace("_", ".")

    def credits(self, band):
        return self.credit.format(release=self.release(band))


class Source:
    """One band of a survey at one order, and its folder of tiles."""

    def __init__(self, survey, band, folder, order=None):
        if band not in survey.bands:
            raise ValueError(f"No band {band}. Choose from {', '.join(survey.bands)}")
        self.survey, self.band, self.info = survey, band, survey.bands[band]
        finest = self.info.order
        self.order = finest if order is None else order
        if not 0 <= self.order <= finest:
            raise ValueError(f"{band} has no order {self.order}, the finest is {finest}")
        # `vc`, or `halpha-o5` for an order below the finest one
        self.folder = Path(folder) / (band if self.order == finest else f"{band}-o{self.order}")

    def path(self, tile):
        return self.folder / f"Npix{tile}.{self.info.kind}"

    def url(self, host, tile):
        base = self.survey.path.format(band=self.band, release=self.info.release)
        group = tile // 10000 * 10000
        return f"{host}/{base}/Norder{self.order}/Dir{group}/Npix{tile}.{self.info.kind}"

    def absent(self):
        """Tiles that the servers have said they do not have."""
        path = self.folder / ABSENT
        return set(json.loads(path.read_text())) if path.exists() else set()

    def missing(self, tiles):
        """Those of `tiles` that are neither on disk nor known to be absent."""
        gone = self.absent()
        return [t for t in tiles if t not in gone and not self.path(t).exists()]


def checked(content, kind):
    """The tile as it should be stored. Raises for an error page or half a file.

    FITS tiles in double precision are stored in single precision, half the size.
    """
    if kind == "png":
        with Image.open(io.BytesIO(content)) as im:
            im.load()
            shape = im.size
    else:
        with fits.open(io.BytesIO(content)) as h:
            data, head = h[0].data, h[0].header
            shape = data.shape
            if data.dtype.itemsize == 8:
                for key in ("BSCALE", "BZERO", "BLANK"):
                    head.remove(key, ignore_missing=True)
                out = io.BytesIO()
                fits.PrimaryHDU(data.astype("f4"), head).writeto(out)
                content = out.getvalue()
    if shape != (TILE, TILE):
        raise ValueError(f"a tile of {shape} pixels")
    return content


def fetch(session, source, tile, hosts=HOSTS):
    """Get one tile. Returns the bytes received, or None when the survey has no such tile.

    A 404 has to be said twice, by either host, because the other one may be down.
    """
    denied, problem = 0, ""
    for attempt in range(DOWNLOAD_RETRIES):
        try:
            url = source.url(hosts[attempt % len(hosts)], tile)
            r = session.get(url, timeout=DOWNLOAD_TIMEOUT)
            if r.status_code == 404:
                denied += 1
                if denied == 2:
                    return None
                continue
            r.raise_for_status()
            content = checked(r.content, source.info.kind)
            path = source.path(tile)
            part = path.with_name(path.name + ".part")
            part.write_bytes(content)
            os.replace(part, path)
            return len(r.content)
        except requests.RequestException as e:
            problem = f"{type(e).__name__}: {str(e)[:120]}"
        except (ValueError, TypeError, AttributeError, SyntaxError, OSError) as e:
            # What Pillow and astropy raise for broken files. A full disk ends here as well.
            problem = f"unusable answer: {str(e)[:120]}"
        if attempt < DOWNLOAD_RETRIES - 1:
            time.sleep(RETRY_WAIT_SEC * (attempt + 1))
    raise ConnectionError(problem or "one answer said there is no such tile")


def download(survey, bands, tiles, folder, order=None, connections=CONNECTIONS):
    """Get the tiles of each band that `folder` does not hold yet.

    `order` None takes the finest order. Tiles are numbered per order, so bands with
    different finest orders need separate calls. Returns {"files", "bytes",
    "missing": {band: tiles the survey lacks}, "failed": {band: {tile: why}}}.
    """
    sources = [Source(survey, b, folder, order) for b in bands]
    if len({s.order for s in sources}) > 1:
        raise ValueError("These bands have different finest orders. Give the order")
    known = {s.band: s.absent() for s in sources}
    report = {"files": 0, "bytes": 0}
    report["missing"] = {b: sorted(known[b] & set(tiles)) for b in bands}
    report["failed"] = {b: {} for b in bands}
    for source in sources:
        source.folder.mkdir(parents=True, exist_ok=True)
    jobs = [(s, int(t)) for s in sources for t in s.missing(tiles)]
    print(f"{len(jobs)} tiles to download", flush=True)
    local, start = threading.local(), time.time()

    def run(job):
        if not hasattr(local, "session"):
            local.session = requests.Session()
        try:
            return fetch(local.session, *job)
        except ConnectionError as e:
            return e

    with ThreadPoolExecutor(connections) as pool:
        for i, ((source, tile), got) in enumerate(zip(jobs, pool.map(run, jobs)), 1):
            band = source.band
            if got is None:
                report["missing"][band].append(tile)
                known[band].add(tile)
                (source.folder / ABSENT).write_text(json.dumps(sorted(known[band])))
            elif isinstance(got, Exception):
                report["failed"][band][tile] = str(got)
                print(f"failed {band} {tile}: {got}", flush=True)
            else:
                report["files"] += 1
                report["bytes"] += got
            if i % 200 == 0 or i == len(jobs):
                mb, seconds = report["bytes"] / 1e6, time.time() - start
                print(f"{i}/{len(jobs)}  {mb:.0f} MB  {seconds:.0f} s", flush=True)
    for band in bands:
        report["missing"][band].sort()
    return report


def read_tile(path):
    """One tile as [channel, a, b] float32 with NaN where there is no data.

    The first FITS row is the north-east edge, a = 511. The PNG files hold the rows in the
    opposite order, so they already start at a = 0.
    """
    if Path(path).suffix == ".png":
        with Image.open(path) as im:
            data = np.asarray(im.convert("RGBA"), "f4")
        rgb = data[..., :3]
        rgb[data[..., 3] == 0] = np.nan
        return np.ascontiguousarray(rgb.transpose(2, 0, 1))
    with fits.open(path, memmap=False) as h:
        return np.ascontiguousarray(h[0].data[None, ::-1], "f4")


class Cache:
    """The most recently used results of `make`, shared by the threads."""

    def __init__(self, make, size):
        self.make, self.size = make, size
        self.items, self.lock = OrderedDict(), threading.Lock()

    def __call__(self, key):
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
        value = self.make(key)  # Two threads may both read a tile. That is harmless.
        with self.lock:
            self.items[key] = value
            while len(self.items) > self.size:
                self.items.popitem(last=False)
        return value


class Tiles:
    """The tiles of a source, with one pixel of their neighbours around them."""

    def __init__(self, source, cache_mb=CACHE_MB):
        self.source, self.order = source, source.order
        self.channels = 3 if source.info.kind == "png" else 1
        count = max(8, int(cache_mb * 1e6 / (self.channels * 4 * SIDE**2)))
        self.plain = Cache(self._read, count // 3)
        self.padded = Cache(self._pad, count - count // 3)

    def _read(self, tile):
        path = self.source.path(tile)
        return read_tile(path) if path.exists() else None

    def _pad(self, tile):
        middle = self.plain(tile)
        if middle is None:
            return None
        out = np.full((self.channels, SIDE, SIDE), np.nan, "f4")
        out[:, 1:-1, 1:-1] = middle
        (a, b), source, (sa, sb) = border(tile, self.order)
        for other in np.unique(source):
            data, at = self.plain(int(other)), source == other
            if data is not None:
                out[:, a[at], b[at]] = data[:, sa[at], sb[at]]
        return out


def directions(frame, y0, x0, height, width, samples, step):
    """Unit vectors [3, height * samples, width * samples] of the samples in a block."""
    nodes, weights = [], []
    for start, count in ((y0, height), (x0, width)):
        n = max(1, math.ceil(count / step))
        nodes.append(np.linspace(start - 0.5, start + count - 0.5, n + 1))
        at = (np.arange(count * samples) + 0.5) / (count * samples) * n
        low = np.minimum(at.astype(int), n - 1)
        w = np.zeros((len(at), n + 1))
        w[np.arange(len(at)), low] = 1 - (at - low)
        w[np.arange(len(at)), low + 1] = at - low
        weights.append(w)
    v = weights[0] @ frame.vectors(nodes[1], nodes[0][:, None]) @ weights[1].T
    return v / np.sqrt((v * v).sum(axis=0))


def block(tiles, v, samples):
    """Mean and covered share of each output pixel from the directions of its samples."""
    n = TILE << tiles.order
    face, a, b = faces(*np.where(np.isfinite(v), v, 1.0))
    a, b = a * n, b * n
    ia, ib = a.astype("i4"), b.astype("i4")
    # Number the tiles by face, row and column for the lookup, not by nested number.
    side = 1 << tiles.order
    key = (face.astype("i4") * side + ia // TILE) * side + ib // TILE
    key[~np.isfinite(v).all(axis=0)] = 12 * side * side
    present = np.flatnonzero(np.bincount(key.ravel(), minlength=12 * side * side + 1))
    stack, slot = [], np.zeros(12 * side * side + 1, "i4")
    for k in present:
        rest, col = divmod(int(k), side)
        which, row = divmod(rest, side)
        tile = which * side * side + int(spread(row) + 2 * spread(col))
        data = tiles.padded(tile) if k < 12 * side * side else None
        if data is not None:
            slot[k] = len(stack) + 1
            stack.append(data)
    height, width = (m // samples for m in v.shape[1:])
    out = np.full((tiles.channels, height, width), np.nan, "f4")
    cover = np.zeros((height, width), "f4")
    if not stack:
        return out, cover
    atlas = np.stack([np.full_like(stack[0], np.nan), *stack], axis=1)
    holes = not np.isfinite(atlas[:, 1:]).all() or (slot[present] == 0).any()
    # Pixel centres are at one half. The added border shifts the index by one.
    fa, fb = (a % TILE + 0.5).astype("f4"), (b % TILE + 0.5).astype("f4")
    ja, jb = np.minimum(fa.astype("i4"), TILE), np.minimum(fb.astype("i4"), TILE)
    fa -= ja
    fb -= jb
    at = (slot[key].astype("i8") * SIDE + ja) * SIDE + jb
    corners = (
        (at, (1 - fa) * (1 - fb)),
        (at + 1, (1 - fa) * fb),
        (at + SIDE, fa * (1 - fb)),
        (at + SIDE + 1, fa * fb),
    )

    def mean(z):
        z = z.reshape(height, samples, width, samples)
        return np.einsum("iajb->ij", z, dtype="f8") / samples**2

    if holes:
        seen = np.isfinite(atlas).all(axis=0)
        cover[:] = mean(sum(w * np.take(seen, i) for i, w in corners))
        atlas = np.where(seen, atlas, 0)
    else:
        cover[:] = 1
    ok = cover >= MIN_COVERAGE
    for channel, plane in zip(out, atlas):
        total = mean(sum(w * np.take(plane, i) for i, w in corners))
        channel[ok] = total[ok] / cover[ok]
    return out, cover


def sampling(frame, order, spacing=SAMPLE_SPACING):
    """Samples per output pixel and axis."""
    tile_pixel = math.sqrt(math.pi / 3) / (TILE << order)
    return max(1, math.ceil(frame.pixel_size() / tile_pixel / spacing - 0.05))


def output_header(frame, source, samples, lost):
    survey, band, info = source.survey, source.band, source.info
    h = frame.wcs.to_header()
    h["BAND"] = band
    if info.release:
        h["RELEASE"] = survey.release(band)
    if info.unit:
        h["BUNIT"] = info.unit
    h["LINEAR"] = (info.linear, "F: picture with a tone curve")
    h["STARS"] = (info.stars, "in the survey")
    h["HIPSORD"] = (source.order, "HiPS order of the tiles")
    h["NSAMPLE"] = (samples, "samples per pixel and axis")
    h["TILELOST"] = (lost, "tiles not downloaded, blank here")
    h["HISTORY"] = survey.credits(band)
    h["HISTORY"] = f"{band}: mean of {samples}x{samples} bilinear samples of each pixel."
    return h


def mosaic(
    survey, band, header, folder, out, order=None, samples=None, threads=None, partial=False
):
    """Resample one band onto the frame of `header` and write it block by block.

    The file has the layout of layers.py: DISPLAY, with three planes for a PNG band,
    and FOOTPRINT. Tiles that were not downloaded raise an error, or stay blank with
    `partial`. Tiles that the survey does not have are always blank. Returns the covered
    share of the frame.
    """
    frame, out = Frame(header), Path(out)
    source = Source(survey, band, folder, order)
    lost = source.missing(tiles(header, source.order))
    if lost and not partial:
        some = ", ".join(map(str, lost[:8]))
        raise FileNotFoundError(f"{band} lacks {len(lost)} tiles at order {source.order}: {some}")
    if lost:
        print(f"{band}: {len(lost)} tiles not downloaded, left blank", flush=True)
    samples = samples or sampling(frame, source.order)
    threads = threads or os.cpu_count()
    padded = Tiles(source)
    step = max(NODE_STEP / frame.pixel_size(), 1e-3)
    ny, nx = frame.shape
    side = max(16, BLOCK_SAMPLES // samples)

    def work(corner):
        y, x = corner
        size = min(side, ny - y), min(side, nx - x)
        return block(padded, directions(frame, y, x, *size, samples, step), samples)

    head = output_header(frame, source, samples, len(lost))
    shape = (3, ny, nx) if padded.channels == 3 else (ny, nx)
    start, covered = time.time(), 0
    corners = ((y, x) for y in range(0, ny, side) for x in range(0, nx, side))
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    with open(part, "wb") as f, ThreadPoolExecutor(threads) as pool:
        display, footprint = _layout(f, head, shape)
        waiting = deque()
        for y in range(0, ny, side):
            strip = []
            for _ in range(0, nx, side):
                # A bounded queue, so that finished blocks do not pile up in memory.
                while len(waiting) < 2 * threads and (corner := next(corners, None)):
                    waiting.append(pool.submit(work, corner))
                strip.append(waiting.popleft().result())
            image = np.concatenate([s[0] for s in strip], axis=2)
            good = np.concatenate([s[1] for s in strip], axis=1) >= MIN_COVERAGE
            for channel, plane in enumerate(image):
                f.seek(display + (channel * ny + y) * nx * 4)
                f.write(plane.astype(">f4").tobytes())
            f.seek(footprint + y * nx)
            f.write(good.astype("u1").tobytes())
            covered += int(good.sum())
            done = min(y + side, ny)
            if done * 10 // ny > y * 10 // ny:
                print(f"{band} {done}/{ny} rows  {time.time() - start:.0f} s", flush=True)
    os.replace(part, out)
    return covered / (ny * nx)


def _layout(f, head, shape):
    """Write the headers of a file with room for the pixels. Returns where those start."""
    f.write(fits.PrimaryHDU().header.tostring().encode())
    starts = []
    for name, dtype, size in (("DISPLAY", "f4", shape), ("FOOTPRINT", "u1", shape[-2:])):
        # A one-element view gives the header its shape without using memory.
        empty = np.broadcast_to(np.zeros((), dtype), size)
        f.write(fits.ImageHDU(empty, head, name=name).header.tostring().encode())
        starts.append(f.tell())
        count = math.prod(size) * np.dtype(dtype).itemsize
        f.seek(starts[-1] + math.ceil(count / 2880) * 2880)
    f.truncate(f.tell())
    return starts


def by_order(survey, bands, order=None):
    """Bands grouped by `order`, or by the finest order of each."""
    groups = {}
    for band in bands:
        groups.setdefault(survey.bands[band].order if order is None else order, []).append(band)
    return groups


def command_line(name, survey, text, argv=None):
    """The commands of a survey package: tiles, download, mosaic."""
    ap = argparse.ArgumentParser(
        prog=f"python -m telescopes.{name}",
        description=text,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="command", required=True)
    for command, help_text in (
        ("tiles", "list the tiles that cover the frame"),
        ("download", "download the tiles of the frame"),
        ("mosaic", "resample tiles onto the frame"),
    ):
        add = sub.add_parser(command, help=help_text, description=help_text).add_argument
        add("frame", type=Path, help="output WCS: JSON, FITS or text header")
        if command == "tiles":
            add("--order", type=int, default=5)
            continue
        bands = list(survey.bands)
        add("--bands", nargs="+", required=True, choices=bands, metavar="BAND", help=str(bands))
        add("--order", type=int, help="HiPS order, the finest of each band by default")
        add("--folder", type=Path, required=True, help="tile folder, one subfolder per band")
        if command == "download":
            add("--connections", type=int, default=CONNECTIONS)
        else:
            add("-o", "--output", type=Path, required=True, help="output folder")
            add("--samples", type=int, help="samples per pixel and axis, set by the scales")
            add("--threads", type=int, help="all cores by default")
            add("--partial", action="store_true", help="leave tiles blank that are not on disk")
    args = ap.parse_args(argv)
    header = read_header(args.frame)
    if args.command == "tiles":
        print(*tiles(header, args.order), sep="\n")
        return 0
    failed = 0
    for order, bands in by_order(survey, args.bands, args.order).items():
        if args.command == "download":
            needed = tiles(header, order)
            report = download(survey, bands, needed, args.folder, order, args.connections)
            for band in bands:
                bad = len(report["failed"][band])
                print(f"{band}: {len(report['missing'][band])} not in the survey, {bad} failed")
                failed += bad
            continue
        for band in bands:
            out = args.output / f"{band}.fits"
            options = args.samples, args.threads, args.partial
            share = mosaic(survey, band, header, args.folder, out, order, *options)
            print(f"{out}  covered {share:.4f}", flush=True)
    return 1 if failed else 0
