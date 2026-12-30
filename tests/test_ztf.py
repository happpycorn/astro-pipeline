import gzip
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter

from telescopes.ztf import __main__ as commands
from telescopes.ztf import clean, downloader, masks, night, scout, selection, sky, subtract

PIXEL = 1.0124
MIDDLE = 2459000.5


class Track:
    """An object that moves 0.02 degrees per day to the east across RA 0."""

    def radec(self, jd):
        jd = np.asarray(jd, float)
        return (0.02 * (jd - MIDDLE)) % 360, np.full(jd.shape, 40.0)

    def mag(self, jd):
        return np.full(np.shape(jd), 15.0)


def corners(ra, dec, east, west, north, south):
    """A quadrant with its edges at these distances in arcmin from (ra, dec)."""
    c = 60 * np.cos(np.radians(dec))
    x, y = (east, -west, -west, east), (north, north, -south, -south)
    out = {f"ra{i + 1}": (ra + x[i] / c) % 360 for i in range(4)}
    return out | {f"dec{i + 1}": dec + y[i] / 60 for i in range(4)}


def exposure(pid, jd=MIDDLE, nid=1, room=(20, 20, 20, 20), **other):
    row = dict(pid=pid, nid=nid, field=700, ccdid=3, qid=2, filtercode="zr", infobits=0)
    row |= dict(filefracday=20200601123456 + pid, obsjd=jd, exptime=30.0, seeing=2.0)
    row |= dict(maglimit=20.5, moonillf=0.1)
    ra, dec = Track().radec(jd)
    return row | corners(float(ra), float(dec), *room) | other


def placed(rows):
    return scout.contain(pd.DataFrame(rows), Track())


class SelectionTests(unittest.TestCase):
    def test_inside_and_room_across_ra_zero(self):
        t = placed([exposure(1, room=(5, 30, 40, 8)), exposure(2, room=(5, -1, 40, 8))])
        self.assertEqual(list(t["pid"]), [1])
        self.assertAlmostEqual(selection.room(t)[0], 5, places=1)

    def test_unusable_exposures_are_left_out(self):
        rows = [
            exposure(1),
            exposure(2, infobits=4),
            exposure(3, maglimit=19.0),
            exposure(4, filtercode="zi"),
        ]
        self.assertEqual(list(selection.usable(placed(rows))), [True, False, False, False])

    def test_room_outweighs_depth_and_the_need_may_depend_on_time(self):
        rows = [exposure(1, maglimit=21.0, room=(1, 30, 30, 30)), exposure(2, maglimit=20.5)]
        t = placed(rows)
        self.assertEqual(selection.best(selection.rank(t, need=1))["pid"][0], 1)
        late = selection.rank(t, need=lambda jd, mag: np.where(jd > MIDDLE - 1, 8, 1))
        self.assertEqual(selection.best(late)["pid"][0], 2)

    def test_failed_exposures_give_way_but_a_night_is_never_lost(self):
        ranked = selection.rank(placed([exposure(1, maglimit=21.0), exposure(2)]))
        names = dict(zip(ranked["pid"], ranked["name"]))
        after = selection.demote(ranked, {names[1]: 0.3})
        self.assertEqual(selection.best(after)["pid"][0], 2)
        after = selection.demote(ranked, {names[1]: 0.3, names[2]: 0.1})
        self.assertEqual(selection.best(after)["pid"][0], 1)


class SearchTests(unittest.TestCase):
    def test_odd_answers(self):
        self.assertIsNone(scout.parse("<html>503</html>"))
        self.assertEqual(len(scout.parse("in_row_id,pid,filtercode,obsjd\n")), 0)
        t = scout.parse("in_row_id,pid,filtercode,obsjd\n1,7,zr,null\n1,8,zg,2459000.5\n")
        self.assertTrue(np.isnan(t["obsjd"][0]))
        self.assertEqual(t["obsjd"][1], 2459000.5)

    def test_search_repeats_after_503_and_uses_the_cache(self):
        text = pd.DataFrame([exposure(1)]).to_csv(index=False)
        empty = text.split("\n")[0] + "\n"
        asked = []

        def get(address, params, timeout):
            asked.append(params)
            if len(asked) == 1:
                return SimpleNamespace(ok=False, status_code=503, text="busy")
            here = str(MIDDLE - 5) in params["WHERE"]
            return SimpleNamespace(ok=True, status_code=200, text=text if here else empty)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("telescopes.ztf.settings.CONNECTIONS", 1),
        ):
            session = SimpleNamespace(get=get)
            for _ in range(2):
                t = scout.scout(Track(), MIDDLE - 5, MIDDLE + 35, tmp, session, wait=0)
                self.assertEqual(list(t["pid"]), [1])
            self.assertEqual(len(asked), 3)

    def test_table_track(self):
        track = scout.TableTrack([2.0, 1.0, 3.0], [359.5, 359.0, 0.0], [1, 0, 2], [9, 8, 10])
        ra, dec = track.radec([2.5])
        self.assertAlmostEqual(ra[0], 359.75)
        self.assertAlmostEqual(dec[0], 1.5)
        with self.assertRaises(ValueError):
            track.radec([4.0])


class DownloadTests(unittest.TestCase):
    def test_addresses(self):
        row = downloader.Chosen(selection.rank(placed([exposure(0)])).to_dict("records")[0])
        self.assertTrue(
            downloader.url(row, "msk").endswith(
                "/sci/2020/0601/123456/ztf_20200601123456_000700_zr_c03_o_q2_mskimg.fits"
            )
        )
        self.assertTrue(
            downloader.url(row, "ref").endswith(
                "/ref/000/field000700/zr/ccd03/q2/ztf_000700_zr_c03_q2_refimg.fits"
            )
        )

    def test_retry_resume_and_report(self):
        table = selection.best(selection.rank(placed([exposure(1)])))
        good = b"SIMPLE".ljust(2880)
        asked = []

        def get(address, params, timeout):
            asked.append(address)
            if "mskimg" in address:
                return SimpleNamespace(status_code=404, content=b"")
            if len(asked) == 1:
                return SimpleNamespace(status_code=503, content=b"busy")
            return SimpleNamespace(status_code=200, content=gzip.compress(good))

        with tempfile.TemporaryDirectory() as tmp:
            say = []
            session = SimpleNamespace(get=get)
            with patch("telescopes.ztf.settings.CONNECTIONS", 1):
                failed = downloader.download(table, tmp, session=session, wait=0, report=say.append)
                self.assertEqual([f[1:] for f in failed], [("msk", "HTTP 404")])
                self.assertEqual(len(asked), 4)
                downloader.download(table, tmp, session=session, wait=0, report=say.append)
            self.assertEqual(len(asked), 5)
            files = sorted(p.name for p in Path(tmp).rglob("*") if p.is_file())
            self.assertEqual(files, [table["name"][0] + ".fits"] * 2)


def header(shape, ra, dec, turned, zero, **cards):
    """A frame with the object at its middle. turned: rotated by 180 degrees, as ZTF is."""
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval, w.wcs.crpix = [ra, dec], [(shape[1] + 1) / 2, (shape[0] + 1) / 2]
    s = PIXEL / 3600 * (-1 if turned else 1)
    w.wcs.cd = [[-s, 0.004 * s], [0.004 * s, s]]
    h = w.to_header()
    for i in (1, 2):
        for j in (1, 2):
            h[f"CD{i}_{j}"] = w.wcs.cd[i - 1, j - 1]
            h.pop(f"PC{i}_{j}", None)
        h.pop(f"CDELT{i}", None)
    h.update({"MAGZP": zero, "SATURATE": 50000.0, "GAIN": 6.2} | cards)
    return h


class Scene:
    """Stars, a reference on another grid, and a comet with a tail to the north-east."""

    def __init__(self, folder, size=400, trail=0.0, comet=1.0, cut=0, sky=(0.0, 0.0)):
        rng = np.random.default_rng(3)
        self.at, self.folder = (150.0, 40.0), Path(folder)
        n = size
        hs = header((n, n), *self.at, True, 26.2, SEEING=1.9, OBSJD=MIDDLE, EXPOSURE=30.0)
        hr = header((n + 30, n + 24), *self.at, False, 26.3, MEDFWHM=2.4)
        stars = rng.uniform(0, n, (300, 2)), 10 ** rng.uniform(2.3, 5.2, 300)
        ws, wr = WCS(hs), WCS(hr)
        self.offset = np.array([1.5, -1.0])  # Arcsec east and north of the prediction.

        def draw(w, shape, sigma, scale):
            out = np.zeros(shape)
            px = w.all_world2pix(ws.all_pix2world(stars[0], 0), 0)
            for (x, y), flux in zip(px, stars[1]):
                cx, cy = int(round(x)), int(round(y))
                if 12 <= cx < shape[1] - 12 and 12 <= cy < shape[0] - 12:
                    yy, xx = np.mgrid[cy - 12 : cy + 13, cx - 12 : cx + 13]
                    g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
                    out[yy, xx] += scale * flux * g / (2 * np.pi * sigma**2)
            return out

        a = draw(ws, (n, n), 1.9 / 2.3548, 1.0)
        r = draw(wr, (n + 30, n + 24), 2.4 / 2.3548, 10 ** (0.4 * 0.1))
        y, x = np.mgrid[:n, :n].astype(float)
        a += self.comet(ws, x, y) * comet * PIXEL**2 * 10 ** (0.4 * 1.2)
        a += 150 + sky[0] * x / n + sky[1] * y / n
        a += rng.normal(size=a.shape) * np.sqrt(a / 6.2)
        a += trail * np.exp(-(((x - 0.7 * y - 120) / 1.22) ** 2) / 4)
        r += 160 + rng.normal(0, 1.2, r.shape)
        a = a[:, cut:]
        hs["CRPIX1"] -= cut
        self.sci, self.ref = self.folder / "sci.fits", self.folder / "ref.fits"
        fits.writeto(self.sci, a.astype("f4"), hs, overwrite=True)
        fits.writeto(self.ref, r.astype("f4"), hr, overwrite=True)

    def comet(self, w, x, y):
        """True flux per square arcsec at zero point 25."""
        ra, dec = w.all_pix2world(x, y, 0)
        e = (ra - self.at[0]) * np.cos(np.radians(self.at[1])) * 3600 - self.offset[0]
        n = (dec - self.at[1]) * 3600 - self.offset[1]
        along, across = (e + n) / np.sqrt(2), (e - n) / np.sqrt(2)
        coma = 40 * np.exp(-np.hypot(e, n) / 6)
        tail = np.exp(-np.maximum(along, 0) / 60) / (1 + np.exp(-along / 3))
        return coma + 2.5 * tail * np.exp(-0.5 * (across / (8 + 0.1 * np.abs(along))) ** 2)

    def clean(self, **options):
        return clean.process(self.sci, self.ref, self.at, **options)


class CleanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        cls.scene = Scene(cls.folder, sky=(8.0, -5.0))
        cls.result = cls.scene.clean()

    def truth(self, result, scene=None):
        weight, grid = result[1], result[3]
        y, x = np.mgrid[: weight.shape[0], : weight.shape[1]].astype(float)
        return (scene or self.scene).comet(grid, x, y), x - x.shape[1] // 2, y - x.shape[0] // 2

    def test_flux_scale_core_and_score(self):
        info = self.result[4]
        self.assertAlmostEqual(info["REFSCALE"], 1, delta=0.02)
        self.assertAlmostEqual(info["DCOREE"], 1.5, delta=0.2)
        self.assertAlmostEqual(info["DCOREN"], -1.0, delta=0.2)
        self.assertGreater(info["SCORE"], 0.8)
        self.assertLess(info["RIPPLE"], 1.6)

    def test_faint_tail_keeps_its_brightness(self):
        image, weight = self.result[:2]
        true, x, y = self.truth(self.result)
        # North is up and east is left, so the tail to the north-east goes up and left.
        along, across = (y - x) / np.sqrt(2), (y + x) / np.sqrt(2)
        for low, high in ((15, 30), (30, 60), (60, 100), (100, 150)):
            use = (weight > 0.5) & (along > low) & (along < high) & (np.abs(across) < 8)
            error = image[use].mean() - true[use].mean()
            self.assertLess(abs(error), 0.08 + 0.04 * true[use].mean(), (low, high))
        blank = (weight > 0.5) & (along < -60)
        self.assertLess(abs(np.median(image[blank])), 0.05)

    def test_orientation_of_the_output_header(self):
        grid = self.result[3]
        c = self.result[0].shape[0] // 2
        ra, dec = grid.all_pix2world([c, c - 10, c], [c, c, c + 10], 0)
        self.assertGreater(ra[1], ra[0])
        self.assertAlmostEqual((dec[2] - dec[0]) * 3600, 10, places=3)

    def test_stars_are_gone(self):
        image, weight, code = self.result[:3]
        true = self.truth(self.result)[0]
        rest = (image - true)[(weight > 0.5) & (true < 1)]
        self.assertLess(np.abs(rest).max(), 9 * self.result[4]["NOISE"])
        self.assertGreater((weight > 0.5).mean(), 0.6)

    def test_weight_is_soft_and_zero_where_masked(self):
        weight, code = self.result[1:3]
        self.assertEqual(weight[code > 0].max(), 0)
        self.assertLess(max(weight[0].max(), weight[:, -1].max()), 1e-3)
        self.assertLess(np.abs(np.diff(gaussian_filter(weight, 1), axis=1)).max(), 0.4)

    def test_chip_edge_fades(self):
        scene = Scene(self.folder, cut=170)
        image, weight, code, _, info = scene.clean()
        self.assertIn("EDGE", info["FLAGS"])
        across = np.quantile(weight, 0.9, axis=0)  # Above the holes of single stars.
        seen = np.isfinite(image[weight.shape[0] // 2])
        self.assertTrue(seen.any() and not seen.all())
        self.assertLess(np.abs(np.diff(across)).max(), 0.08)
        self.assertGreater(info["COREOK"], 0.5)

    def test_faint_trail_is_masked_and_the_tail_is_not(self):
        self.assertEqual(self.result[4]["TRAILS"], 0)
        scene = Scene(self.folder, trail=4.0)
        _, weight, code, grid, info = scene.clean()
        self.assertGreaterEqual(info["TRAILS"], 1)
        with fits.open(scene.sci) as f:
            w = WCS(f[0].header)
        y = np.arange(20, 380.0)
        x, y = grid.all_world2pix(*w.all_pix2world(0.7 * y + 120, y, 0), 0)
        inside = (x > 5) & (x < code.shape[1] - 6)
        at = np.round(y[inside]).astype(int), np.round(x[inside]).astype(int)
        self.assertGreater((weight[at] < 0.1).mean(), 0.95)
        true, *_ = self.truth((0, weight, 0, grid), scene)
        self.assertGreater(weight[true > 0.5].mean(), 0.6)

    def test_mask_bits(self):
        m = np.zeros((400, 400), "i2")
        m[100:103, :] = 1
        m[250:260, 300:310] = 1 << 8
        m[300:310, 300:310] = 2  # A detected source, which is not a defect.
        path = self.folder / "msk.fits"
        fits.writeto(path, m, overwrite=True)
        _, _, code, _, info = Scene(self.folder).clean(msk=path)
        self.assertGreater((code & masks.TRAIL > 0).sum(), 3 * 380)
        self.assertGreaterEqual((code & masks.BAD > 0).sum(), 100)
        self.assertLess((code & masks.BAD > 0).sum(), 250)
        self.assertGreaterEqual(info["TRAILS"], 1)

    def test_file_format(self):
        path = clean.write(self.folder / "x.fits", *self.result, "x", "zr")
        with fits.open(path) as f:
            self.assertEqual([h.name for h in f], ["PRIMARY", "SCI", "WEIGHT", "MASK"])
            for key in clean.HEADER:
                self.assertIn(key, f["SCI"].header)
            self.assertEqual(f["SCI"].data.dtype.kind, "f")

    def test_night_fills_only_with_real_pixels(self):
        image, weight, code, _, info = self.result
        hole = np.zeros(weight.shape, bool)
        c = weight.shape[0] // 2
        hole[c + 8 : c + 20, c - 6 : c + 6] = True
        both = np.zeros(weight.shape, bool)
        both[c - 20 : c - 14, c - 3 : c + 3] = True
        first = np.where(hole | both, 0, weight).astype("f4")
        other = np.where(both, 0, weight).astype("f4")
        got, w, m, (k,) = night.fill(
            (np.where(hole, 999, image), first, code, info["NOISE"]),
            (image / 1.5, other, code, info["NOISE"]),
        )
        self.assertAlmostEqual(k, 1.5, delta=0.02)
        use = hole & (weight > 0.9)
        self.assertLess(np.abs(got - image)[use].max(), 0.03 * np.abs(image[use]).max())
        self.assertTrue((m[use] & masks.FILLED).all())
        self.assertEqual(w[both].max(), 0)


class CommandTests(unittest.TestCase):
    def test_select_clean_merge_and_sheet(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = Scene(root, size=296)
            table = pd.DataFrame([exposure(1), exposure(2, filtercode="zg", maglimit=20.1)])
            table["ra"], table["dec"], table["mag"] = *scene.at, 15.0
            for key, value in corners(*scene.at, 20, 20, 20, 20).items():
                table[key] = value
            table.to_csv(root / "exposures.csv", index=False)
            with redirect_stdout(io.StringIO()):
                commands.main(["select", "-o", tmp, "--size", "0.08"])
                chosen = pd.read_csv(root / "chosen.csv")
                self.assertEqual(len(chosen), 2)
                # Only one of the two is there. The other must not stop it.
                row = downloader.Chosen(chosen[chosen["filtercode"] == "zr"].iloc[0].to_dict())
                files = downloader.paths(root / "cutouts", row)
                for kind, source in (("sci", scene.sci), ("ref", scene.ref)):
                    files[kind].parent.mkdir(parents=True)
                    source.rename(files[kind])
                for step in (["clean", "--workers", "1"], ["merge"], ["sheet"]):
                    commands.main([*step, "-o", tmp])
            report = pd.read_csv(root / "report.csv")
            self.assertEqual(list(report["name"]), [row.name])
            self.assertGreater(report["SCORE"][0], 0.6)
            (made,) = (root / "night").glob("*.fits")
            with fits.open(made) as f:
                self.assertEqual(f["SCI"].data.shape, (289, 289))
            self.assertTrue((root / "sheet.png").exists())


class PartTests(unittest.TestCase):
    def test_grid_resampling_has_no_shift(self):
        a = header((80, 90), 10.0, 5.0, True, 25.0)
        b = header((100, 100), 10.0, 5.0, False, 25.0)
        ya, xa = np.mgrid[:80, :90]
        w, v = WCS(a), WCS(b)
        x, y = v.all_world2pix(*w.all_pix2world(xa, ya, 0), 0)
        yb, xb = np.mgrid[:100, :100]
        source = np.sin(xb / 6) * np.cos(yb / 7)
        source[0, 0] = np.nan
        out = subtract.on_grid(source.astype("f4"), v, w, (80, 90))
        self.assertLess(np.nanmax(np.abs(out - np.sin(x / 6) * np.cos(y / 7))), 2e-3)

    def test_sky_plane_ignores_the_object(self):
        rng = np.random.default_rng(0)
        y, x = np.mgrid[:400, :400]
        plane = 3 + 0.004 * (x - 200) - 0.002 * (y - 200)
        body = 6 * np.exp(-np.hypot(x - 200, y - 200) / 30)
        d = plane + body + rng.normal(0, 1.5, x.shape)
        back, mine, record = sky.level(d, np.ones(d.shape, bool), (200, 200), 60)
        self.assertEqual(record["order"], 1)
        self.assertLess(np.abs(back - plane).max(), 0.12)
        self.assertTrue(mine[200, 200])

    def test_dates_with_values(self):
        need = commands.steps("2020-01-01:1,2020-01-11:3")
        self.assertAlmostEqual(float(need(2458854.5, None)), 2)
        self.assertEqual(commands.steps("1.5"), 1.5)


if __name__ == "__main__":
    unittest.main()
