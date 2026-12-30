import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from functools import cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import requests
from astropy import units as u
from astropy.io import fits
from astropy.wcs import WCS
from astropy_healpix import HEALPix
from PIL import Image

from Toolkit import hips, layers

ORDER = 3  # Tiles of 7.3 degrees with pixels of 51.5 arcsec
T = hips.TILE
SURVEY = hips.Survey(
    "somewhere/{release}_{band}",
    "Made up, {release}",
    {
        "plain": hips.Band("fits", 5, True, "kept", "R", 20, "DR0_2"),
        "fine": hips.Band("fits", 6, True, "kept"),
        "color": hips.Band("png", 5, False, "kept"),
    },
)


def frame(ra, dec, nx=150, ny=130, scale=120.0, ctype="STG"):
    keys = {"NAXIS": 2, "NAXIS1": nx, "NAXIS2": ny, "CRPIX1": nx / 2 + 0.5, "CRPIX2": ny / 2 + 0.5}
    keys |= {"CTYPE1": f"RA---{ctype}", "CTYPE2": f"DEC--{ctype}", "CRVAL1": ra, "CRVAL2": dec}
    return keys | {"CDELT1": -scale / 3600, "CDELT2": scale / 3600}


def sky(v):
    """A smooth signed scene, the same function of direction everywhere."""
    return 3 * v[0] - 2 * v[1] * v[2] + np.sin(4 * v[2] + v[0])


@cache
def tile_vectors(tile):
    """Directions of the pixels of a tile in the row order of the FITS files."""
    b, a = np.meshgrid(np.arange(T), np.arange(T)[::-1])
    pixels = tile * T * T + hips.spread(a) + 2 * hips.spread(b)
    lon, lat = HEALPix(T << ORDER, order="nested").healpix_to_lonlat(pixels)
    lon, lat = lon.to_value(u.rad), lat.to_value(u.rad)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def put(folder, band, tile, data):
    path = hips.Source(SURVEY, band, folder, ORDER).path(tile)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".png":
        Image.fromarray(data[::-1]).save(path)  # Upside down, as the survey stores them
    else:
        fits.PrimaryHDU(data.astype("f4")).writeto(path, overwrite=True)


def paint(folder, header, band="plain", scene=sky, skip=()):
    for tile in hips.tiles(header, ORDER):
        if tile not in skip:
            put(folder, band, tile, scene(tile_vectors(tile)))


def run(folder, header, band="plain", **options):
    out = Path(folder) / "out.fits"
    with redirect_stdout(io.StringIO()):
        share = hips.mosaic(SURVEY, band, header, folder, out, ORDER, threads=2, **options)
    return share, *layers.read(out)


def directions(header):
    return hips.Frame(header).vectors(
        np.arange(header["NAXIS1"]), np.arange(header["NAXIS2"])[:, None]
    )


class Folder(unittest.TestCase):
    def setUp(self):
        place = tempfile.TemporaryDirectory()
        self.addCleanup(place.cleanup)
        self.folder = Path(place.name)


class GeometryTests(unittest.TestCase):
    def test_numbers_agree_with_astropy_healpix(self):
        v = np.random.default_rng(0).normal(size=(3, 50000))
        v /= np.linalg.norm(v, axis=0)
        lon, lat = np.arctan2(v[1], v[0]) * u.rad, np.arcsin(v[2]) * u.rad
        for order in (0, 5, 14):
            expected = HEALPix(1 << order, order="nested").lonlat_to_healpix(lon, lat)
            np.testing.assert_array_equal(hips.numbers(v, order), expected)

    def test_no_touched_tile_is_missed_and_none_is_far(self):
        rng = np.random.default_rng(2)
        places = [(270, 41.8), (0.01, 0), (12, 89.9), (45, 41.8), (180, -70)]
        places += [(rng.uniform(0, 360), rng.uniform(-60, 85)) for _ in range(8)]
        for ra, dec in places:
            header = frame(ra, dec, 160, 90, scale=200.0)
            for order in (3, 5):
                found = set(hips.tiles(header, order))
                fine = hips.Frame(header).vectors(
                    np.linspace(-0.5, 159.5, 321), np.linspace(-0.5, 89.5, 181)[:, None]
                )
                self.assertLessEqual(set(hips.numbers(fine, order).tolist()), found)
                wide = hips.Frame(header).vectors(
                    np.linspace(-3.5, 162.5, 333), np.linspace(-3.5, 92.5, 193)[:, None]
                )
                self.assertLessEqual(found, set(hips.numbers(wide, order).tolist()))

    def test_row_order_matches_the_header_of_a_survey_tile(self):
        # The WCS that the survey wrote into order 5 tile 2117.
        cd = 2.7465820312500e-03
        head = {"CTYPE1": "RA---HPX", "CTYPE2": "DEC--HPX", "CRVAL1": 0, "CRVAL2": 0}
        head |= {"CRPIX1": -24575.5, "CRPIX2": -18431.5, "PV2_1": 4, "PV2_2": 3}
        head |= {"CD1_1": -cd, "CD1_2": -cd, "CD2_1": cd, "CD2_2": -cd}
        j, i = np.array([0, 0, 511, 511, 100]), np.array([0, 511, 0, 511, 37])
        lon, lat = np.radians(WCS(fits.Header(head)).all_pix2world(i, j, 0))
        v = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        expected = 2117 * T * T + hips.spread(T - 1 - j) + 2 * hips.spread(i)
        np.testing.assert_array_equal(hips.numbers(v, 5 + hips.TILE_BITS), expected)

    def test_other_celestial_frames_are_turned_to_icrs(self):
        header = {"NAXIS": 2, "NAXIS1": 9, "NAXIS2": 9, "CRPIX1": 5, "CRPIX2": 5}
        header |= {"CTYPE1": "GLON-TAN", "CTYPE2": "GLAT-TAN", "CRVAL1": 0, "CRVAL2": 90}
        v = hips.Frame(header | {"CDELT1": -0.01, "CDELT2": 0.01}).vectors(4, 4)
        self.assertAlmostEqual(np.degrees(np.arcsin(v[2])), 27.12825, places=4)
        self.assertAlmostEqual(np.degrees(np.arctan2(v[1], v[0])) % 360, 192.85948, places=4)


class MosaicTests(Folder):
    def test_smooth_sky_has_no_step_at_any_tile_edge(self):
        # A corner of three base faces, a seam between polar faces, the pole, and RA 0.
        for ra, dec in ((270, 41.81), (270, 60), (30, 90), (0, 2)):
            with self.subTest(ra=ra, dec=dec), tempfile.TemporaryDirectory() as folder:
                header = frame(ra, dec)
                paint(folder, header)
                share, a, good, _ = run(folder, header)
                self.assertEqual(share, 1)
                self.assertTrue(good.all())
                self.assertGreater(len(np.unique(hips.numbers(directions(header), ORDER))), 1)
                self.assertLess(abs(a - sky(directions(header))).max(), 2e-4)

    def test_samples_next_to_an_edge_use_the_neighbouring_tile(self):
        # Steep enough that half a tile pixel without its neighbour would show.
        def ripple(v):
            return np.sin(300 * (0.5 * v[0] + 0.6 * v[1] + 0.62 * v[2]))

        header = frame(0, 2, scale=60.0)
        paint(self.folder, header, scene=ripple)
        _, a, _, _ = run(self.folder, header)
        self.assertLess(abs(a - ripple(directions(header))).max(), 1e-3)

    def test_star_flux_and_signs_are_kept(self):
        header = frame(200, 30)
        rng = np.random.default_rng(3)
        v = directions(header)
        for sign in (1, -1):
            # One bright tile pixel somewhere in the frame.
            y, x = rng.integers(20, 110, 2)
            number = int(hips.numbers(v[:, [y], [x]], ORDER + hips.TILE_BITS)[0])
            tile, low = divmod(number, T * T)
            j, i = T - 1 - int(hips.gather(low)), int(hips.gather(low >> 1))
            data = np.zeros((T, T))
            data[j, i] = sign * 1000
            for t in hips.tiles(header, ORDER):
                put(self.folder, "plain", t, data if t == tile else np.zeros((T, T)))
            _, a, _, _ = run(self.folder, header, samples=6)
            place = tile_vectors(tile)[:, j, i]
            y, x = np.unravel_index(np.argmax(sign * a), a.shape)
            self.assertLess(np.degrees(np.arccos(v[:, y, x] @ place)) * 3600, 120)
            dx, dy = v[:, y, x + 1] - v[:, y, x], v[:, y + 1, x] - v[:, y, x]
            area = np.linalg.norm(np.cross(dx, dy))
            expected = sign * 1000 * 4 * np.pi / (12 * (T << ORDER) ** 2)
            self.assertAlmostEqual(a.sum(dtype="f8") * area / expected, 1, delta=0.01)

    def test_png_and_fits_tiles_land_on_the_same_sky(self):
        header = frame(120, 20)

        def level(v):
            return 128 + 100 * np.sin(9 * v[0]) * np.cos(9 * v[2])

        def rgba(v):
            a = np.clip(np.round(level(v)), 0, 255).astype("u1")
            return np.dstack([a, 255 - a, a, np.full_like(a, 255)])

        paint(self.folder, header, scene=level)
        paint(self.folder, header, "color", rgba)
        _, plain, _, _ = run(self.folder, header)
        _, color, good, head = run(self.folder, header, "color")
        self.assertEqual(color.shape, (3, 130, 150))
        self.assertGreater(np.ptp(plain), 20)
        self.assertLess(abs(color[0] - plain).max(), 0.6)
        self.assertLess(abs(color[1] - (255 - plain)).max(), 0.6)
        self.assertFalse(head["LINEAR"])

    def test_transparent_png_pixels_are_no_data(self):
        header = frame(120, 20)
        clear = np.zeros((T, T, 4), "u1")
        paint(self.folder, header, "color", lambda v: clear)
        share, a, good, _ = run(self.folder, header, "color")
        self.assertEqual(share, 0)
        self.assertTrue(np.isnan(a).all())

    def test_holes_stay_blank_and_do_not_darken_their_surroundings(self):
        header = frame(200, 30)
        v = directions(header)
        middle = v[:, 65, 75]

        def scene(d):
            a = np.full(d.shape[1:], -7.0)
            a[np.tensordot(middle, d, 1) > np.cos(np.radians(0.5))] = np.nan
            return a

        paint(self.folder, header, scene=scene)
        share, a, good, _ = run(self.folder, header)
        distance = np.degrees(np.arccos(np.clip(np.tensordot(middle, v, 1), -1, 1)))
        self.assertFalse(good[distance < 0.45].any())
        self.assertTrue(good[distance > 0.55].all())
        np.testing.assert_array_equal(np.isfinite(a), good)
        np.testing.assert_allclose(a[good], -7, rtol=1e-6)
        self.assertAlmostEqual(share, good.mean())

    def test_tiles_not_downloaded_are_an_error_unless_allowed(self):
        header = frame(200, 30)
        numbers = hips.numbers(directions(header), ORDER).reshape(130, 150)
        lost = int(numbers[65, 75])
        paint(self.folder, header, skip={lost})
        with self.assertRaisesRegex(FileNotFoundError, str(lost)):
            run(self.folder, header)
        self.assertFalse((self.folder / "out.fits").exists())
        _, _, good, head = run(self.folder, header, partial=True)
        self.assertEqual(head["TILELOST"], 1)
        # Only pixels cut by the tile edge may differ from the plain rule.
        self.assertLess((good == (numbers == lost)).sum(), 200)
        # The survey has no such tile: no error and nothing lost.
        path = hips.Source(SURVEY, "plain", self.folder, ORDER).folder / hips.ABSENT
        path.write_text(f"[{lost}]")
        self.assertEqual(run(self.folder, header)[3]["TILELOST"], 0)

    def test_file_is_valid_and_carries_the_credit(self):
        header = frame(200, 30, 37, 41)
        paint(self.folder, header)
        run(self.folder, header)
        with fits.open(self.folder / "out.fits") as h:
            h.verify("exception")
            self.assertEqual([x.name for x in h], ["PRIMARY", "DISPLAY", "FOOTPRINT"])
            self.assertIn("Made up, DR0.2", str(h["DISPLAY"].header["HISTORY"]))
            self.assertEqual(h["DISPLAY"].header["BUNIT"], "R")

    def test_finer_tiles_get_more_samples(self):
        f = hips.Frame(frame(200, 30, scale=17.5))
        self.assertEqual([hips.sampling(f, order) for order in (3, 5, 6)], [1, 3, 6])


class Answer:
    def __init__(self, status, content=b""):
        self.status_code, self.content = status, content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")


def tile_bytes(dtype="f4", value=1.5):
    out = io.BytesIO()
    fits.PrimaryHDU(np.full((T, T), value, dtype)).writeto(out)
    return out.getvalue()


class DownloadTests(Folder):
    def download(self, tiles, reply, band="plain"):
        """Run with a server that answers reply(tile, host index, number of the request)."""
        self.asked = []

        def get(_, url, timeout):
            tile = int(url.rsplit("Npix", 1)[1].split(".")[0])
            host = [url.startswith(h) for h in hips.HOSTS].index(True)
            self.asked.append((tile, host))
            return reply(tile, host, sum(t == tile for t, _ in self.asked))

        with (
            patch.object(requests.Session, "get", get),
            patch.object(hips.time, "sleep"),
            redirect_stdout(io.StringIO()),
        ):
            return hips.download(SURVEY, [band], tiles, self.folder)

    def test_retries_change_host_and_finished_tiles_are_kept(self):
        good = tile_bytes()

        def reply(tile, host, number):
            if number == 1:
                raise requests.ConnectionError("dropped")
            return Answer(200, {2: good[:-4000], 3: b"<html>busy</html>"}.get(number, good))

        report = self.download([5, 6], reply)
        self.assertEqual((report["files"], report["failed"]), (2, {"plain": {}}))
        self.assertEqual([h for t, h in self.asked if t == 5], [0, 1, 0, 1])
        self.assertEqual(
            sorted(p.name for p in (self.folder / "plain").iterdir()), ["Npix5.fits", "Npix6.fits"]
        )
        self.assertEqual(self.download([5, 6], reply)["files"], 0)
        self.assertEqual(self.asked, [])

    def test_absent_and_failed_are_told_apart(self):
        def reply(tile, host, number):
            if tile == 1 or (tile == 2 and host == 0):
                return Answer(404)
            if tile == 4 and host == 0:
                raise requests.Timeout("no answer")
            return Answer(503) if tile == 3 else Answer(404 if tile == 4 else 200, tile_bytes())

        report = self.download([1, 2, 3, 4], reply)
        self.assertEqual(report["missing"], {"plain": [1, 4]})
        self.assertEqual(list(report["failed"]["plain"]), [3])
        self.assertIn("503", report["failed"]["plain"][3])
        self.assertTrue((self.folder / "plain/Npix2.fits").exists())
        again = self.download([1], reply)
        self.assertEqual((again["missing"], self.asked), ({"plain": [1]}, []))

    def test_double_precision_is_stored_in_single(self):
        self.download([7], lambda *_: Answer(200, tile_bytes("f8", 1 / 3)))
        with fits.open(self.folder / "plain/Npix7.fits") as h:
            self.assertEqual(h[0].header["BITPIX"], -32)
            self.assertAlmostEqual(float(h[0].data[3, 4]), 1 / 3, places=6)

    def test_folders_and_orders(self):
        self.assertEqual(hips.Source(SURVEY, "fine", "x").folder, Path("x/fine"))
        self.assertEqual(hips.Source(SURVEY, "fine", "x", 5).folder, Path("x/fine-o5"))
        with self.assertRaises(ValueError):
            hips.Source(SURVEY, "plain", "x", 6)
        with self.assertRaises(ValueError):
            hips.Source(SURVEY, "none", "x")
        with self.assertRaises(ValueError):
            hips.download(SURVEY, ["plain", "fine"], [], self.folder)


class CommandTests(Folder):
    def test_commands_read_a_frame_file(self):
        header = frame(200, 30)
        paint(self.folder, header)
        path = self.folder / "frame.json"
        path.write_text(json.dumps(header))
        out = io.StringIO()

        def command(*words):
            return hips.command_line("made_up", SURVEY, "", [str(w) for w in words])

        with redirect_stdout(out):
            self.assertEqual(command("tiles", path, "--order", 3), 0)
        self.assertEqual([int(t) for t in out.getvalue().split()], hips.tiles(header, ORDER))
        common = [path, "--bands", "plain", "--order", 3, "--folder", self.folder]
        made = self.folder / "made"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(command("download", *common), 0)  # Nothing left to get
            self.assertEqual(command("mosaic", *common, "-o", made, "--threads", 2), 0)
        self.assertEqual(layers.read(made / "plain.fits")[0].shape, (130, 150))
        # The mosaic itself can serve as the frame of the next one.
        self.assertEqual(hips.Frame(hips.read_header(made / "plain.fits")).shape, (130, 150))


if __name__ == "__main__":
    unittest.main()
