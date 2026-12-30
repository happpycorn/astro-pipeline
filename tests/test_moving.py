import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import tifffile

from Toolkit import ephemeris, moving

SCALE = {"soft": 1.0, "top": 100.0, "typical": 50.0, "floor": 1.0, "even": 0.0}


def header(shape=(600, 800), pixel=300.0, ra=0.0, dec=40.0):
    return ephemeris.header(ra, dec, pixel, shape)


def grid(n):
    r = (n - 1) / 2
    y, x = np.mgrid[:n, :n] - r
    return -x, y  # arcsec to the east and to the north at 1 arcsec per pixel


def coma(ra, dec, n=121, sigma=8.0, peak=100.0, **more):
    east, north = grid(n)
    return moving.Stamp(peak * np.exp(-(east**2 + north**2) / 2 / sigma**2), ra, dec, 1.0, **more)


def ready(stamp, noise=1.0):
    stamp.noise, stamp.peak = noise, float(stamp.data.max())
    return stamp


class Straight:
    """A track to the east along one declination, 1 degree of RA per day."""

    def __init__(self, dec=40.0, ra=0.0, rate=1.0):
        self.dec, self.ra, self.rate = dec, ra, rate

    times = ephemeris.Track.times

    def radec(self, jd):
        jd = np.asarray(jd, float)
        return (self.ra + self.rate * jd) % 360, np.full(jd.shape, self.dec)


class PlaceTests(unittest.TestCase):
    def test_tail_keeps_its_direction_everywhere(self):
        east, north = grid(161)
        for top_first in (True, False):
            frame = moving.Frame(header(), top_first)
            for ra, dec in ((0, 40), (28, 55), (330, 20), (24, 18), (322, 58)):
                for pa in (20, 145, 260):
                    a = np.deg2rad(pa)
                    along = east * np.sin(a) + north * np.cos(a)
                    across = east * np.cos(a) - north * np.sin(a)
                    tail = 50 * np.exp(-((along - 45) ** 2) / 2 / 6**2 - across**2 / 2 / 3**2)
                    canvas = np.zeros((600, 800, 3), "f4")
                    night = ready(moving.Stamp(tail, ra, dec, 1.0))
                    moving.place(canvas, frame, [night], 60, SCALE)
                    y, x = np.indices(canvas.shape[:2])
                    m = canvas[..., 1].astype(float) ** 2
                    x, y = (x * m).sum() / m.sum(), (y * m).sum() / m.sum()
                    y = frame.height - 1 - y if top_first else y
                    end = ephemeris.unit(*frame.wcs.all_pix2world(x, y, 0))
                    core = ephemeris.unit(ra, dec)
                    got = ephemeris.direction(core, end - core)
                    self.assertLess(abs((got - pa + 180) % 360 - 180), 0.6)
                    far = np.rad2deg(np.linalg.norm(end - core)) * 3600
                    self.assertAlmostEqual(far / 60 / 45, 1, delta=0.03)

    def test_size_and_flux_of_an_enlarged_image(self):
        stamp, sigma = coma(0, 40), 8.0
        matrix = np.diag([-1.0, -1.0]) / 4  # 4 arcsec per canvas pixel
        for enlarge in (1, 3, 10):
            box = (0, 401, 0, 401)
            light = stamp.data.sum()
            a = moving.sample(stamp, (200.3, 199.6), matrix, enlarge, box)
            self.assertAlmostEqual(a.sum() * 16 / enlarge**2 / light, 1, delta=0.01)
            y, x = np.indices(a.shape)
            self.assertAlmostEqual((a * x).sum() / a.sum(), 200.3, delta=0.02)
            self.assertAlmostEqual((a * y).sum() / a.sum(), 199.6, delta=0.02)
            width = np.sqrt((a * (x - 200.3) ** 2).sum() / a.sum())
            want = np.hypot(sigma * enlarge / 4, 0.29)  # the width of a pixel
            self.assertAlmostEqual(width / want, 1, delta=0.03)
        self.assertAlmostEqual(a.max() / 100, 1, delta=0.01)

    def test_true_size_smaller_than_a_pixel(self):
        # 1 arcsec stamp pixels on 17.5 arcsec canvas pixels, turned by 25 degrees.
        a = np.deg2rad(25)
        matrix = np.array([[-np.cos(a), np.sin(a)], [-np.sin(a), -np.cos(a)]]) / 17.5
        small = coma(0, 40, sigma=1.5)
        for x, y in ((10, 10), (10.5, 10.5), (10.2, 9.7), (9.93, 10.48)):
            got = moving.sample(small, (x, y), matrix, 1, (0, 21, 0, 21))
            self.assertAlmostEqual(got.sum() * 17.5**2 / small.data.sum(), 1, delta=0.01)
            v, u = np.indices(got.shape)
            # A dot inside one pixel lies at the middle of that pixel, else between them.
            self.assertAlmostEqual((got * u).sum() / got.sum(), x, delta=0.5)
            self.assertAlmostEqual((got * v).sum() / got.sum(), y, delta=0.5)
            self.assertLessEqual((got > 0.01 * got.max()).sum(), 4)
        wide = coma(0, 40, n=401, sigma=25)
        got = moving.sample(wide, (10.3, 9.8), matrix, 1, (0, 21, 0, 21))
        self.assertAlmostEqual((got * np.indices(got.shape)[1]).sum() / got.sum(), 10.3, delta=0.02)
        blurred = moving.sample(small, (30.2, 30.4), matrix, 1, (0, 61, 0, 61), spread=2)
        self.assertAlmostEqual(blurred.sum() * 17.5**2 / small.data.sum(), 1, delta=0.01)

    def test_levels_lift_faint_nights_by_a_common_curve(self):
        frame = moving.Frame(header(pixel=17.5))
        peaks = np.geomspace(20, 4000, 40)
        nights = [ready(coma(0, 40, sigma=2, peak=p), noise=0.5) for p in peaks]
        for show in (0.3, 0.5):
            scale = moving.levels(nights, frame, 1, show=show)
            m = frame.local(0, 40)
            core = [moving.sample(s, (0, 0), m, 1, (0, 1, 0, 1))[0, 0] for s in nights]
            v = moving.brightness(np.array(core), scale)
            self.assertAlmostEqual(float(np.percentile(v, 10)), show, delta=0.02)
            self.assertTrue((np.diff(v) > 0).all())
            self.assertLess(v[-1], 1)

    def test_signed_light_survives_resampling(self):
        east, _ = grid(121)
        s = moving.Stamp(np.where(abs(east) < 40, -5.0, 0), 0, 40, 1.0)
        a = moving.sample(s, (50, 50), -np.eye(2), 1, (0, 101, 0, 101))
        self.assertAlmostEqual(float(a[50, 50]), -5, places=2)

    def test_blocks_equal_the_whole(self):
        head = header()
        nights = [ready(coma(k * 0.7, 40 + 0.1 * k, sigma=6 + k)) for k in range(12)]
        rng = np.random.default_rng(0)
        start = rng.integers(0, 20000, (600, 800, 3)).astype("u2")
        whole, parts = start.copy(), start.copy()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "canvas.raw"
            start.tofile(path)
            parts = np.memmap(path, "u2", "r+", shape=start.shape)

            def paint(canvas, frame, tile):
                moving.dashes(canvas, frame, Straight(), [(-20, 0), (9, 20)])
                moving.place(canvas, frame, nights, 60, SCALE, tile=tile)

            paint(whole, moving.Frame(head), 1024)
            frame = moving.Frame(head)
            for y in range(0, 600, 170):
                for x in range(0, 800, 310):
                    box = (y, min(y + 170, 600), x, min(x + 310, 800))
                    paint(parts[box[0] : box[1], box[2] : box[3]], frame.block(*box), 128)
            np.testing.assert_array_equal(whole, parts)
            del parts
        changed = np.flatnonzero((whole != start).any((1, 2)))
        self.assertGreater(changed[0], 200)
        self.assertLess(changed[-1], 400)

    def test_overlapping_nights_do_not_burn_out(self):
        frame = moving.Frame(header())
        out = {}
        for n in (1, 30):
            for how in ("mean", "brightest", "soft", "screen"):
                c = np.zeros((600, 800, 3), "f4")
                nights = [ready(coma(0, 40, peak=20.0)) for _ in range(n)]
                moving.place(c, frame, nights, 60, SCALE, combine=how)
                out[how, n] = c[..., 1].max()
        self.assertAlmostEqual(out["mean", 30], out["mean", 1], places=4)
        self.assertAlmostEqual(out["brightest", 30], out["brightest", 1], places=4)
        self.assertGreater(out["screen", 30], 0.99)

    def test_brightness_is_common_unless_evened(self):
        faint, bright = ready(coma(0, 40, peak=5.0)), ready(coma(9, 40, peak=80.0))
        frame = moving.Frame(header())
        ratio = []
        for even in (0.0, 0.5, 1.0):
            scale = moving.levels([faint, bright], frame, 60, even=even)
            c = np.zeros((600, 800, 3), "f4")
            moving.place(c, frame, [faint, bright], 60, scale)
            x, y = frame.pixel(np.array([0, 9]), np.array([40, 40]))
            v = c[y.round().astype(int), x.round().astype(int), 1]
            ratio.append(v[0] / v[1])
        self.assertLess(ratio[0], ratio[1])
        self.assertAlmostEqual(ratio[2], 1, delta=0.05)


class RibbonTests(unittest.TestCase):
    def setUp(self):
        self.frame = moving.Frame(header())
        self.track = Straight(rate=0.5)
        rng = np.random.default_rng(1)
        jd = np.sort(np.r_[rng.uniform(-30, -5, 25), -30, -5, rng.uniform(5, 25, 20), 5, 25, 40])
        self.nights = [ready(coma(*map(float, self.track.radec(t)), jd=t)) for t in jd]

    def test_even_band_with_open_gaps(self):
        c = np.zeros((600, 800, 3), "f4")
        moving.ribbon(c, self.frame, self.track, self.nights, 40, SCALE, 6)
        x, y = self.frame.pixel(*self.track.radec(np.arange(-25, -10, 0.25)))
        ridge = c[y.round().astype(int), x.round().astype(int), 1]
        self.assertLess(ridge.std() / ridge.mean(), 0.02)  # no beads from uneven spacing
        self.assertTrue(0.5 < ridge.mean() < 1)
        for t, seen in ((0, False), (33, False), (15, True), (40, True)):
            x, y = (int(round(float(v))) for v in self.frame.pixel(*self.track.radec(t)))
            self.assertEqual(c[y, x, 1] > 0.05, seen)

    def test_levels_foresee_the_light_of_the_band(self):
        track = ephemeris.Track(np.arange(-31, 42.0), *self.track.radec(np.arange(-31, 42.0)))
        for enlarge in (40, 100):
            scale = moving.levels(self.nights, self.frame, enlarge, track=track)
            c = np.zeros((600, 800, 3), "f4")
            moving.ribbon(c, self.frame, track, self.nights, enlarge, scale, 6, white=1e9)
            x, y = self.frame.pixel(*track.radec(-20.0))
            got = c[int(round(float(y))), int(round(float(x))), 2]
            self.assertAlmostEqual(float(moving.brightness(scale["top"], scale)), got, delta=0.03)

    def test_blocks_equal_the_whole(self):
        whole, parts = np.zeros((600, 800, 3), "u2"), np.zeros((600, 800, 3), "u2")
        moving.ribbon(whole, self.frame, self.track, self.nights, 40, SCALE, 6)
        for y in range(0, 600, 290):
            box = (y, min(y + 290, 600), 0, 800)
            part, view = self.frame.block(*box), parts[box[0] : box[1]]
            moving.ribbon(view, part, self.track, self.nights, 40, SCALE, 6, tile=200)
        np.testing.assert_array_equal(whole, parts)


class CleanTests(unittest.TestCase):
    def noisy(self, peak=60.0, n=301, sky=0.0):
        rng = np.random.default_rng(3)
        s = coma(0, 40, n=n, sigma=7, peak=peak)
        return moving.Stamp(s.data + rng.normal(sky, 3, s.data.shape), 0, 40, 1.0)

    def test_no_square_and_no_noise_field(self):
        s = self.noisy()
        s.data[60:75, 60:75] += 400  # a star that was not removed, far from the core
        s.data[150:156, 178:184] += 80  # and one at the edge of the coma
        frame = moving.Frame(header())
        c = np.zeros((600, 800, 3), "f4")
        night = moving.clean(s)
        moving.place(c, frame, [night], 300, {**SCALE, "soft": 3.0})
        x, y = (float(v) for v in frame.pixel(0, 40))
        v, u = np.indices(c.shape[:2])
        far = np.hypot(u - x, v - y)
        light = c.max(2)
        self.assertGreater(light[far < 3].max(), 0.6)
        self.assertLess(light[(far > 45) & (far < 60)].mean(), 1 / 255)
        self.assertLess(light[far > 75].max(), 1 / 255)
        rim = [light[abs(far - r) < 1.5].mean() for r in range(0, 45, 3)]
        self.assertLess(max(np.diff(rim)), 0.02)  # falls outward, no edge of its own

    def test_core_near_the_border_of_the_data_keeps_its_light(self):
        s = self.noisy()
        s.weight[:, 175:] = 0
        s.data[:, 175:] = 0
        whole, cut = moving.clean(self.noisy()), moving.clean(s)
        at = [tuple(int(round(v)) for v in n.core[::-1]) for n in (whole, cut)]
        self.assertAlmostEqual(cut.data[at[1]] / whole.data[at[0]], 1, delta=0.05)
        self.assertLess(abs(cut.data[:, -1]).max(), 0.5)

    def test_empty_night_is_dropped(self):
        self.assertIsNone(moving.clean(self.noisy(peak=0.0)))


class PathTests(unittest.TestCase):
    def test_gaps(self):
        got = moving.gaps([5, 1, 2, 9], 2.5, start=0, stop=20)
        self.assertEqual([tuple(map(float, g)) for g in got], [(2, 5), (5, 9), (9, 20)])

    def test_dashes_only_in_gaps_and_out_of_the_way(self):
        frame, track = moving.Frame(header()), Straight()
        nights = np.r_[np.arange(-30, -10, 1.0), np.arange(12, 30, 1.0)]
        avoid = np.array([[*frame.pixel(0.0, 40.0), 20.0]])
        c = np.zeros((600, 800, 3), "f4")
        count = moving.dashes(c, frame, track, moving.gaps(nights, 3), avoid=avoid, room=0)
        y, x = np.nonzero(c.max(2) > 0.01)
        ra = (frame.wcs.all_pix2world(x, 599 - y, 0)[0] + 180) % 360 - 180
        self.assertGreater(ra.min(), -11.2)
        self.assertLess(ra.max(), 12.2)
        self.assertGreater(np.hypot(x - avoid[0, 0], y - avoid[0, 1]).min(), 18.5)
        self.assertGreater(count, 20)
        # The ink per length is width * on / (on + off) * opacity, smooth at any size.
        length = np.hypot(*np.diff(frame.pixel(*track.radec(np.linspace(-11, 12, 200)))))
        ink = c[..., 2].sum() / (0.3 * frame.unit * 0.5 * 0.5 * (length.sum() - 40))
        self.assertAlmostEqual(ink, 1, delta=0.15)

    def test_same_look_at_another_size(self):
        counts = []
        for k in (1, 3):
            frame = moving.Frame(header((600 * k, 800 * k), 300 / k))
            c = np.zeros((600 * k, 800 * k, 3), "f4")
            counts.append(moving.dashes(c, frame, Straight(), [(-20, 20)]))
        self.assertEqual(*counts)


class LabelTests(unittest.TestCase):
    def setUp(self):
        from matplotlib import get_data_path

        self.font = Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
        self.frame = moving.Frame(header())

    def test_labels_avoid_the_path_and_each_other(self):
        path = moving.route(self.frame, Straight(), -30, 30, radius=4)
        items = [("2020-01-01", 0, 40), ("2020-01-02", 0.5, 40), ("A", 1, 40.5, {"size": 20})]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = moving.labels(self.frame, items, self.font, size=22, avoid=path)
        x, y = path[:, 0].round().astype(int), path[:, 1].round().astype(int)
        ink = np.zeros((3, 600, 800))
        for k, (u, v, a) in enumerate(got):
            ink[k, v : v + a.shape[0], u : u + a.shape[1]] = a[..., 3] > 0.5
        inside = (x >= 0) & (x < 800)
        self.assertEqual(ink[:, y[inside], x[inside]].sum(), 0)
        self.assertEqual(ink.sum(0).max(), 1)

    def test_layer_equals_what_is_drawn(self):
        got = moving.labels(self.frame, [("Vega", 5, 35), ("Deneb", 350, 45)], self.font, size=30)
        with tempfile.TemporaryDirectory() as folder:
            moving.save_layer(Path(folder) / "text.tif", self.frame, got, tile=256)
            layer = tifffile.imread(Path(folder) / "text.tif") / 255.0
        self.assertEqual(layer.shape, (600, 800, 4))
        drawn = np.full((600, 800, 3), 0.3, "f4")
        moving.draw(drawn, self.frame, got)
        over = 0.3 * (1 - layer[..., 3:]) + layer[..., :3] * layer[..., 3:]
        self.assertLess(abs(over - drawn).max(), 0.01)
        self.assertEqual(layer[0, 0, 3], 0)

    def test_strip(self):
        nights = [ready(coma(0, 40, sigma=s)) for s in (4, 8)]
        a = moving.strip(nights, SCALE, self.font, 200, 100, ["one", "two"], bar=(30, "30 arcsec"))
        self.assertEqual(a.shape, (232, 408, 3))
        self.assertGreater((a[:200, 208:408] > 0.3).sum(), 2 * (a[:200, :200] > 0.3).sum())
        bar = (a[180, 208:] > 0.8).all(1).sum()
        self.assertEqual(bar, 60)
        canvas = np.full((600, 800, 3), 0.2, "f4")
        moving.screen_on(canvas, self.frame, a, 700, 10)
        self.assertAlmostEqual(float(canvas[300, 300, 0]), 0.2)
        self.assertGreater(canvas[110:, 700:].max(), 0.25)


class NightTests(unittest.TestCase):
    def test_unseen_part_comes_from_near_nights_at_the_light_of_this_one(self):
        whole = coma(0, 40, jd=0.0, sigma=20.0, peak=100.0)
        near = coma(0, 40, jd=3.0, sigma=20.0, peak=50.0)
        far = coma(0, 40, jd=30.0, sigma=20.0, peak=900.0)
        weight = np.ones(whole.data.shape, "f4")
        weight[:, 90:] = 0
        cut = moving.Stamp(whole.data, 0, 40, 1.0, weight=weight, jd=0.0)
        full, same, alone = moving.filled([cut, near, far])
        self.assertLess(np.abs(full.data - whole.data).max(), 0.1)
        self.assertIs(same, near)
        self.assertIs(alone, far)
        self.assertEqual(cut.weight[:, 90:].max(), 0)

    def test_unseen_part_without_a_near_night_is_empty(self):
        weight = np.ones((121, 121), "f4")
        weight[:, 90:] = 0
        cut = coma(0, 40, jd=0.0, weight=weight)
        full, _ = moving.filled([cut, coma(0, 40, jd=11.0)])
        np.testing.assert_array_equal(full.data[:, :90], cut.data[:, :90])
        self.assertEqual(np.abs(full.data[:, 90:]).max(), 0)

    def test_coarser_keeps_the_light_of_a_tail_far_from_the_core(self):
        data = np.zeros((101, 301), "f4")
        data[45:56, 20:290] = 1  # the core is near one end
        stamp = ready(moving.Stamp(data, 0, 40, 1.0, core=(280, 50), jd=0.0))
        small = moving.coarser(stamp, 5.0)
        self.assertEqual(small.scale, 5.0)
        self.assertAlmostEqual(small.data.sum() * 25, data.sum(), delta=0.02 * data.sum())
        self.assertIs(moving.coarser(stamp, 1.1), stamp)

    def test_average_lies_on_the_core_and_ignores_distant_nights(self):
        def night(jd, core, value):
            data = np.zeros((21, 31), "f4")
            data[core[1], core[0]] = value
            return ready(moving.Stamp(data, 0, 40, 1.0, core=core, jd=jd))

        a, b, c = night(0, (5, 5), 1.0), night(5, (20, 12), 3.0), night(40, (9, 9), 7.0)
        out = moving.averaged([a, b, c], days=10, sigma=5)
        g = np.exp(-0.5)
        self.assertAlmostEqual(out[0].peak, (1 + 3 * g) / (1 + g), places=5)
        self.assertEqual((out[0].data > 0).sum(), 1)
        self.assertAlmostEqual(out[2].peak, 7.0, places=5)
        with self.assertRaises(ValueError):
            moving.averaged([a, moving.Stamp(a.data, 0, 40, 2.0, jd=1.0)])


if __name__ == "__main__":
    unittest.main()
