import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.wcs import WCS

from Toolkit import ephemeris

HEAD = """Target body name: PANSTARRS (C/2017 K2)
**********
 Date_________JDUT, , ,R.A.____(ICRF), DEC_____(ICRF),    T-mag,  N-mag,      r,       rdot,     delta,     deldot,    PsAng,   PsAMV,
**********
$$SOE
"""
ROWS = """\
2459400.000000000,N,m, 262.494067428,  42.254120765,   15.687,   n.a.,   5.954135435421,-14.4321129,  5.49731113678465,-10.0793137,  159.098,   1.200,
2459400.125000000,*,m, 262.465960128,  42.242294466,   15.687,   n.a.,   5.953093469139,-14.4328303,  5.49658354856471,-10.1045031,  158.944,   1.227,
2459400.250000000,*,m, 262.438108717,  42.230508713,   15.686,   n.a.,   5.952051450721,-14.4335477,  5.49584882383976,-10.2630337,  158.791,   1.253,
2459400.375000000,*,m, 262.410314986,  42.218818865,   15.686,   n.a.,   5.951009379882,-14.4342652,  5.49510114543913,-10.4409366,  158.638,   1.279,
2459400.500000000,*, , 262.382360687,  42.207194069,   15.685,   n.a.,   5.949967256777,-14.4349827,  5.49434381493969,-10.5127829,  158.485,   1.306,
2459400.625000000,*, , 262.354136310,  42.195535487,   15.684,   n.a.,   5.948925081905,-14.4357003,  5.49358730907787,-10.4156341,  158.331,   1.332,
2459400.750000000, , , 262.325705763,  42.183734586,   15.684,   n.a.,   5.947882855815,-14.4364180,  5.49284310478387,-10.1861772,  158.175,   1.359,
2459400.875000000, , , 262.297268816,  42.171737145,   15.683,   n.a.,   5.946840578779,-14.4371357,  5.49211691198927, -9.9391328,  158.019,   1.386,
2459401.000000000,N,m, 262.269043441,  42.159575229,   15.682,   n.a.,   5.945798250625,-14.4378535,  5.49140530425351, -9.7996398,  157.863,   1.413,
2459401.125000000,*,m, 262.241137438,  42.147348293,   15.682,   n.a.,   5.944755870844,-14.4385713,  5.49069773536841, -9.8294720,  157.709,   1.439,
2459401.250000000,*,m, 262.213485032,  42.135164560,   15.681,   n.a.,   5.943713438878,-14.4392892,  5.48998275476594, -9.9905922,  157.557,   1.465,
2459401.375000000,*,m, 262.185885801,  42.123077250,   15.680,   n.a.,   5.942670954453,-14.4400072,  5.48925475831403,-10.1675449,  157.405,   1.491,
2459401.500000000,*, , 262.158122964,  42.111053250,   15.680,   n.a.,   5.941628417737,-14.4407252,  5.48851729439341,-10.2355013,  157.253,   1.517,
2459401.625000000,*, , 262.130091293,  42.098992670,   15.679,   n.a.,   5.940585829235,-14.4414433,  5.48778097481646,-10.1338563,  157.099,   1.544,
2459401.750000000, , , 262.101859258,  42.086787760,   15.679,   n.a.,   5.939543189494,-14.4421614,  5.48705722017292, -9.9019891,  156.944,   1.570,
2459401.875000000, , , 262.073628782,  42.074386454,   15.678,   n.a.,   5.938500498775,-14.4428796,  5.48635152571372, -9.6560849,  156.788,   1.597,
2459402.000000000,N,m, 262.045616306,  42.061823078,   15.677,   n.a.,   5.937457756896,-14.4435979,  5.48566021835143, -9.5206573,  156.633,   1.623,
"""
CALENDAR = """\
 Date__(UT)__HR:MN, , , R.A._(ICRF), DEC_(ICRF),    T-mag,  N-mag,
**********
$$SOE
 2018-Mar-10 00:00,*, ,   272.32373,   58.25057,   19.500,   n.a.,
 2018-Mar-10 12:00, ,m,   272.34059,   58.27923,   19.499,   n.a.,
 2018-Mar-11 00:00,*, ,   272.35623,   58.30760,   19.497,   n.a.,
$$EOE
"""


def arcsec(a, b):
    return np.rad2deg(np.linalg.norm(ephemeris.unit(*a) - ephemeris.unit(*b), axis=-1)) * 3600


def turn(degrees, of):
    return abs((degrees - of + 180) % 360 - 180)


class HorizonsTests(unittest.TestCase):
    def test_saved_values_come_back_and_are_met_between_samples(self):
        whole = ephemeris.parse(HEAD + ROWS + "$$EOE\n")
        rows = np.array([[float(v) for v in r.split(",")[3:6]] for r in ROWS.splitlines()])
        ra, dec = whole.radec(whole.jd)
        self.assertLess(arcsec((ra, dec), rows.T[:2]).max(), 1e-3)
        np.testing.assert_allclose(whole.mag(whole.jd), rows[:, 2], atol=1e-6)
        half = ephemeris.Track(whole.jd[::2], *rows.T[:2, ::2])
        self.assertLess(arcsec(half.radec(whole.jd), rows.T[:2]).max(), 0.3)

    def test_antisolar_and_trail_agree_with_horizons(self):
        track = ephemeris.parse(HEAD + ROWS + "$$EOE\n")
        gas, dust = np.array([[float(v) for v in r.split(",")[11:13]] for r in ROWS.splitlines()]).T
        self.assertLess(turn(track.antisolar(track.jd), gas).max(), 0.02)
        self.assertLess(turn(track.trail(track.jd), dust).max(), 1e-6)

    def test_calendar_dates(self):
        track = ephemeris.parse(CALENDAR)
        np.testing.assert_allclose(track.jd, [2458187.5, 2458188.0, 2458188.5], atol=1e-8)
        self.assertRaises(ValueError, track.trail, track.jd[0])

    def test_no_table_is_an_error(self):
        self.assertRaisesRegex(ValueError, "Multiple", ephemeris.parse, "Multiple major-bodies")

    def test_commands(self):
        for name, want in {
            "C/2017 K2": "DES=C/2017 K2;CAP;NOFRAG",
            "67P": "DES=67P;CAP;NOFRAG",
            "67P/Churyumov-Gerasimenko": "DES=67P;CAP;NOFRAG",
            "2002 MS4": "DES=2002 MS4;",
            "50000": "50000;",
            "DES=1P;CAP<1990": "DES=1P;CAP<1990",
        }.items():
            self.assertEqual(ephemeris.command(name), want)
        self.assertEqual(ephemeris.command("1P", 1990), "DES=1P;CAP<1990;NOFRAG")

    def test_cache_is_used_offline_and_checked(self):
        class Answer:
            text = HEAD + ROWS + "$$EOE\n"

            def raise_for_status(self):
                pass

        ask = "C/2017 K2", "2021-07-04", "2021-07-06"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "k2.txt"
            with patch("requests.get", return_value=Answer()) as get:
                first = ephemeris.horizons(*ask, cache=path)
            self.assertNotIn("headers", get.call_args.kwargs)
            self.assertFalse({"EMAIL_ADDR", "email"} & set(get.call_args.kwargs["params"]))
            with patch("requests.get", side_effect=AssertionError("online")):
                again = ephemeris.horizons(*ask, cache=path)
                with self.assertRaisesRegex(ValueError, "another request"):
                    ephemeris.horizons(*ask, step="1 h", cache=path)
            np.testing.assert_array_equal(first.radec(first.jd), again.radec(first.jd))


class TrackTests(unittest.TestCase):
    def test_ra_wrap_and_pole(self):
        # A great circle at 1 degree per day, across RA 0 and across the pole.
        t = np.arange(0, 21.0)
        across = ephemeris.Track(t, (350 + t) % 360, 0 * t)
        ra, dec = across.radec(np.array([9.5, 10.25]))
        np.testing.assert_allclose(ra, [359.5, 0.25], atol=1e-6)
        over = ephemeris.Track(t, np.where(t <= 10, 40, 220), 90 - abs(t - 10))
        ra, dec = over.radec(np.array([9.5, 10.5]))
        np.testing.assert_allclose(ra, [40, 220], atol=1e-4)
        np.testing.assert_allclose(dec, [89.5, 89.5], atol=1e-6)

    def test_motion(self):
        t = np.arange(0, 11.0)
        for ra, dec, angle in (
            (10 + 0 * t, 50 + t, 0),
            ((355 + t) % 360, 0 * t, 90),
            (0 * t, -t, 180),
        ):
            rate, pa = ephemeris.Track(t, ra, dec).motion(np.array([5.3]))
            self.assertAlmostEqual(rate[0], 150, places=2)
            self.assertLess(turn(pa[0], angle), 1e-3)

    def test_outside_is_an_error_and_scalars_work(self):
        t = np.arange(0, 11.0)
        track = ephemeris.Track(t, t, t, mag=20 - t)
        self.assertAlmostEqual(float(track.mag(2.5)), 17.5)
        self.assertEqual(np.shape(track.radec(2.5)[0]), ())
        self.assertRaises(ValueError, track.radec, 10.1)


class FrameTests(unittest.TestCase):
    def setUp(self):
        t = np.linspace(0, 2 * np.pi, 200)
        self.path = (20 * np.cos(t)) % 360, 40 + 15 * np.sin(t)

    def test_margins_aspect_and_centre(self):
        h = ephemeris.frame(*self.path, 120, 5, 4 / 3, right=0.3)
        w, high = h["NAXIS1"], h["NAXIS2"]
        self.assertAlmostEqual(w / high, 4 / 3, places=2)
        x, y = WCS(h).all_world2pix(*self.path, 0)
        n = 120 / 3600
        self.assertAlmostEqual((y.min() + 0.5) * n, 5, delta=0.1)
        self.assertAlmostEqual((high - 0.5 - y.max()) * n, 5, delta=0.1)
        left, right = (x.min() + 0.5) * n, (w - 0.5 - x.max()) * n
        self.assertAlmostEqual(right / (left + right), 0.3, delta=0.01)
        # The projection centre is the middle of the frame.
        self.assertEqual((h["CRPIX1"], h["CRPIX2"]), (w / 2 + 0.5, high / 2 + 0.5))

    def test_tall_frame_and_size(self):
        small = ephemeris.frame(*self.path, 120, 5, 0.5)
        large = ephemeris.frame(*self.path, 12, 5, 0.5)
        self.assertAlmostEqual(small["NAXIS1"] / small["NAXIS2"], 0.5, places=2)
        self.assertAlmostEqual(large["NAXIS1"] / small["NAXIS1"], 10, delta=0.02)
        self.assertAlmostEqual(large["CRVAL2"], small["CRVAL2"], places=2)


if __name__ == "__main__":
    unittest.main()
