import unittest

from Toolkit import hips
from telescopes.fram.settings import BANDS, SURVEY


class FramTests(unittest.TestCase):
    def test_addresses(self):
        host = hips.HOSTS[1]
        self.assertEqual(
            hips.Source(SURVEY, "V", "x").url(host, 3233),
            f"{host}/fzu.cz/fzu.cz_P_CTA-FRAM_survey_V/Norder5/Dir0/Npix3233.fits",
        )

    def test_bands_are_linear_with_stars_and_carry_the_copyright(self):
        self.assertTrue(all(b.linear and b.stars == "kept" for b in BANDS.values()))
        self.assertIn("Czech Academy of Sciences", SURVEY.credits("B"))


if __name__ == "__main__":
    unittest.main()
