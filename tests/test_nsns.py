import unittest

from Toolkit import hips
from telescopes.nsns.settings import BANDS, SURVEY


class NsnsTests(unittest.TestCase):
    def test_addresses_and_folders(self):
        host = hips.HOSTS[0]
        self.assertEqual(
            hips.Source(SURVEY, "halpha", "x").url(host, 21438),
            f"{host}/simg.de/simg.de_P_NSNS_DR0_2_halpha/Norder6/Dir20000/Npix21438.fits",
        )
        # Only the first release has the picture with all its stars.
        self.assertEqual(
            hips.Source(SURVEY, "tc8", "x").url(host, 7),
            f"{host}/simg.de/simg.de_P_NSNS_DR0_1_tc8/Norder5/Dir0/Npix7.png",
        )

    def test_linear_bands_are_the_fits_files_and_have_a_unit(self):
        for name, band in BANDS.items():
            self.assertEqual(band.linear, band.kind == "fits", name)
            self.assertEqual(band.linear, bool(band.unit), name)

    def test_every_mosaic_names_the_author_and_the_licence(self):
        self.assertEqual(
            SURVEY.credits("tc8"), "NSNS DR0.1, Stefan Ziegenbalg (simg.de), CC BY-NC-SA 4.0"
        )


if __name__ == "__main__":
    unittest.main()
