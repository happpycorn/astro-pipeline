import unittest

import numpy as np

from Toolkit import extend


def waves(shape, seed, sigma):
    a = extend.blur(np.random.default_rng(seed).normal(size=shape), sigma)
    return a / a.std()


class ExtendTests(unittest.TestCase):
    def setUp(self):
        self.truth = 10 + 2 * waves((500, 700), 1, 12)
        self.ours = self.truth.copy()
        self.ours[:, 450:] = np.nan
        self.inside = extend.distance(self.ours)

    def test_distance_counts_from_the_edge(self):
        self.assertEqual(self.inside[250, 450:].max(), 0)
        self.assertAlmostEqual(self.inside[250, 440], 10, delta=0.5)

    def test_a_linear_copy_is_brought_back(self):
        other = (self.truth - 3) / 4
        whole, report = extend.extend(self.ours, [other], self.inside)
        np.testing.assert_allclose(report["factors"], [4, 3], atol=0.05)
        self.assertGreater(report["r"], 0.999)
        self.assertLess(np.abs(whole - self.truth).max(), 0.05)

    def test_our_pixels_far_from_the_edge_do_not_change(self):
        other = waves(self.ours.shape, 2, 12)  # unrelated light
        whole, _ = extend.extend(self.ours, [other], self.inside)
        far = self.inside > 204
        np.testing.assert_allclose(whole[far], self.truth[far], rtol=1e-6)
        self.assertTrue(np.isfinite(whole).all())

    def test_a_bright_knot_hardly_moves_the_fit(self):
        other = (self.truth - 3) / 4
        ours = self.ours.copy()
        ours[200:230, 380:410] += 500
        _, report = extend.extend(ours, [other], self.inside)
        np.testing.assert_allclose(report["factors"], [4, 3], atol=0.3)

    def test_a_dark_cloud_never_takes_more_than_all_the_light(self):
        shape = self.ours.shape
        dark = -np.abs(waves(shape, 3, 8))
        ours = np.where(np.isfinite(self.ours), 5 + dark, np.nan).astype("f4")
        dark[200:300, 550:650] = -60
        ones = np.ones(shape, "f4") + 0.1 * waves(shape, 4, 30)
        whole, _ = extend.extend(ours, [dark, ones], self.inside, shapes=True)
        self.assertGreaterEqual(whole[:, 460:].min(), 0)

    def test_structure_drops_broad_light_and_keeps_gaps(self):
        x = np.linspace(0, 100, 700, dtype="f4")
        a = np.broadcast_to(x, (500, 700)).copy()
        a[:, :50] = np.nan
        fine = extend.structure(a, 20)
        self.assertLess(np.abs(fine[:, 150:600]).max(), 0.1)
        self.assertTrue(np.isnan(fine[:, :50]).all())


if __name__ == "__main__":
    unittest.main()
