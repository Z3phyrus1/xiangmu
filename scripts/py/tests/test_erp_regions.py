"""Protect ROI identity and ensure unavailable P300 windows are never quantified."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_clean_epochs_erp import ERP
from erp_regions import ROI, average_region, component_measure


class RegionTests(unittest.TestCase):
    def test_region_is_equal_channel_mean_not_prefix_or_channel_order(self):
        source = ERP(("O2", "Fz", "Oz", "O1"), np.array([0., .1]),
                     np.array([[1., 3.], [999., 999.], [3., 5.], [5., 7.]]), 7, "v2", "baseline")
        region = average_region(source, ROI("P1_occipital", "P1", "Occipital", ("Oz", "O1", "O2"), (.08, .12)))
        np.testing.assert_allclose(region.data, [3., 5.])
        self.assertEqual(region.n_epochs, 7)
        self.assertEqual(region.status, "ok")

    def test_missing_electrode_does_not_silently_change_roi(self):
        source = ERP(("Fz", "Cz"), np.array([0., .1]), np.ones((2, 2)), 5, "v2", "baseline")
        region = average_region(source, ROI("test", "P2", "Anterior", ("Fz", "F1", "Cz"), (.17, .26)))
        self.assertEqual(region.status, "missing_channels")
        self.assertEqual(region.missing_channels, ("F1",))
        self.assertTrue(np.isnan(region.data).all())

    def test_reference_fcz_is_omitted_not_filled_with_zero(self):
        source = ERP(("Fz", "Cz"), np.array([0., .1]), np.array([[2., 2.], [6., 6.]]), 5, "v2", "baseline")
        region = average_region(source, ROI("N1", "N1", "Frontocentral", ("Fz", "FCz", "Cz"), (.12, .2)))
        self.assertEqual(region.status, "ok")
        self.assertEqual(region.reference_channels, ("FCz",))
        self.assertEqual(region.used_channels, ("Fz", "Cz"))
        np.testing.assert_allclose(region.data, [4., 4.])

    def test_one_sample_at_300ms_is_not_a_p300_window(self):
        roi = ROI("P300", "P300", "Centroparietal", ("Pz",), (.3, .5))
        source = ERP(("Pz",), np.arange(-200, 301) / 1000, np.full((1, 501), 8e-6), 10, "v2", "baseline")
        status, value, count = component_measure(average_region(source, roi))
        self.assertEqual(status, "insufficient_time")
        self.assertTrue(np.isnan(value))
        self.assertEqual(count, 0)

    def test_full_window_mean_and_uv_conversion(self):
        roi = ROI("P1", "P1", "Occipital", ("Oz",), (.08, .12))
        source = ERP(("Oz",), np.array([.07, .08, .09, .1, .11, .12, .13]),
                     np.array([[999, 2, 4, 6, 8, 10, 999]]) * 1e-6, 10, "v2", "baseline")
        status, value, count = component_measure(average_region(source, roi))
        self.assertEqual((status, count), ("ok", 5))
        self.assertAlmostEqual(value, 6.)


if __name__ == "__main__":
    unittest.main()
