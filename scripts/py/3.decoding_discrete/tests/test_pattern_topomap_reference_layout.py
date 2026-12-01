"""Reference-style EEG panels preserve the sustained statistical definition."""
import importlib.util
from pathlib import Path
import sys
import unittest

import mne
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class ReferenceTopomapLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('topomap_reference_style', ROOT / '31.0.group_pattern_topomaps.py')
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_native_mne_panel_keeps_all_frames_signed_markers_and_one_scale(self):
        module = self.module
        self.assertTrue(hasattr(module, 'plot_time_resolved_panel'), 'Missing reference-style panel renderer')
        names = ['F3', 'F4', 'Cz', 'P3', 'P4', 'Oz', 'T7', 'T8']
        times = np.arange(16, 30) / 100.
        rng = np.random.RandomState(6154)
        values = rng.normal(0, .25, (9, 8, 14))
        values -= values.mean(axis=0)
        values[:, 0, :] += 2.5
        values[:, 1, :] -= 2.5
        values *= 1e-9
        stats = module.sustained_channel_statistics(values, times, .16, .29, n_permutations=1024)
        info = mne.create_info(names, 100, 'eeg').set_montage('standard_1020')
        means = values.mean(axis=0)
        original = means.copy()
        vmax = float(np.abs(means).max())
        figure = module.plot_time_resolved_panel(means, info, times,
            vmax=vmax, pattern_kind='Centered Haufe', pattern_prefix='patterns',
            tmin=.16, tmax=.29,
            pattern_metadata={'polarity': 'high_label_positive_low_label_negative',
                              'cluster_source': '4.0_group_auc_cluster'},
            channel_statistics=stats)
        try:
            figure.canvas.draw()
            maps = [axis for axis in figure.axes if axis.images]
            self.assertEqual(len(maps), 14)
            self.assertEqual(len(figure.axes), 15)
            scale, _ = module._pattern_display_scale(vmax)
            from mne.channels.layout import _find_topomap_coords
            sensor_positions = _find_topomap_coords(info, np.arange(len(names)))
            for index, axis in enumerate(maps):
                self.assertEqual(axis.get_title(), str(int(round(times[index] * 1000))) + ' ms')
                self.assertEqual(axis.get_subplotspec().colspan.start, index % 7)
                self.assertEqual(axis.get_subplotspec().rowspan.start, index // 7)
                np.testing.assert_allclose(axis.images[0].get_clim(), [-vmax/scale, vmax/scale])
                marker = next(line for line in axis.lines if line.get_label() == '_sustained_channels')
                self.assertEqual(len(marker.get_xdata()), 2)
                union = stats['sustained_positive'] | stats['sustained_negative']
                np.testing.assert_allclose(np.column_stack((marker.get_xdata(), marker.get_ydata())),
                                           sensor_positions[union])
                outlines = [line for line in axis.lines if line.get_label() == '_schematic_head_outline']
                self.assertEqual(len(outlines), 4)
                circle = next(line for line in outlines if len(line.get_xdata()) == 101)
                self.assertAlmostEqual(np.ptp(circle.get_xdata()), .19 * module.SCHEMATIC_HEAD_SCALE)
                black = [line for line in axis.lines
                         if line.get_marker() == 'o' and line.get_markerfacecolor() == 'black'
                         and line.get_markeredgecolor() == 'white']
                self.assertEqual(len(black), 1)
            np.testing.assert_array_equal(means, original)
            self.assertIn('a.u.', figure.axes[-1].get_title())
            self.assertTrue(any('entire' in text.get_text().lower() for text in figure.texts))
            self.assertTrue(any('head outline is schematic' in text.get_text() for text in figure.texts))
        finally:
            module.plt.close(figure)


if __name__ == '__main__':
    unittest.main()
