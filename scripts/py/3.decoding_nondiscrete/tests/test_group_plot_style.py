"""Axis semantics, compact bounds, seaborn spines and local-only styling."""
import importlib.util
import io
from pathlib import Path
import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load():
    path = ROOT / 'group_plot_style.py'
    assert path.is_file(), 'Group plotting style helper is missing'
    spec = importlib.util.spec_from_file_location('group_style_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GroupStyleTests(unittest.TestCase):
    def test_legend_omits_subject_counts_and_keeps_condition_statistics(self):
        m = load()
        fig, ax = plt.subplots()
        labels = ['discrete (n=25)', 'nondiscrete (n = 16)',
                  'Group mean R² (N=24)', 'Session 1–2',
                  'cluster permutation p < 0.05', 'Training (80%)']
        try:
            for label in labels:
                ax.plot([-.5, .3], [.5, .55], label=label)
            m.style_sliding_axis(ax, [-.5, .3], 's1', metric='ROC AUC')
            self.assertEqual([text.get_text() for text in ax.get_legend().get_texts()],
                             ['discrete', 'nondiscrete', 'Group mean R²', 'Session 1–2',
                              'cluster permutation p < 0.05', 'Training (80%)'])
            self.assertEqual(ax.get_legend_handles_labels()[1], labels)
        finally:
            plt.close(fig)

    def test_saved_legend_band_cannot_cover_hlines_sem_or_data_axes(self):
        m = load()
        fig, ax = plt.subplots(figsize=(9, 5))
        times = np.linspace(-.5, .29, 80)
        mean = .51 + .006*np.sin(np.arange(80))
        ax.plot(times, mean, label='Cross-domain test (n=24)')
        ax.fill_between(times, mean-.01, mean+.01, alpha=.2)
        significant = ax.hlines(.95, -.5, .29, transform=ax.get_xaxis_transform(),
                               linewidth=5, color='gold', label='Cluster p < alpha')
        ax.set_ylim(.45, .65)
        m.style_sliding_axis(ax, times, 's1', metric='ROC-AUC')
        fig.tight_layout()
        try:
            for dpi in (100, 180, 300):
                fig.set_dpi(dpi)
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                legend_box = ax.get_legend().get_window_extent(renderer)
                self.assertFalse(legend_box.overlaps(ax.bbox), 'Legend must be outside scientific axes')
                self.assertGreaterEqual(legend_box.x0, ax.bbox.x1)
                self.assertLessEqual(legend_box.x1, fig.bbox.x1)
                for path in significant.get_paths():
                    self.assertFalse(significant.get_transform().transform_path(path).intersects_bbox(legend_box))
                positions = ax.transData.transform([[times[0], .5], [times[-1], .5]])[:, 0]
                self.assertGreaterEqual(positions[0], ax.bbox.x0 - 1e-8)
                self.assertLessEqual(positions[1], ax.bbox.x1 + 1e-8)
                np.testing.assert_allclose(ax.get_xlim(), [-.5, .3])
                self.assertLessEqual(ax.get_xlim()[1] - times[-1], .01 + 1e-12)
                self.assertEqual(ax.margins()[0], 0)
                self.assertFalse(ax.get_autoscalex_on())
                self.assertFalse(ax.spines['top'].get_visible())
                self.assertFalse(ax.spines['right'].get_visible())
                self.assertEqual(ax.get_legend()._loc, 0)
                fig.savefig(io.BytesIO(), format='png', dpi=dpi)
        finally:
            plt.close(fig)

    def test_multi_panel_legend_bands_fit_without_covering_adjacent_axes(self):
        m = load()
        fig, axes = plt.subplots(1, 3, figsize=(21, 5.5))
        times = np.linspace(-.5, .29, 80)
        try:
            for ax in axes:
                for i in range(5):
                    ax.plot(times, .51+i*.01+np.sin(times*12)*.01,
                            label='between-group significant' if i == 4 else 'category '+str(i))
                m.style_sliding_axis(ax, times, 'r1', metric='ROC-AUC')
            fig.tight_layout()
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            boxes = [ax.get_legend().get_window_extent(renderer) for ax in axes]
            for box in boxes:
                self.assertGreaterEqual(box.x0, fig.bbox.x0)
                self.assertLessEqual(box.x1, fig.bbox.x1)
                for ax in axes:
                    self.assertFalse(box.overlaps(ax.bbox))
            for i, box in enumerate(boxes):
                for other in boxes[i+1:]:
                    self.assertFalse(box.overlaps(other))
        finally:
            plt.close(fig)

    def test_labels_follow_event_not_signed_stimulus_target(self):
        m = load()
        for lock, wanted in [('s1','Time to stimulus (s)'),('s2','Time to stimulus (s)'),
                              ('r1','Time to response (s)'),('r2','Time to response (s)')]:
            with self.subTest(lock=lock):
                self.assertEqual(m.event_time_label(lock), wanted)
        self.assertEqual(m.event_time_label(title='Task1Resp s1-w1 regression'), 'Time to response (s)')
        self.assertEqual(m.event_time_label(title='task2_stim_conf_all'), 'Time to stimulus (s)')
        with self.assertRaises(ValueError):
            m.event_time_label(title='s1_to_r1')

    def test_style_removes_padding_grid_top_right_and_uses_best_legend(self):
        m = load()
        with matplotlib.rc_context({'axes.grid':True}):
            fig, axes = plt.subplots(1, 2)
            try:
                x = np.array([-.42, -.1, 0., .3])
                axes[0].plot(x, [.5,.54,.56,.52], label='discrete')
                axes[0].set_ylim(.45,.65)
                axes[0].set_ylabel('Accuracy decoding AUC')
                axes[0].legend(loc='upper right')
                m.style_sliding_axis(axes[0], x, 's2')
                self.assertEqual(axes[0].get_xlabel(), 'Time to stimulus (s)')
                self.assertEqual(axes[0].get_ylabel(), 'ROC AUC')
                np.testing.assert_allclose(axes[0].get_xlim(), [-.42,.3])
                np.testing.assert_allclose(axes[0].get_ylim(), [.45,.65])
                self.assertFalse(axes[0].spines['top'].get_visible())
                self.assertFalse(axes[0].spines['right'].get_visible())
                self.assertTrue(axes[0].spines['left'].get_visible())
                self.assertFalse(any(a.get_visible() for a in axes[0].get_xgridlines()+axes[0].get_ygridlines()))
                self.assertEqual(axes[0].get_legend()._loc, 0)
                self.assertTrue(axes[1].spines['top'].get_visible())
                self.assertTrue(matplotlib.rcParams['axes.grid'])
            finally:
                plt.close(fig)

    def test_non_auc_metrics_and_difference_semantics_are_preserved(self):
        m = load()
        for metric, wanted in [('R²','R²'),('Explained variance','Explained variance'),
                                ('AUC difference','ROC AUC difference'),('ΔROC-AUC','ΔROC AUC'),
                                ('ROC_AUC','ROC AUC')]:
            fig, ax = plt.subplots()
            try:
                ax.plot([-.5,.3], [0.,.1], label='value')
                m.style_sliding_axis(ax, [-.5,.3], 'r1', metric=metric, legend=False)
                self.assertEqual(ax.get_ylabel(), wanted)
                self.assertEqual(ax.get_xlabel(), 'Time to response (s)')
                self.assertIsNone(ax.get_legend())
            finally:
                plt.close(fig)

    def test_x_padding_does_not_change_automatic_regression_y_limits(self):
        m = load()
        with matplotlib.rc_context({'axes.autolimit_mode':'round_numbers'}):
            fig, (reference, styled) = plt.subplots(1, 2)
            try:
                for ax in (reference, styled):
                    ax.plot([-.5, .29], [.031, .083])
                m.style_sliding_axis(styled, [-.5, .29], 'r1', metric='R²', legend=False)
                fig.canvas.draw()
                np.testing.assert_allclose(styled.get_ylim(), reference.get_ylim())
            finally:
                plt.close(fig)

    def test_invalid_time_axis_is_rejected(self):
        m = load()
        for times in [[0.,0.], [.1,0.], [0.,np.nan], [[0.,1.]]]:
            fig, ax = plt.subplots()
            try:
                with self.assertRaises(ValueError):
                    m.style_sliding_axis(ax, times, 's1')
            finally:
                plt.close(fig)

    def test_nominal_final_tick_survives_layout_without_moving_samples(self):
        m = load()
        for last in (.29, .3 - 1e-12, .3):
            times = np.arange(-50, round(last * 100) + 1, dtype=float) / 100
            times[-1] = last
            fig, ax = plt.subplots(figsize=(9, 5))
            try:
                line, = ax.plot(times, np.full(len(times), .53), label='discrete')
                m.style_sliding_axis(ax, times, 's1', metric='ROC_AUC')
                fig.tight_layout()
                for width in (9, 7):
                    fig.set_size_inches(width, 5)
                    fig.canvas.draw()
                    np.testing.assert_allclose(ax.get_xlim(), [-.5, .3])
                    ticks = ax.get_xticks()
                    self.assertEqual(np.count_nonzero(np.isclose(ticks, .3)), 1)
                    visible = [tick.label1.get_text() for tick in ax.xaxis.get_major_ticks()
                               if np.isclose(tick.get_loc(), .3)]
                    self.assertEqual(visible, ['0.3'])
                    np.testing.assert_array_equal(line.get_xdata(), times)
                    self.assertEqual(ax.get_ylabel(), 'ROC AUC')
                fig.savefig(io.BytesIO(), format='png', dpi=180, bbox_inches='tight')
            finally:
                plt.close(fig)

    def test_axis_does_not_expand_to_distant_ticks_or_crop_real_samples(self):
        m = load()
        cases = [np.arange(-50, 28, dtype=float) / 100,
                 np.array([-.42, -.1, 0., .283]),
                 np.array([-.5, .29])]
        for times in cases:
            with self.subTest(times=times[[0, -1]]):
                fig, ax = plt.subplots()
                try:
                    ax.plot(times, np.zeros(len(times)))
                    m.style_sliding_axis(ax, times, 'r1', metric='R²', legend=False)
                    np.testing.assert_array_equal(ax.get_xlim(), times[[0, -1]])
                finally:
                    plt.close(fig)

    def test_response_endpoint_uses_same_small_extension_policy(self):
        m = load()
        times = np.arange(-49, 50, dtype=float) / 100
        fig, ax = plt.subplots()
        try:
            ax.plot(times, np.zeros(len(times)))
            m.style_sliding_axis(ax, times, 'r1', metric='R²', legend=False)
            np.testing.assert_allclose(ax.get_xlim(), [-.5, .5])
            self.assertEqual(ax.get_xlabel(), 'Time to response (s)')
        finally:
            plt.close(fig)

    def test_s2_keeps_real_start_and_repeat_style_clears_stale_endpoint(self):
        m = load()
        times = np.arange(-42, 30, dtype=float) / 100
        fig, ax = plt.subplots()
        try:
            line, = ax.plot(times, np.zeros(len(times)))
            m.style_sliding_axis(ax, times, 's2', metric='ROC_AUC', legend=False)
            np.testing.assert_allclose(ax.get_xlim(), [-.42, .3])
            np.testing.assert_array_equal(line.get_xdata(), times)
            irregular = np.array([-.42, -.1, 0., .283])
            line.set_data(irregular, np.zeros(len(irregular)))
            m.style_sliding_axis(ax, irregular, 's2', metric='ROC_AUC', legend=False)
            np.testing.assert_array_equal(ax.get_xlim(), irregular[[0, -1]])
            self.assertNotIsInstance(ax.xaxis.get_major_locator(), m._EndpointTicks)
        finally:
            plt.close(fig)


if __name__ == '__main__':
    unittest.main()
