"""Render current group curves with tiny arrays; no EEG fitting or permutations."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_script(number):
    spec = importlib.util.spec_from_file_location(
        "legacy_group_style_" + number, next(ROOT.glob(number + ".0*.py")))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GroupSlidingPlotStyleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules = {n: load_script(n) for n in ("5", "9", "11", "18", "20", "22", "23", "25")}

    def setUp(self):
        self.times = np.array([-.17, -.04, .09, .22])
        self.values = np.array([[.51, .56, .59, .53], [.54, .58, .62, .55], [.56, .60, .63, .57]])
        self.group = dict(data=self.values, times=self.times, subjects=["sub18", "sub19", "sub20"])
        self.cluster = dict(clusters=[], cluster_p_values=np.array([]))

    def capture(self, module, call):
        figures = []
        with patch.object(module, "save_figure", side_effect=lambda fig, path: figures.append(fig)):
            call()
        self.assertEqual(len(figures), 1)
        fig = figures[0]
        fig.canvas.draw()
        self.addCleanup(plt.close, fig)
        return fig.axes[0]

    def assert_style(self, ax, lock, metric="ROC AUC", legend=True):
        self.assertEqual(ax.get_xlabel(), f"Time to {'response' if lock == 'r1' else 'stimulus'} (s)")
        self.assertEqual(ax.get_ylabel(), metric)
        np.testing.assert_array_equal(ax.get_xlim(), self.times[[0, -1]])
        self.assertFalse(ax.spines["top"].get_visible())
        self.assertFalse(ax.spines["right"].get_visible())
        self.assertFalse(any(line.get_visible() for line in ax.get_xgridlines() + ax.get_ygridlines()))
        self.assertEqual(ax.get_facecolor(), (1., 1., 1., 1.))
        if legend:
            self.assertIsNotNone(ax.get_legend())
            self.assertEqual(ax.get_legend()._loc, 0)
            for text in ax.get_legend().get_texts():
                self.assertNotRegex(text.get_text(), r'\(\s*[nN]\s*=')

    def test_auc_and_regression_group_entries_style_both_locks(self):
        for number in ("5", "18", "20"):
            module = self.modules[number]
            for lock, title in (("s1", "Task1Stim synthetic"), ("r1", "Task1Resp synthetic")):
                with self.subTest(number=number, lock=lock):
                    args = [lock + "_w1_sliding", title, self.group]
                    if number != "18":
                        args.append(np.zeros(4))
                    args += [[], np.array([]), Path("unused")]
                    ax = self.capture(module, lambda: module.plot_condition(*args))
                    self.assert_style(ax, lock, "R²" if number == "18" else "ROC AUC")
                    np.testing.assert_allclose(ax.lines[0].get_ydata(), self.values.mean(axis=0))

    def test_explicit_lock_overrides_display_title(self):
        module = self.modules["5"]
        ax = self.capture(module, lambda: module.plot_condition(
            "s1_w1_sliding", "Task1Resp display text", self.group, np.zeros(4), [], np.array([]),
            Path("unused"), lock="s1"))
        self.assert_style(ax, "s1")

    def test_session_curves_and_difference_preserve_difference_metric(self):
        module = self.modules["9"]
        for lock, title in (("s1", "Task1Stim synthetic"), ("r1", "Task1Resp synthetic")):
            calls = [
                ("ROC AUC", lambda: module.plot_group_mean_early_late(
                    lock, title, self.times, self.values, self.values + .02,
                    self.cluster, self.cluster, Path("unused"))),
                ("ROC AUC difference", lambda: module.plot_difference_cluster(
                    lock, title, self.times, self.values, self.values + .02,
                    self.cluster, Path("unused"))),
                ("ROC AUC", lambda: module.plot_separate_group_mean(
                    lock, title, "early", self.times, self.values, self.cluster, Path("unused"))),
            ]
            for metric, call in calls:
                with self.subTest(lock=lock, metric=metric, call=call):
                    self.assert_style(self.capture(module, call), lock, metric)

    def test_confidence_conditioned_group_uses_real_lock(self):
        module = self.modules["11"]
        group = dict(times=self.times, low_data=self.values, high_data=self.values + .02)
        stats = dict(reject_unc=np.zeros(4, bool), reject_fdr=np.zeros(4, bool))
        for lock_key, lock, title in (("task1_resp", "r1", "Task1 Response"), ("task2_stim", "s2", "Task2 Stimulus")):
            with self.subTest(lock=lock):
                ax = self.capture(module, lambda: module.plot_group(lock_key, title, group, stats, Path("unused")))
                self.assert_style(ax, lock)

    def test_loso_timecourse_metrics_are_preserved(self):
        for number in ("22", "23"):
            module = self.modules[number]
            figures = []
            with patch.object(Figure, "savefig", autospec=True, side_effect=lambda fig, *a, **kw: figures.append(fig)):
                module.plot_metric(self.times, np.array([-.1, .1, .2, .05]), Path("unused.png"), 3)
            fig = figures[0]
            fig.canvas.draw()
            self.addCleanup(plt.close, fig)
            self.assert_style(fig.axes[0], "r1", module.METRIC_NAME, legend=False)

    def test_cross_domain_group_curve_styles_explicit_lock(self):
        module = self.modules["25"]
        data = dict(subjects=["sub18", "sub19", "sub20"], times=self.times,
                    test_curves=np.full((3, 4), .5), validation_curves=np.full((3, 4), .5),
                    included=[], skipped=[], rejected=[], config={})
        for lock in ("s1", "r1"):
            with self.subTest(lock=lock), tempfile.TemporaryDirectory() as name:
                figures = []
                with patch.object(module, "collect_condition", return_value=data), \
                        patch.object(Figure, "savefig", autospec=True, side_effect=lambda fig, *a, **kw: figures.append(fig)):
                    module._analyze_condition(name, Path(name) / "results", Path(name) / "figures",
                                              lock, "acc1", "dot_to_line", n_permutations=2)
                fig = figures[0]
                fig.canvas.draw()
                self.addCleanup(plt.close, fig)
                self.assert_style(fig.axes[0], lock)


if __name__ == "__main__":
    unittest.main()
