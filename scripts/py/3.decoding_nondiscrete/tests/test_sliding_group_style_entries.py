"""Exercise the real group plotting entries with small subject-level curves."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TIMES = np.array([-.2, -.05, .11])
CURVES = np.array([[.52, .56, .55], [.54, .57, .56], [.55, .58, .57]])
CLUSTER = dict(clusters=[(np.array([1, 2]),)], cluster_p_values=np.array([.01]))


def load_entry(number):
    # The numbered scripts use same-directory imports when run as entry points.
    path = next(ROOT.glob(f"{number}.0.*.py"))
    sys.path.insert(0, str(ROOT))
    try:
        spec = importlib.util.spec_from_file_location(f"group_style_{ROOT.name}_{number}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def capture_plot(module, callback):
    figures = []
    # Exercise final styling even when the caller started from a grey grid style.
    with matplotlib.rc_context({"axes.facecolor": "#e5e5e5", "axes.grid": True,
                                "axes.spines.top": True, "axes.spines.right": True}):
        if hasattr(module, "save_figure"):
            with patch.object(module, "save_figure", side_effect=lambda fig, path: figures.append(fig)):
                callback()
        else:
            with patch.object(Figure, "savefig", autospec=True,
                              side_effect=lambda fig, *args, **kwargs: figures.append(fig)):
                callback()
    if len(figures) != 1:
        raise AssertionError(f"Expected one saved figure, got {len(figures)}")
    return figures[0].axes[0]


class SlidingGroupStyleEntriesTests(unittest.TestCase):
    def assert_style(self, ax, xlabel, ylabel="ROC AUC", *, legend=True):
        self.assertEqual(ax.get_xlabel(), xlabel)
        self.assertEqual(ax.get_ylabel(), ylabel)
        np.testing.assert_array_equal(ax.get_xlim(), [-.2, .11])
        self.assertFalse(any(line.get_visible() for line in ax.get_xgridlines() + ax.get_ygridlines()))
        self.assertFalse(ax.spines["top"].get_visible())
        self.assertFalse(ax.spines["right"].get_visible())
        self.assertTrue(ax.spines["left"].get_visible())
        self.assertTrue(ax.spines["bottom"].get_visible())
        self.assertEqual(ax.get_facecolor(), (1., 1., 1., 1.))
        if legend:
            self.assertIsNotNone(ax.get_legend())
            self.assertEqual(ax.get_legend()._loc, 0)  # Matplotlib's public 'best' code.
            for text in ax.get_legend().get_texts():
                self.assertNotRegex(text.get_text(), r'\(\s*[nN]\s*=')
        else:
            self.assertIsNone(ax.get_legend())

    def test_all_and_gate_actual_group_plots_style_each_configured_lock(self):
        for number in (4, 20):
            module = load_entry(number)
            cases = [(f"{lock}_acc1_sliding", f"{lock} accuracy", xlabel)
                     for lock, xlabel in (("s1", "Time to stimulus (s)"),
                                          ("r1", "Time to response (s)"),
                                          ("s2", "Time to stimulus (s)"))]
            if number == 4:
                cases.extend((condition, info["title"], "Time to response (s)"
                              if info["time_key"] == "times_t1_resp" else "Time to stimulus (s)")
                             for condition, info in module.CONDITIONS.items())
            for condition, title, xlabel in cases:
                with self.subTest(entry=number, condition=condition):
                    group = dict(data=CURVES.copy(), times=TIMES, subjects=["sub1", "sub2", "sub3"])
                    ax = capture_plot(module, lambda: module.plot_condition(
                        condition, title, group,
                        np.zeros(3), CLUSTER["clusters"], CLUSTER["cluster_p_values"], ROOT))
                    self.assert_style(ax, xlabel)
                    np.testing.assert_array_equal(ax.lines[0].get_ydata(), CURVES.mean(axis=0))
                    np.testing.assert_array_equal(ax.get_ylim(), [.45, .65])
                    self.assertEqual(ax.get_legend().get_texts()[0].get_fontsize(), 9)

    def test_each_session_plot_styles_stimulus_and_response_and_preserves_difference(self):
        module = load_entry(8)
        for condition, title, xlabel in (("s1_acc1_sliding", "S1 accuracy", "Time to stimulus (s)"),
                                         ("r1_acc1_sliding", "R1 accuracy", "Time to response (s)"),
                                         ("s2_acc1_sliding", "S2 accuracy", "Time to stimulus (s)"),
                                         ("task1_acc", "Task1Resp Accuracy", "Time to response (s)"),
                                         ("task2_acc", "Task2Stim Accuracy", "Time to stimulus (s)")):
            calls = (
                ("combined", lambda: module.plot_group_mean_early_late(
                    condition, title, TIMES, CURVES, CURVES + .01, CLUSTER, CLUSTER, ROOT), "ROC AUC"),
                ("difference", lambda: module.plot_difference_cluster(
                    condition, title, TIMES, CURVES, CURVES + .01, CLUSTER, ROOT), "ROC AUC difference"),
                ("separate", lambda: module.plot_separate_group_mean(
                    condition, title, "early", TIMES, CURVES, CLUSTER, ROOT), "ROC AUC"),
            )
            for name, call, ylabel in calls:
                with self.subTest(plot=name, condition=condition):
                    ax = capture_plot(module, call)
                    self.assert_style(ax, xlabel, ylabel)
                    want = (CURVES + .01 - CURVES).mean(axis=0) if name == "difference" else CURVES.mean(axis=0)
                    np.testing.assert_array_equal(ax.lines[0].get_ydata(), want)

    def test_confidence_group_plot_uses_loaded_lock_metadata(self):
        module = load_entry(12)
        for lock_key, info in module.LOCKS.items():
            with self.subTest(condition=lock_key):
                group = dict(times=TIMES, low_data=CURVES, high_data=CURVES + .01,
                             load_data=info["load_data"])
                stats = dict(reject_unc=np.array([False, True, True]),
                             reject_fdr=np.array([False, False, True]))
                ax = capture_plot(module, lambda: module.plot_group(
                    lock_key, "Accuracy by confidence", group, stats, ROOT))
                xlabel = "Time to response (s)" if info["load_data"] == "r1" else "Time to stimulus (s)"
                self.assert_style(ax, xlabel)
                np.testing.assert_array_equal(ax.lines[0].get_ydata(), CURVES.mean(axis=0))

    def test_distance_keeps_r_squared_and_uses_condition_lock_instead_of_s1_target_name(self):
        module = load_entry(16)
        for condition, info in module.CONDITIONS.items():
            with self.subTest(condition=condition):
                group = dict(data=CURVES - .5, times=TIMES, subjects=["sub1", "sub2", "sub3"])
                ax = capture_plot(module, lambda: module.plot_condition(
                    condition, info["title"], group, CLUSTER["clusters"], CLUSTER["cluster_p_values"], ROOT))
                xlabel = "Time to response (s)" if info["time_key"] == "times_t1_resp" else "Time to stimulus (s)"
                self.assert_style(ax, xlabel, "R²")
                np.testing.assert_array_equal(ax.lines[0].get_ydata(), (CURVES - .5).mean(axis=0))

    def test_difficulty_actual_group_plots_style_all_conditions(self):
        module = load_entry(24)
        for condition, info in module.CONDITIONS.items():
            with self.subTest(condition=condition):
                group = dict(data=CURVES, times=TIMES, subjects=["sub1", "sub2", "sub3"])
                ax = capture_plot(module, lambda: module.plot_condition(
                    condition, info["title"], group, CLUSTER["clusters"], CLUSTER["cluster_p_values"], ROOT))
                xlabel = "Time to response (s)" if info["time_key"] == "times_t1_resp" else "Time to stimulus (s)"
                self.assert_style(ax, xlabel)
                np.testing.assert_array_equal(ax.get_ylim(), [.45, .65])

    def test_dot_line_real_reader_and_group_plot_use_selected_lock(self):
        module = load_entry(39)
        fixture_spec = importlib.util.spec_from_file_location("dot_line_style_fixture", ROOT / "tests" / "test_dot_line_group.py")
        fixture = importlib.util.module_from_spec(fixture_spec)
        fixture_spec.loader.exec_module(fixture)
        for lock, xlabel in (("s1", "Time to stimulus (s)"), ("r1", "Time to response (s)"),
                             ("s2", "Time to stimulus (s)")):
            with self.subTest(lock=lock), tempfile.TemporaryDirectory() as name:
                root = Path(name)
                category = module.CATEGORY
                for i, subject in enumerate(("sub1", "sub2", "sub3")):
                    values = fixture.payload(subject, level=.46 + i * .002)
                    values.update(load_data=lock, times=TIMES,
                                  task_stage="task2" if lock == "s2" else "task1")
                    folder = root / "input" / subject
                    folder.mkdir(parents=True)
                    np.savez_compressed(folder / f"{subject}_{lock}_acc1_dot_to_line_sliding_scores_{category}.npz", **values)
                ax = capture_plot(module, lambda: module._analyze_condition(
                    root / "input", root / "result", root / "figure", lock, "acc1", "dot_to_line",
                    n_permutations=4))
                self.assert_style(ax, xlabel)
                np.testing.assert_array_equal(ax.get_ylim(), [.45, .65])
                output = next((root / "result").rglob("*_group_cluster_perm_*.npz"))
                with np.load(output) as result:
                    np.testing.assert_array_equal(ax.lines[0].get_ydata(), result["test_mean_auc"])
                    self.assertEqual(result["load_data"].item(), lock)
                    self.assertEqual(result["statistical_unit"].item(), "subject")

    def test_loso_metric_curves_keep_their_metric_names(self):
        for number, ylabel in ((33, "R2_score"), (34, "explained_variance_score")):
            with self.subTest(entry=number):
                module = load_entry(number)
                scores = np.array([-.1, .05, .15])
                ax = capture_plot(module, lambda: module.plot_metric(TIMES, scores, ROOT / "unused.png", 3))
                self.assert_style(ax, "Time to response (s)", ylabel, legend=False)
                np.testing.assert_array_equal(ax.lines[0].get_ydata(), scores)


if __name__ == "__main__":
    unittest.main()
