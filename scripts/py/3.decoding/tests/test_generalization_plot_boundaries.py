"""Regression tests for cluster outlines; synthetic matrices, no EEG fitting."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import QuadMesh
from matplotlib.path import Path as MplPath
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_script(number):
    path = next(ROOT.glob(number + ".0*.py"))
    spec = importlib.util.spec_from_file_location("plot_boundary_" + number, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def outline_segments(ax):
    """Read visible outline geometry, including the former Rectangle/contour."""
    segments = []
    for artist in list(ax.collections) + list(ax.patches):
        if isinstance(artist, QuadMesh):
            continue
        paths = artist.get_paths() if hasattr(artist, "get_paths") else [artist.get_path()]
        for path in paths:
            vertices = ax.transData.inverted().transform(
                artist.get_transform().transform(path.vertices)
            )
            start = previous = None
            codes = path.codes
            for index, vertex in enumerate(vertices):
                code = codes[index] if codes is not None else (MplPath.MOVETO if index == 0 else MplPath.LINETO)
                if code == MplPath.MOVETO:
                    start = previous = vertex
                elif code == MplPath.LINETO:
                    segments.append((previous, vertex))
                    previous = vertex
                elif code == MplPath.CLOSEPOLY and start is not None:
                    if not np.allclose(previous, start):
                        segments.append((previous, start))
                    previous = start
    return np.asarray(segments, dtype=float).reshape(-1, 2, 2)


class GeneralizationPlotBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.modules = {number: load_script(number) for number in ("4", "7")}

    def render(self, number, mask, *, train=None, test=None, p=.01):
        mask = np.asarray(mask, dtype=bool)
        train = np.arange(mask.shape[0], dtype=float) if train is None else np.asarray(train)
        test = np.arange(mask.shape[1], dtype=float) if test is None else np.asarray(test)
        group = {"data": np.full((3,) + mask.shape, .53),
                 "times_train": train, "times_test": test}
        clusters = [np.where(mask)] if mask.any() else []
        p_values = np.array([p]) if mask.any() else np.array([])
        mod = self.modules[number]
        captured = []
        # Only disk export is replaced; the real plotting function builds all artists.
        with patch.object(mod, "save_figure", side_effect=lambda fig, path: captured.append(fig)):
            if number == "4":
                mod.plot_generalization("scores_gen_acc", "Synthetic test", group,
                                        np.zeros(mask.shape), clusters, p_values, Path("unused"))
            else:
                mod.plot_group_generalization("scores_gen_acc", "Synthetic test", "early", group,
                                              {"clusters": clusters, "cluster_p_values": p_values},
                                              Path("unused"))
        fig = captured[0]
        fig.canvas.draw()
        self.addCleanup(plt.close, fig)
        return fig.axes[0]

    def test_all_significant_draws_outer_border_not_empty(self):
        for number in self.modules:
            with self.subTest(script=number):
                ax = self.render(number, np.ones((3, 3), bool), test=[10., 11., 12.])
                lines = outline_segments(ax)
                self.assertGreater(len(lines), 0, "Full significance must have a visible outline")
                np.testing.assert_allclose(lines.min(axis=(0, 1)), [9.5, -.5])
                np.testing.assert_allclose(lines.max(axis=(0, 1)), [12.5, 2.5])
                for line in lines:
                    self.assertTrue(any(np.allclose(line[:, axis], edge)
                                        for axis, edge in ((0, 9.5), (0, 12.5), (1, -.5), (1, 2.5))))

    def test_l_shape_does_not_outline_its_empty_bounding_box(self):
        mask = [[1, 1, 1], [1, 0, 0], [1, 0, 0]]
        for number in self.modules:
            with self.subTest(script=number):
                lines = outline_segments(self.render(number, mask))
                # The inner vertical edge x=.5 spans y=.5..2.5.
                inner = [line for line in lines if np.allclose(line[:, 0], .5)
                         and line[:, 1].min() >= .5 - 1e-9]
                self.assertTrue(inner, "L-shaped boundary must retain its concave corner")
                self.assertAlmostEqual(sum(abs(line[1, 1] - line[0, 1]) for line in inner), 2.)
                # No outline may run down the empty right edge at y>0.5.
                for line in lines:
                    self.assertFalse(np.allclose(line[:, 0], 2.5) and line[:, 1].max() > .5 + 1e-9)

    def test_single_corner_cell_has_nonzero_closed_border(self):
        mask = np.zeros((3, 4), bool)
        mask[0, -1] = True
        expected = {((2.5, -.5), (3.5, -.5)), ((2.5, .5), (3.5, .5)),
                    ((2.5, -.5), (2.5, .5)), ((3.5, -.5), (3.5, .5))}
        for number in self.modules:
            with self.subTest(script=number):
                lines = outline_segments(self.render(number, mask))
                actual = {tuple(sorted(tuple(point) for point in np.round(line, 8))) for line in lines}
                self.assertEqual(actual, expected)

    def test_empty_or_nonsignificant_cluster_has_no_outline(self):
        for number in self.modules:
            for mask, p in ((np.zeros((3, 3), bool), .01), (np.ones((3, 3), bool), .05)):
                with self.subTest(script=number, p=p, nonempty=bool(mask.any())):
                    self.assertEqual(len(outline_segments(self.render(number, mask, p=p))), 0)

    def test_hole_is_not_filled_and_disconnected_clusters_are_not_joined(self):
        masks = (np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], bool),
                 np.array([[1, 0, 0], [0, 0, 0], [0, 0, 1]], bool))
        for number in self.modules:
            for mask, expected_length in zip(masks, (16., 8.)):
                with self.subTest(script=number, perimeter=expected_length):
                    lines = outline_segments(self.render(number, mask))
                    self.assertAlmostEqual(np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1).sum(), expected_length)

    def test_nonuniform_axes_keep_cells_and_outline_on_same_real_times(self):
        for number in self.modules:
            with self.subTest(script=number):
                ax = self.render(number, [[0, 1, 0], [0, 0, 0]], train=[-2., 0.], test=[10., 12., 16.])
                lines = outline_segments(ax)
                np.testing.assert_allclose(lines.min(axis=(0, 1)), [11., -3.])
                np.testing.assert_allclose(lines.max(axis=(0, 1)), [14., -1.])
                mesh = next((c for c in ax.collections if isinstance(c, QuadMesh)), None)
                self.assertIsNotNone(mesh, "Heatmap must respect individual sample-bin edges")
                coordinates = mesh.get_coordinates()
                np.testing.assert_allclose(coordinates[0, :, 0], [9., 11., 14., 18.])
                np.testing.assert_allclose(coordinates[:, 0, 1], [-3., -1., 1.])


if __name__ == "__main__":
    unittest.main()
