#!/usr/bin/env python3
"""Read-only source/style probe; no group statistics or result files are touched."""
import ast
import hashlib
import importlib.util
import inspect
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
EXPECTED_VERSION = "2026-11-19-all-sliding-flat"
ROOT = Path(__file__).resolve().parent
CATEGORY = (
    "4.0.group_sliding_all_cluster.py",
    "8.0.group_sliding_session_compare_cluster.py",
    "12.0.group_sliding_confidence_conditioned_paired_ttest.py",
    "16.0.group_sliding_confidence_distance_cluster.py",
    "20.0.group_sliding_gateabs2_cluster.py",
    "24.0.group_sliding_confidence_by_difficulty_cluster.py",
    "33.0.group_idi_c_regression_R2_score.py",
    "34.0.group_idi_c_regression_explained_variance_score.py",
    "39.0.group_dot_line_cross_decoding_cluster.py",
    "43.0.group_dot_line_within_decoding_cluster.py",
    "45.0.group_dot_line_loso.py",
    "behavior_difficulty.py",
    "sliding_category_comparison.py",
)
EXPECTED = {"3.decoding_discrete": CATEGORY}
FAILURES = []


def check(ok, message):
    if not ok:
        FAILURES.append(message)
        print("FAIL:", message)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def audit_calls():
    """Use a fixed baseline too, so a removed import cannot hide an entry."""
    total_files = total_calls = 0
    print("\nActual 'from group_plot_style import style_sliding_axis' scope:")
    for folder, expected in EXPECTED.items():
        directory = ROOT / folder
        discovered = {}
        for path in sorted(directory.glob("*.py")):
            try:
                tree = ast.parse(path.read_text(encoding="utf-8-sig"), str(path))
            except (OSError, SyntaxError) as error:
                check(False, f"Cannot audit {path}: {error}")
                continue
            aliases = {alias.asname or alias.name for node in ast.walk(tree)
                       if isinstance(node, ast.ImportFrom)
                       and node.module == "group_plot_style"
                       for alias in node.names if alias.name == "style_sliding_axis"}
            dynamic_style = path.name.startswith('45.0.') and 'group_plot_style.py' in path.read_text(encoding='utf-8-sig')
            if aliases or dynamic_style:
                lines = sorted(node.lineno for node in ast.walk(tree)
                               if isinstance(node, ast.Call)
                               and ((isinstance(node.func, ast.Name) and node.func.id in aliases)
                                    or (dynamic_style and isinstance(node.func, ast.Attribute)
                                        and node.func.attr == 'style_sliding_axis')))
                discovered[path.name] = lines
                print(f"  {folder}/{path.name}: calls={lines}")
                minimum = 3 if path.name.startswith(("8.0.", "9.0.")) else 1
                check(len(lines) >= minimum,
                      f"{folder}/{path.name}: expected >= {minimum} style calls")
                direct_exports = [node.lineno for node in ast.walk(tree)
                                  if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                                  and node.func.attr == 'savefig']
                check(not direct_exports,
                      f"{folder}/{path.name}: group export bypasses flat destination at {direct_exports}")
        for name in expected:
            check(name in discovered, f"Missing style import/entry: {folder}/{name}")
        calls = sum(map(len, discovered.values()))
        total_files += len(discovered)
        total_calls += calls
        print(f"  {folder}: {len(discovered)} files, {calls} AST calls")
    print(f"DISCRETE SCOPE TOTAL: {total_files} files, {total_calls} calls")


def audit_helpers():
    hashes = []
    print("\nHelper source versions:")
    for index, folder in enumerate(EXPECTED):
        path = ROOT / folder / "group_plot_style.py"
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            module = load_module(path, f"_sliding_style_helper_check_{index}")
            origin = Path(inspect.getsourcefile(module.style_sliding_axis)).resolve()
            version = getattr(module, "STYLE_VERSION", "MISSING")
            print(f"  {path}\n    VERSION={version} SHA256={digest}\n    FUNCTION={origin}")
            check(version == EXPECTED_VERSION, f"{folder}: unexpected STYLE_VERSION {version!r}")
            check(origin == path.resolve(), f"{folder}: function source resolves to {origin}")
            hashes.append(digest)
        except Exception as error:
            check(False, f"{path}: {type(error).__name__}: {error}")
    check(len(hashes) == len(EXPECTED),
          "The active discrete helper source file must be present")


def probe_entry(folder, index):
    """Import only the guarded 39.0 entry; never call main/analyze_condition."""
    path = ROOT / folder / "39.0.group_dot_line_cross_decoding_cluster.py"
    saved_path = list(sys.path)
    saved_helper = sys.modules.pop("group_plot_style", None)
    fig = module = None
    try:
        sys.path.insert(0, str(path.parent))
        module = load_module(path, f"_sliding_style_entry_check_{index}")
        style = module.style_sliding_axis
        helper = sys.modules.get(style.__module__)
        origin = Path(inspect.getsourcefile(style)).resolve()
        version = getattr(helper, "STYLE_VERSION", "MISSING")
        print(f"\nENTRY={path}\n  HELPER={origin}\n  VERSION={version}")
        check(origin == (path.parent / "group_plot_style.py").resolve(),
              f"{folder}: entry imported helper from {origin}")
        check(version == EXPECTED_VERSION, f"{folder}: entry imported version {version!r}")
        fig, ax = module.plt.subplots(figsize=(9, 5))
        times = [sample / 100 for sample in range(-50, 30)]
        values = [.5 + .02 * index / (len(times) - 1) for index in range(len(times))]
        ax.plot(times, values, color="black", label="Cross-domain test (n=24)")
        ax.hlines(.95, -.1, .29, transform=ax.get_xaxis_transform(),
                  color="gold", linewidth=5, label="Cluster p < alpha")
        ax.set(xlabel="Time (s)", ylabel="ROC-AUC", ylim=(.45, .65))
        ax.grid(True)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        style(ax, times, lock="s1", metric=ax.get_ylabel(), title="s1_w1_line_to_dot_sliding")
        fig.tight_layout()
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        grid = any(tick.gridline.get_visible()
                   for axis in (ax.xaxis, ax.yaxis)
                   for tick in axis.get_major_ticks() + axis.get_minor_ticks())
        spines = {key: ax.spines[key].get_visible()
                  for key in ("top", "right", "left", "bottom")}
        print(f"  XLIM={ax.get_xlim()} XMARGIN={ax.margins()[0]}\n"
              f"  LABELS={ax.get_xlabel()!r}, {ax.get_ylabel()!r}\n"
              f"  GRID={grid} SPINES={spines}")
        check(all(math.isclose(actual, expected, abs_tol=1e-12)
                  for actual, expected in zip(ax.get_xlim(), [-.5, .3])), f"{folder}: incorrect compact bounds")
        check(any(math.isclose(tick, .3, abs_tol=1e-12) for tick in ax.get_xticks()),
              f"{folder}: final 0.3 tick missing")
        check(list(ax.lines[0].get_xdata()) == times, f"{folder}: sample times changed")
        check(math.isclose(ax.margins()[0], 0, abs_tol=1e-12), f"{folder}: nonzero x margin")
        check(ax.get_xlabel() == "Time to stimulus (s)" and ax.get_ylabel() == "ROC AUC",
              f"{folder}: incorrect axis labels")
        check(not grid, f"{folder}: grid still visible")
        check(spines == dict(top=False, right=False, left=True, bottom=True),
              f"{folder}: incorrect spine visibility")
        legends = [a.get_legend() for a in fig.axes if a.get_legend() is not None]
        legends += list(fig.legends)
        check(bool(legends), f"{folder}: no legend found")
        check([text.get_text() for text in ax.get_legend().get_texts()]
              == ["Cross-domain test", "Cluster p < alpha"],
              f"{folder}: legend should omit subject counts and preserve significance labels")
        data_box = ax.get_window_extent(renderer)
        canvas_box = fig.get_window_extent(renderer)
        for legend in legends:
            box = legend.get_window_extent(renderer)
            overlap = (min(data_box.x1, box.x1) - max(data_box.x0, box.x0) > .01
                       and min(data_box.y1, box.y1) - max(data_box.y0, box.y0) > .01)
            visible = (box.x0 >= canvas_box.x0 - 1 and box.x1 <= canvas_box.x1 + 1
                       and box.y0 >= canvas_box.y0 - 1 and box.y1 <= canvas_box.y1 + 1)
            print(f"  LEGEND_LOC={legend._loc} DATA_OVERLAP={overlap} "
                  f"INSIDE_FIGURE={visible}")
            check(legend._loc == 0, f"{folder}: legend loc is not 'best'")
            check(not overlap, f"{folder}: legend overlaps scientific data axes")
            check(visible, f"{folder}: legend extends outside figure canvas")
    except Exception as error:
        check(False, f"{path}: {type(error).__name__}: {error}")
    finally:
        if fig is not None:
            module.plt.close(fig)
        sys.path[:] = saved_path
        sys.modules.pop("group_plot_style", None)
        if saved_helper is not None:
            sys.modules["group_plot_style"] = saved_helper


def main():
    print("CURRENT SOURCE CHECK ONLY: cannot trace the source/runtime of existing PNGs.")
    print("No statistics run; no figures/results saved. Expected:", EXPECTED_VERSION)
    print("SCRIPTS ROOT:", ROOT)
    audit_calls()
    audit_helpers()
    for index, folder in enumerate(EXPECTED):
        probe_entry(folder, index)
    print(f"\n{'FAIL' if FAILURES else 'PASS'}: {len(FAILURES)} failed checks")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
