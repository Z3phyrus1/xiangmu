"""Plot per-subject abs1 counts from the behavioral wide table.

This diagnostic does not read EEG, redefine hard/easy, or filter by confidence.
CSV/text, ordinary Excel, and one-column Excel containing CSV lines are supported.
"""
from __future__ import annotations

import argparse
from io import StringIO
from math import ceil
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Edit these settings, or override the paths/subjects on the command line.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
BEHAVIOR_FILE = None  # None: discover data_wide_wmPred.txt/.csv/.txt.xlsx/.xlsx.
SUBJECTS = None       # None: all subjects; otherwise e.g. [18, 19, 21].
FIGURES_DIR = PROJECT_ROOT / "figures" / "behavior_abs1_bins"
RESULTS_DIR = PROJECT_ROOT / "results" / "behavior_abs1_bins"
BIN_EDGES = np.array([0., .5, 1., 1.5, 2., 2.5, 3.])
BIN_LABELS = ["[0, 0.5)", "[0.5, 1)", "[1, 1.5)",
              "[1.5, 2)", "[2, 2.5)", "[2.5, 3]"]


def default_data_path():
    folder = PROJECT_ROOT / "data" / "behavior_for_behavior"
    candidates = [folder / ("data_wide_wmPred" + suffix)
                  for suffix in (".txt", ".csv", ".txt.xlsx", ".xlsx")]
    return next((path for path in candidates if path.is_file()), candidates[0])


def read_wide_table(path):
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        sheet = pd.read_excel(path, header=None, dtype=str, keep_default_na=False)
        if sheet.empty:
            raise ValueError("The behavioral table is empty")
        if sheet.shape[1] == 1:
            frame = pd.read_csv(StringIO("\n".join(sheet.iloc[:, 0].tolist())),
                                sep=None, engine="python", dtype=str, keep_default_na=False)
        else:
            frame = sheet.iloc[1:].copy()
            frame.columns = sheet.iloc[0].tolist()
    else:
        frame = pd.read_csv(path, sep=None, engine="python", dtype=str,
                            keep_default_na=False, encoding="utf-8-sig")
    frame.columns = [str(value).strip().lstrip("\ufeff").strip('"') for value in frame.columns]
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate column names in the behavioral table")
    if not {"id", "abs1"}.issubset(frame.columns):
        raise ValueError("Need id and abs1 columns. Use the behavioral WIDE table, not data_nu.")
    if frame.empty:
        raise ValueError("The behavioral table has no trials")
    # Each wide-table row is one paired trial. Never deduplicate by seq.
    if "decision" in frame:
        raise ValueError("A decision column suggests a long table; supply one row per paired trial")
    return frame


def subject_name(value):
    text = str(value).strip().strip('"').lower()
    match = re.fullmatch(r"(?:sub)?(\d+)(?:\.0+)?", text)
    if match is None or int(match.group(1)) < 1:
        raise ValueError(f"Invalid subject id: {value!r}")
    return "sub" + str(int(match.group(1)))


def count_by_subject(frame, subjects=None):
    frame = frame.copy()
    frame["subject"] = frame["id"].map(subject_name)
    if subjects is not None:
        wanted = {subject_name(value) for value in subjects}
        missing = wanted - set(frame["subject"])
        if missing:
            raise ValueError("Subjects not present in the table: " + ", ".join(sorted(missing)))
        frame = frame.loc[frame["subject"].isin(wanted)]
    if frame.empty:
        raise ValueError("No subjects selected")
    rows, summaries = [], []
    for subject in sorted(frame["subject"].unique(), key=lambda value: int(value[3:])):
        part = frame.loc[frame["subject"] == subject]
        values = pd.to_numeric(part["abs1"], errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(values)
        counts, _ = np.histogram(values[finite], bins=BIN_EDGES)
        below = int(np.count_nonzero(finite & (values < BIN_EDGES[0])))
        above = int(np.count_nonzero(finite & (values > BIN_EDGES[-1])))
        invalid = int(np.count_nonzero(~finite))
        assert int(counts.sum()) + below + above + invalid == len(part)
        summaries.append(dict(subject=subject, n_rows=len(part), n_in_bins=int(counts.sum()),
                              n_below_0=below, n_above_3=above, n_invalid=invalid,
                              n_equal_1=int(np.count_nonzero(values == 1.))))
        for index, count in enumerate(counts):
            rows.append(dict(subject=subject, bin_index=index + 1,
                             bin_label=BIN_LABELS[index], left=BIN_EDGES[index],
                             right=BIN_EDGES[index + 1],
                             right_inclusive=(index == len(counts) - 1), count=int(count)))
    return pd.DataFrame(rows), pd.DataFrame(summaries)


def plot_bars(ax, counts, ymax, *, compact=False):
    positions = np.arange(len(counts))
    ax.bar(positions, counts, width=.76, color="#397fba")
    ax.set_xticks(positions)
    ax.set_xticklabels(BIN_LABELS, rotation=45 if compact else 0,
                       ha="right" if compact else "center", fontsize=7 if compact else 10)
    ax.set_ylim(0, ymax * 1.20)
    ax.set_xlim(-.6, len(counts) - .4)
    ax.set_ylabel("Trial count", fontsize=8 if compact else 11)
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for x, count in zip(positions, counts):
        ax.text(x, count + ymax * .025, str(int(count)), ha="center", va="bottom",
                fontsize=7 if compact else 11)


def make_figures(counts, summary, figures_dir):
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    ymax = max(1, int(counts["count"].max()))  # Same scale across subjects.
    for row in summary.itertuples(index=False):
        values = counts.loc[counts["subject"] == row.subject, "count"].to_numpy()
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        plot_bars(ax, values, ymax)
        ax.set_xlabel("abs1 bin")
        ax.set_title(f"{row.subject}: abs1 distribution (all behavior rows, n={row.n_rows})")
        fig.text(.5, .025, f"In six bins: {row.n_in_bins}; >3: {row.n_above_3}; "
                 f"<0: {row.n_below_0}; missing/nonfinite/nonnumeric: {row.n_invalid}",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, .07, 1, 1))
        fig.savefig(figures_dir / f"{row.subject}_abs1_bin_counts.png", dpi=180)
        plt.close(fig)
    columns = min(6, len(summary))
    rows = ceil(len(summary) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 2.7 * rows), squeeze=False)
    for ax, row in zip(axes.flat, summary.itertuples(index=False)):
        values = counts.loc[counts["subject"] == row.subject, "count"].to_numpy()
        plot_bars(ax, values, ymax, compact=True)
        ax.set_title(f"{row.subject} | n={row.n_rows}, >3={row.n_above_3}, "
                     f"other={row.n_below_0 + row.n_invalid}", fontsize=9)
    for ax in list(axes.flat)[len(summary):]:
        ax.set_visible(False)
    fig.suptitle("abs1 trial counts by subject", fontsize=16)
    fig.text(.5, .006, "Left-inclusive bins; the final bin includes 3.\n"
             "Outside/invalid counts are reported separately.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .025, 1, .97))
    fig.savefig(figures_dir / "all_subjects_abs1_bin_counts.png", dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BEHAVIOR_FILE or default_data_path())
    parser.add_argument("--subjects", nargs="+", default=SUBJECTS)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)
    print("[INPUT]", args.data.resolve())
    counts, summary = count_by_subject(read_wide_table(args.data), args.subjects)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    counts.to_csv(args.results_dir / "abs1_bin_counts.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(args.results_dir / "abs1_subject_summary.csv", index=False, encoding="utf-8-sig")
    make_figures(counts, summary, args.figures_dir)
    print(summary.to_string(index=False))
    print(f"[TOTAL] subjects={len(summary)}, rows={summary.n_rows.sum()}, "
          f"in_bins={summary.n_in_bins.sum()}, above_3={summary.n_above_3.sum()}, "
          f"below_0={summary.n_below_0.sum()}, invalid={summary.n_invalid.sum()}")
    print("[FIGURES]", args.figures_dir.resolve())
    print("[TABLES]", args.results_dir.resolve())
    return counts, summary


if __name__ == "__main__":
    main()
