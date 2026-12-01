# -*- coding: utf-8 -*-
"""
11.0.group_confidence_conditioned_auc_paired_ttest.py

Group-level paired t-test for confidence-conditioned AUC.

Input
-----
../../../results/confidence_conditioned_auc/{subject}/{subject}_confidence_conditioned_auc.npz

For each lock:
    Task1 Response
    Task2 Stimulus

Curves:
    low-confidence accuracy decoding AUC
    high-confidence accuracy decoding AUC

Statistics:
    paired t-test:
        high-confidence AUC - low-confidence AUC vs 0

Figure:
    low confidence AUC line
    high confidence AUC line
    black bar = uncorrected p < 0.05
    red bar   = FDR p < 0.05

Run
---
python3 10.1.group_confidence_conditioned_auc_paired_ttest.py
"""

import re
import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import utils

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from group_plot_style import style_sliding_axis, save_sliding_figure, sliding_figure_path

from scipy.stats import ttest_1samp


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]

INPUT_ROOT = PROJECT_ROOT / "results" / "confidence_conditioned_auc"

RESULT_ROOT = PROJECT_ROOT / "results" / "group_confidence_conditioned_auc_ttest"
FIGURE_ROOT = PROJECT_ROOT / "figures" / "group_confidence_conditioned_auc_ttest"

RESULT_ROOT.mkdir(parents=True, exist_ok=True)
FIGURE_ROOT.mkdir(parents=True, exist_ok=True)


ALPHA = 0.05
MIN_SUBJECTS = 3
CHANCE_LEVEL = 0.5

SAVE_SVG = False

SIG_COLOR_UNC = "black"
SIG_COLOR_FDR = "red"
SIG_LINEWIDTH = 5


LOCKS = {
    "task1_resp": {
        "lock": "r1",
        "title": "Task1 Response",
        "time_key": "task1_resp_low_conf_auc_times",
        "low_prefix": "task1_resp_low_conf_auc",
        "high_prefix": "task1_resp_high_conf_auc",
    },
    "task2_stim": {
        "lock": "s2",
        "title": "Task2 Stimulus",
        "time_key": "task2_stim_low_conf_auc_times",
        "low_prefix": "task2_stim_low_conf_auc",
        "high_prefix": "task2_stim_high_conf_auc",
    },
}


def subject_sort_key(x):
    m = re.search(r"sub(\d+)", str(x))
    if m:
        return int(m.group(1))

    m = re.search(r"(\d+)", str(x))
    if m:
        return int(m.group(1))

    return 999999


def extract_subject_from_path(path):
    m = re.search(r"(sub\d+)", str(path))
    if m:
        return m.group(1)
    return Path(path).parent.name


def npz_scalar(x):
    try:
        if np.ndim(x) == 0:
            return x.item()
        if len(x) == 1:
            y = x[0]
            return y.item() if hasattr(y, "item") else y
    except Exception:
        pass
    return x


def status_ok(d, prefix):
    key = f"{prefix}_status"

    if key not in d.files:
        return False

    status = str(npz_scalar(d[key])).strip().lower()
    return status in ["done", "ok", "success"]


def status_message(d, prefix):
    key = f"{prefix}_message"
    if key not in d.files:
        return ""
    return str(npz_scalar(d[key]))


def times_match(t1, t2, tol=1e-8):
    if t1 is None or t2 is None:
        return False

    if len(t1) != len(t2):
        return False

    return np.allclose(t1, t2, atol=tol, rtol=0)


def sem(x):
    x = np.asarray(x, dtype=float)

    if x.shape[0] <= 1:
        return np.full(x.shape[1], np.nan)

    return np.nanstd(x, axis=0, ddof=1) / np.sqrt(x.shape[0])


def find_input_files():
    pattern = str(INPUT_ROOT / "sub*" / "sub*_confidence_conditioned_auc.npz")
    files = sorted(glob.glob(pattern))
    files = sorted(files, key=lambda f: subject_sort_key(extract_subject_from_path(f)))
    return [Path(f) for f in files]


def contiguous_true_segments(mask):
    mask = np.asarray(mask, dtype=bool)

    segments = []
    start = None

    for i, val in enumerate(mask):
        if val and start is None:
            start = i
        elif (not val) and start is not None:
            segments.append((start, i - 1))
            start = None

    if start is not None:
        segments.append((start, len(mask) - 1))

    return segments


def add_sig_segments(ax, times, sig_mask, y, color, label=None):
    segments = contiguous_true_segments(sig_mask)

    first = True

    for start, end in segments:
        ax.plot(
            [times[start], times[end]],
            [y, y],
            color=color,
            linewidth=SIG_LINEWIDTH,
            solid_capstyle="butt",
            label=label if first and label is not None else None,
            zorder=100,
        )
        first = False


def fdr_bh(pvals, alpha=0.05):
    pvals = np.asarray(pvals, dtype=float)

    reject = np.zeros_like(pvals, dtype=bool)
    p_adj = np.full_like(pvals, np.nan, dtype=float)

    finite = np.isfinite(pvals)
    p = pvals[finite]

    if p.size == 0:
        return reject, p_adj

    order = np.argsort(p)
    ranked_p = p[order]
    m = len(ranked_p)

    bh_values = ranked_p * m / np.arange(1, m + 1)
    bh_values = np.minimum.accumulate(bh_values[::-1])[::-1]
    bh_values = np.clip(bh_values, 0, 1)

    p_adj_finite = np.empty_like(p)
    p_adj_finite[order] = bh_values

    reject_finite = p_adj_finite < alpha

    p_adj[finite] = p_adj_finite
    reject[finite] = reject_finite

    return reject, p_adj


def save_figure(fig, path_base):
    path_base = Path(path_base)
    path_base.parent.mkdir(parents=True, exist_ok=True)

    png_path = path_base.with_suffix(".png")
    png_path = sliding_figure_path(png_path)
    save_sliding_figure(fig, png_path, dpi=300)
    print(f"[OK] saved figure: {png_path}")

    if SAVE_SVG:
        svg_path = path_base.with_suffix(".svg")
        svg_path = sliding_figure_path(svg_path)
        save_sliding_figure(fig, svg_path)
        print(f"[OK] saved figure: {svg_path}")


def load_group_data(lock_key, info):
    files, rejected = utils.discover_specialized_results(INPUT_ROOT, "confidence_conditioned_auc")

    subjects = []
    low_curves = []
    high_curves = []
    diff_curves = []
    skipped = [{"subject": subject, "file": "", "reason": reason}
               for subject, reason in rejected.items()]

    reference_times = None
    reference_metadata = None

    low_prefix = info["low_prefix"]
    high_prefix = info["high_prefix"]

    low_score_key = f"{low_prefix}_scores_mean"
    high_score_key = f"{high_prefix}_scores_mean"
    low_time_key = f"{low_prefix}_times"
    high_time_key = f"{high_prefix}_times"

    print("=" * 80)
    print(f"[LOAD] {lock_key}")
    print(f"[INFO] input files: {len(files)}")
    print("=" * 80)

    for f in files:
        subject = extract_subject_from_path(f)

        try:
            d = np.load(f, allow_pickle=True)
            if utils.confidence_rule_polarity(np.asarray(d["confidence_rule"]).item()) != "high_ge":
                raise ValueError("Legacy confidence high/low groups require explicit remapping or rerunning the subject producer")
            meta = utils.specialized_metadata(d, ("analysis", "confidence_rule", "auc_label", "fit_par_model", "logreg_c"))
            if reference_metadata is not None and not utils.matching_metadata(reference_metadata, meta):
                raise ValueError("analysis/preprocessing metadata differs from group reference")


            if not status_ok(d, low_prefix):
                raise RuntimeError(
                    f"{low_prefix} status bad: {status_message(d, low_prefix)}"
                )

            if not status_ok(d, high_prefix):
                raise RuntimeError(
                    f"{high_prefix} status bad: {status_message(d, high_prefix)}"
                )

            for key in [low_score_key, high_score_key, low_time_key, high_time_key]:
                if key not in d.files:
                    raise KeyError(f"Missing {key}")

            low = np.asarray(d[low_score_key], dtype=float)
            high = np.asarray(d[high_score_key], dtype=float)
            times_low = np.asarray(d[low_time_key], dtype=float)
            times_high = np.asarray(d[high_time_key], dtype=float)

            if not times_match(times_low, times_high):
                raise RuntimeError("low/high time vector mismatch")

            if low.ndim != 1 or high.ndim != 1:
                raise RuntimeError("low/high AUC curves should be 1D")

            if len(low) != len(times_low) or len(high) != len(times_low):
                raise RuntimeError("curve and time length mismatch")

            if not np.all(np.isfinite(low)):
                raise RuntimeError("low AUC contains NaN/inf")

            if not np.all(np.isfinite(high)):
                raise RuntimeError("high AUC contains NaN/inf")

            if not np.isfinite(times_low).all():
                raise ValueError("time vector contains NaN/inf")
            if reference_times is None:
                reference_times = times_low.copy()
            elif not times_match(reference_times, times_low):
                raise RuntimeError("time vector does not match group reference")

            diff = high - low

            if reference_metadata is None:
                reference_metadata = meta
            subjects.append(subject)
            low_curves.append(low)
            high_curves.append(high)
            diff_curves.append(diff)

            print(f"[OK] {subject}")

        except Exception as e:
            skipped.append({
                "subject": subject,
                "file": str(f),
                "reason": repr(e),
            })
            print(f"[SKIP] {subject}: {repr(e)}")

    if len(subjects) == 0:
        raise RuntimeError(f"No valid subjects for {lock_key}")

    order = np.argsort([subject_sort_key(s) for s in subjects])

    subjects = [subjects[i] for i in order]
    low_data = np.vstack([low_curves[i] for i in order])
    high_data = np.vstack([high_curves[i] for i in order])
    diff_data = np.vstack([diff_curves[i] for i in order])

    print(f"[INFO] valid subjects: {len(subjects)}")
    print(f"[INFO] subjects: {subjects}")
    print(f"[INFO] low_data shape: {low_data.shape}")
    print(f"[INFO] high_data shape: {high_data.shape}")
    print(f"[INFO] diff_data shape: {diff_data.shape}")

    return {
        "lock_key": lock_key,
        "subjects": subjects,
        "times": reference_times,
        "low_data": low_data,
        "high_data": high_data,
        "diff_data": diff_data,
        "skipped": skipped,
        "rejected": [{"subject": sub, "reason": reason} for sub, reason in rejected.items()],
    }


def run_paired_ttest(diff_data):
    diff_data = np.asarray(diff_data, dtype=float)

    if diff_data.ndim != 2:
        raise RuntimeError(f"diff_data should be 2D, got {diff_data.shape}")

    if diff_data.shape[0] < MIN_SUBJECTS:
        raise RuntimeError(f"Too few subjects: {diff_data.shape[0]}")

    t_vals, p_vals = ttest_1samp(
        diff_data,
        popmean=0.0,
        axis=0,
        nan_policy="raise",
    )

    reject_fdr, p_fdr = fdr_bh(p_vals, alpha=ALPHA)

    return {
        "t_vals": np.asarray(t_vals, dtype=float),
        "p_vals": np.asarray(p_vals, dtype=float),
        "p_fdr": np.asarray(p_fdr, dtype=float),
        "reject_unc": np.asarray(p_vals < ALPHA, dtype=bool),
        "reject_fdr": np.asarray(reject_fdr, dtype=bool),
    }


def plot_group(lock_key, title, group, stats, out_dir):
    times = group["times"]
    low = group["low_data"]
    high = group["high_data"]

    low_mean = np.nanmean(low, axis=0)
    high_mean = np.nanmean(high, axis=0)

    low_sem = sem(low)
    high_sem = sem(high)

    all_y = np.concatenate([
        low_mean - low_sem,
        low_mean + low_sem,
        high_mean - high_sem,
        high_mean + high_sem,
        np.array([CHANCE_LEVEL]),
    ])

    ymin = float(np.nanmin(all_y)) - 0.03
    ymax = float(np.nanmax(all_y)) + 0.05

    sig_y_unc = ymax - 0.015
    sig_y_fdr = ymax - 0.030

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(times, low_mean, linewidth=2, label="low confidence AUC")
    ax.fill_between(times, low_mean - low_sem, low_mean + low_sem, alpha=0.25)

    ax.plot(times, high_mean, linewidth=2, label="high confidence AUC")
    ax.fill_between(times, high_mean - high_sem, high_mean + high_sem, alpha=0.25)

    ax.axhline(CHANCE_LEVEL, linestyle="--", linewidth=1, color="black", label="chance")
    ax.axvline(0, linestyle="--", linewidth=1, color="black")

    add_sig_segments(
        ax=ax,
        times=times,
        sig_mask=stats["reject_unc"],
        y=sig_y_unc,
        color=SIG_COLOR_UNC,
        label="paired t-test uncorrected p < 0.05",
    )

    add_sig_segments(
        ax=ax,
        times=times,
        sig_mask=stats["reject_fdr"],
        y=sig_y_fdr,
        color=SIG_COLOR_FDR,
        label="paired t-test FDR p < 0.05",
    )

    ax.set_title(f"{title}: high vs low confidence AUC difference")
    ax.set_ylim(ymin, ymax)
    style_sliding_axis(
        ax, times, lock=LOCKS[lock_key]["lock"], metric="AUC", title=title,
        legend_kwargs={"fontsize": 9},
    )

    fig.tight_layout()

    save_figure(fig, Path(out_dir) / f"{lock_key}_high_low_confidence_auc_paired_ttest")
    plt.close(fig)


def save_group_npz(lock_key, group, stats, out_dir):
    out_path = Path(out_dir) / f"{lock_key}_group_confidence_conditioned_auc_ttest.npz"

    low = group["low_data"]
    high = group["high_data"]
    diff = group["diff_data"]

    np.savez_compressed(
        out_path,
        lock_key=np.array(lock_key),
        subjects=np.array(group["subjects"]),
        times=group["times"],
        low_auc=low,
        high_auc=high,
        diff_high_minus_low=diff,
        low_mean=np.nanmean(low, axis=0),
        high_mean=np.nanmean(high, axis=0),
        diff_mean=np.nanmean(diff, axis=0),
        low_sem=sem(low),
        high_sem=sem(high),
        diff_sem=sem(diff),
        alpha=np.array(ALPHA),
        t_vals=stats["t_vals"],
        p_vals=stats["p_vals"],
        p_fdr=stats["p_fdr"],
        reject_unc=stats["reject_unc"],
        reject_fdr=stats["reject_fdr"],
    )

    print(f"[OK] saved npz: {out_path}")


def save_timepoint_csv(lock_key, group, stats, out_dir):
    low = group["low_data"]
    high = group["high_data"]
    diff = group["diff_data"]

    df = pd.DataFrame({
        "time": group["times"],
        "low_auc_mean": np.nanmean(low, axis=0),
        "low_auc_sem": sem(low),
        "high_auc_mean": np.nanmean(high, axis=0),
        "high_auc_sem": sem(high),
        "diff_high_minus_low_mean": np.nanmean(diff, axis=0),
        "diff_high_minus_low_sem": sem(diff),
        "t_high_minus_low": stats["t_vals"],
        "p_uncorrected": stats["p_vals"],
        "p_fdr": stats["p_fdr"],
        "sig_uncorrected_p05": stats["reject_unc"].astype(int),
        "sig_fdr_p05": stats["reject_fdr"].astype(int),
        "n_subjects": low.shape[0],
    })

    out_path = Path(out_dir) / f"{lock_key}_timepoint_paired_ttest.csv"
    df.to_csv(out_path, index=False)

    print(f"[OK] saved csv: {out_path}")

    return df


def save_skipped(lock_key, skipped, out_dir):
    out_path = Path(out_dir) / f"{lock_key}_skipped_subjects.csv"
    pd.DataFrame(skipped).to_csv(out_path, index=False)
    print(f"[OK] saved skipped: {out_path}")


def analyze_lock(lock_key, info):
    title = info["title"]

    result_dir = RESULT_ROOT / lock_key
    figure_dir = FIGURE_ROOT / lock_key

    result_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    group = load_group_data(lock_key, info)

    if len(group["subjects"]) < MIN_SUBJECTS:
        raise RuntimeError(
            f"Too few valid subjects for {lock_key}: {len(group['subjects'])}"
        )

    pd.DataFrame({"subject": group["subjects"]}).to_csv(result_dir / "included_subjects.csv", index=False)
    pd.DataFrame(group["skipped"], columns=["subject", "file", "reason"]).to_csv(
        result_dir / "skipped_subjects.csv", index=False)
    pd.DataFrame(group["rejected"], columns=["subject", "reason"]).to_csv(
        result_dir / "rejected_subjects.csv", index=False)
    save_skipped(lock_key, group["skipped"], result_dir)

    stats = run_paired_ttest(group["diff_data"])

    save_group_npz(lock_key, group, stats, result_dir)
    save_timepoint_csv(lock_key, group, stats, result_dir)

    plot_group(lock_key, title, group, stats, figure_dir)

    return {
        "lock": lock_key,
        "title": title,
        "n_subjects": len(group["subjects"]),
        "subjects": ",".join(group["subjects"]),
        "n_skipped": len(group["skipped"]),
        "min_p_uncorrected": float(np.nanmin(stats["p_vals"])),
        "n_sig_uncorrected_p05": int(np.sum(stats["reject_unc"])),
        "min_p_fdr": float(np.nanmin(stats["p_fdr"])),
        "n_sig_fdr_p05": int(np.sum(stats["reject_fdr"])),
    }


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    print("=" * 80)
    print("[START] group confidence-conditioned AUC paired t-test")
    print(f"INPUT_ROOT: {INPUT_ROOT}")
    print(f"RESULT_ROOT: {RESULT_ROOT}")
    print(f"FIGURE_ROOT: {FIGURE_ROOT}")
    print(f"ALPHA: {ALPHA}")
    print("=" * 80)

    summaries = []

    for lock_key, info in LOCKS.items():
        print("\n" + "#" * 80)
        print(f"[LOCK] {lock_key}: {info['title']}")
        print("#" * 80)

        try:
            summary = analyze_lock(lock_key, info)
            summaries.append(summary)

        except Exception as e:
            print(f"[ERROR] lock failed: {lock_key}")
            print(f"  error: {repr(e)}")

            summaries.append({
                "lock": lock_key,
                "title": info["title"],
                "error": repr(e),
            })

    summary_df = pd.DataFrame(summaries)

    summary_path = RESULT_ROOT / "group_confidence_conditioned_auc_ttest_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print(f"[OK] saved summary: {summary_path}")

    print("\n" + "=" * 80)
    print("[SUMMARY]")
    print(summary_df.to_string(index=False))
    print("=" * 80)

    print("[DONE] group confidence-conditioned AUC paired t-test")


if __name__ == "__main__":
    main()
