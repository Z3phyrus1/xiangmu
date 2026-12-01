#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Group-level analysis across independent RNN random seeds.

Each random seed is treated as one simulated subject. Trial-level data are
summarized within seed first; group means and inferential statistics are then
computed across seeds. This avoids treating trials as independent subjects.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from sklearn.metrics import roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "results"
DEFAULT_FIGURES_ROOT = PROJECT_ROOT / "figures"

TRIAL_REQUIRED = {
    "d1",
    "d2",
    "acc1",
    "acc2",
    "acc2_no_memory",
    "label1",
    "response1",
    "label2",
    "response2",
    "response2_no_memory",
}

BINNED_REQUIRED = {
    "seed",
    "bin",
    "d_lower",
    "d_upper",
    "d_center",
    "n_decision1",
    "n_decision2",
    "decision1_accuracy",
    "decision2_accuracy_memory",
    "decision2_accuracy_h1_zero",
    "t2_minus_t1",
    "memory_gain",
}

BINNED_METRICS = (
    "decision1_accuracy",
    "decision2_accuracy_memory",
    "decision2_accuracy_h1_zero",
    "t2_minus_t1",
    "memory_gain",
)

AUC_BINNED_METRICS = (
    "decision1_auc",
    "decision2_auc_memory",
    "decision2_auc_h1_zero",
    "auc_t2_minus_t1",
    "auc_memory_gain",
)


def _mean(values: pd.Series) -> float:
    arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    return float(np.nanmean(arr)) if np.any(np.isfinite(arr)) else float("nan")


def load_seed_result(
    results_root: Union[Path, str],
    seed: int,
    *,
    stem: str = "no_bottleneck_test",
    low_threshold: float = 0.5,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Load one seed and compute one simulated-subject summary row."""
    results_root = Path(results_root)
    seed_dir = results_root / str(int(seed))
    trials_path = seed_dir / f"{stem}_trials.csv"
    binned_path = seed_dir / f"{stem}_binned.csv"
    sigma_path = seed_dir / "sigma_alpha.npy"

    missing_files = [
        str(path)
        for path in (trials_path, binned_path, sigma_path)
        if not path.exists()
    ]
    if missing_files:
        raise FileNotFoundError(
            f"Seed {seed} is incomplete; missing: {', '.join(missing_files)}"
        )

    trials = pd.read_csv(trials_path)
    missing_trial_cols = sorted(TRIAL_REQUIRED.difference(trials.columns))
    if missing_trial_cols:
        raise ValueError(
            f"Seed {seed} trial CSV is missing columns: {missing_trial_cols}"
        )

    binned = pd.read_csv(binned_path)
    missing_binned_cols = sorted(BINNED_REQUIRED.difference(binned.columns))
    if missing_binned_cols:
        raise ValueError(
            f"Seed {seed} binned CSV is missing columns: {missing_binned_cols}"
        )
    binned = binned.copy()
    binned["seed"] = int(seed)

    sigma = float(np.asarray(np.load(sigma_path)).reshape(()))

    d1 = pd.to_numeric(trials["d1"], errors="coerce").to_numpy(dtype=float)
    d2 = pd.to_numeric(trials["d2"], errors="coerce").to_numpy(dtype=float)
    acc1 = pd.to_numeric(trials["acc1"], errors="coerce").to_numpy(dtype=float)
    acc2 = pd.to_numeric(trials["acc2"], errors="coerce").to_numpy(dtype=float)
    acc2_zero = pd.to_numeric(
        trials["acc2_no_memory"], errors="coerce"
    ).to_numpy(dtype=float)

    low1 = np.isfinite(d1) & (d1 < low_threshold)
    low2 = np.isfinite(d2) & (d2 < low_threshold)

    def safe_array_mean(values: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
        selected = values if mask is None else values[mask]
        selected = selected[np.isfinite(selected)]
        return float(np.mean(selected)) if selected.size else float("nan")
    def safe_array_roc(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> float:
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        valid = np.isfinite(y_true) & np.isfinite(y_pred)
        if mask is not None:
            valid &= np.asarray(mask, dtype=bool)
        selected_y_true = y_true[valid]
        selected_y_pred = y_pred[valid]
        if selected_y_true.size == 0 or np.unique(selected_y_true).size < 2:
            return float("nan")
        return float(roc_auc_score(selected_y_true, selected_y_pred))
    mean_acc1 = safe_array_mean(acc1)
    mean_acc2 = safe_array_mean(acc2)
    mean_acc2_zero = safe_array_mean(acc2_zero)
    low_acc1 = safe_array_mean(acc1, low1)
    low_acc2 = safe_array_mean(acc2, low2)
    low_acc2_zero = safe_array_mean(acc2_zero, low2)
    
    label1 = pd.to_numeric(trials["label1"], errors="coerce").to_numpy(dtype=float)
    response1 = pd.to_numeric(trials["response1"], errors="coerce").to_numpy(dtype=float)
    label2 = pd.to_numeric(trials["label2"], errors="coerce").to_numpy(dtype=float)
    response2 = pd.to_numeric(trials["response2"], errors="coerce").to_numpy(dtype=float)
    response2_zero = pd.to_numeric(
        trials["response2_no_memory"], errors="coerce"
    ).to_numpy(dtype=float)

    # Hard-label ROC-AUC: y_true is the ground-truth label, while y_pred is
    # the model's discrete 0/1 response. The no-memory condition uses the
    # same label2 because only h1 is ablated; the Task-2 stimulus is unchanged.
    mean_roc1 = safe_array_roc(label1, response1)
    mean_roc2 = safe_array_roc(label2, response2)
    mean_roc2_zero = safe_array_roc(label2, response2_zero)
    low_roc1 = safe_array_roc(label1, response1, low1)
    low_roc2 = safe_array_roc(label2, response2, low2)
    low_roc2_zero = safe_array_roc(label2, response2_zero, low2)
    

    row = {
        "seed": int(seed),
        "sigma": sigma,
        "n_trials": int(len(trials)),
        "n_low_d1": int(np.sum(low1)),
        "n_low_d2": int(np.sum(low2)),
        "decision1_accuracy": mean_acc1,
        "decision2_accuracy_memory": mean_acc2,
        "decision2_accuracy_h1_zero": mean_acc2_zero,
        "t2_minus_t1": mean_acc2 - mean_acc1,
        "memory_gain": mean_acc2 - mean_acc2_zero,
        "low_decision1_accuracy": low_acc1,
        "low_decision2_accuracy_memory": low_acc2,
        "low_decision2_accuracy_h1_zero": low_acc2_zero,
        "low_t2_minus_t1": low_acc2 - low_acc1,
        "low_memory_gain": low_acc2 - low_acc2_zero,
        "decision1_auc": mean_roc1,
        "decision2_auc_memory": mean_roc2,
        "decision2_auc_h1_zero": mean_roc2_zero,
        "auc_t2_minus_t1": mean_roc2 - mean_roc1,
        "auc_memory_gain": mean_roc2 - mean_roc2_zero,
        "low_decision1_auc": low_roc1,
        "low_decision2_auc_memory": low_roc2,
        "low_decision2_auc_h1_zero": low_roc2_zero,
        "low_auc_t2_minus_t1": low_roc2 - low_roc1,
        "low_auc_memory_gain": low_roc2 - low_roc2_zero,
    }
    # Recompute AUC from trials, never from averaged accuracy bins. Each task
    # uses its own difficulty; both T2 conditions use the same trial subset.
    binned = binned.sort_values("bin").reset_index(drop=True)
    valid1 = np.isfinite(label1) & np.isfinite(response1)
    valid2 = np.isfinite(label2) & np.isfinite(response2) & np.isfinite(response2_zero)
    for position, interval in binned.iterrows():
        lower, upper = float(interval["d_lower"]), float(interval["d_upper"])
        last = position == len(binned) - 1
        mask1 = np.isfinite(d1) & (d1 >= lower) & ((d1 <= upper) if last else (d1 < upper)) & valid1
        mask2 = np.isfinite(d2) & (d2 >= lower) & ((d2 <= upper) if last else (d2 < upper)) & valid2
        auc1 = safe_array_roc(label1, response1, mask1)
        auc2 = safe_array_roc(label2, response2, mask2)
        auc2_zero = safe_array_roc(label2, response2_zero, mask2)
        for metric, value in zip(AUC_BINNED_METRICS, (
            auc1, auc2, auc2_zero, auc2 - auc1, auc2 - auc2_zero,
        )):
            binned.loc[position, metric] = value
        binned.loc[position, "n_auc_decision1"] = int(mask1.sum())
        binned.loc[position, "n_auc_decision2"] = int(mask2.sum())
    return row, binned


def _validate_binned_structure(binned_all: pd.DataFrame) -> None:
    """Ensure all seeds used the same discriminability bin definitions."""
    for bin_id, block in binned_all.groupby("bin", sort=True):
        for col in ("d_lower", "d_upper", "d_center"):
            vals = np.unique(np.round(pd.to_numeric(block[col]).to_numpy(float), 12))
            if len(vals) != 1:
                raise ValueError(
                    f"Inconsistent {col} for bin {bin_id} across seeds: {vals.tolist()}"
                )


def summarize_binned_across_seeds(binned_all: pd.DataFrame) -> pd.DataFrame:
    """Average bin-level metrics equally across seeds (never trial-weighted)."""
    missing = sorted(BINNED_REQUIRED.difference(binned_all.columns))
    if missing:
        raise ValueError(f"Combined binned data are missing columns: {missing}")
    _validate_binned_structure(binned_all)

    rows: List[Dict[str, float]] = []
    for bin_id, block in binned_all.groupby("bin", sort=True):
        row: Dict[str, float] = {
            "bin": int(bin_id),
            "d_lower": float(block["d_lower"].iloc[0]),
            "d_upper": float(block["d_upper"].iloc[0]),
            "d_center": float(block["d_center"].iloc[0]),
            "n_seeds": int(block["seed"].nunique()),
            "n_decision1_mean": _mean(block["n_decision1"]),
            "n_decision2_mean": _mean(block["n_decision2"]),
        }
        metrics = BINNED_METRICS + tuple(
            metric for metric in AUC_BINNED_METRICS if metric in binned_all.columns
        )
        for metric in metrics:
            values = pd.to_numeric(block[metric], errors="coerce").to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            n = int(values.size)
            mean = float(np.mean(values)) if n else float("nan")
            sd = float(np.std(values, ddof=1)) if n >= 2 else float("nan")
            sem = sd / np.sqrt(n) if n >= 2 else float("nan")
            row[f"{metric}_n"] = n
            row[f"{metric}_mean"] = mean
            row[f"{metric}_sd"] = sd
            row[f"{metric}_sem"] = sem
        rows.append(row)
    return pd.DataFrame(rows)


def one_sample_zero_test(values: Sequence[float], metric: str) -> Dict[str, float]:
    """Two-sided one-sample t-test against zero across simulated subjects."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    mean = float(np.mean(arr)) if n else float("nan")
    sd = float(np.std(arr, ddof=1)) if n >= 2 else float("nan")
    sem = sd / np.sqrt(n) if n >= 2 else float("nan")

    if n >= 2 and np.isfinite(sd) and sd > 0:
        test = stats.ttest_1samp(arr, popmean=0.0)
        t_value = float(test.statistic)
        p_value = float(test.pvalue)
        df = n - 1
        tcrit = float(stats.t.ppf(0.975, df))
        ci_low = mean - tcrit * sem
        ci_high = mean + tcrit * sem
        cohen_dz = mean / sd
    elif n >= 2 and sd == 0:
        # A constant non-zero effect has zero sampling SD; the classical t
        # statistic is infinite. Keep the result explicit rather than hiding it.
        df = n - 1
        t_value = float("inf") if mean > 0 else float("-inf") if mean < 0 else 0.0
        p_value = 0.0 if mean != 0 else 1.0
        ci_low = ci_high = mean
        cohen_dz = float("inf") if mean > 0 else float("-inf") if mean < 0 else 0.0
    else:
        df = max(n - 1, 0)
        t_value = p_value = ci_low = ci_high = cohen_dz = float("nan")

    return {
        "metric": metric,
        "null_mean": 0.0,
        "n_seeds": n,
        "mean": mean,
        "sd": sd,
        "sem": sem,
        "t": t_value,
        "df": df,
        "p_two_sided": p_value,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "cohen_dz": cohen_dz,
    }


def build_group_statistics(subject_summary: pd.DataFrame) -> pd.DataFrame:
    """Build the planned group-level null-hypothesis tests."""
    metrics = (
        "t2_minus_t1",
        "memory_gain",
        "low_t2_minus_t1",
        "low_memory_gain",
        "auc_t2_minus_t1",
        "auc_memory_gain",
        "low_auc_t2_minus_t1",
        "low_auc_memory_gain",
    )
    return pd.DataFrame(
        [one_sample_zero_test(subject_summary[m].to_numpy(float), m) for m in metrics]
    )


def plot_group_accuracy(group_binned: pd.DataFrame, path: Path) -> None:
    x = group_binned["d_center"].to_numpy(float)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    series = (
        ("decision1_accuracy", "Decision 1", "o-"),
        ("decision2_accuracy_memory", "Decision 2 (RNN memory)", "s-"),
        ("decision2_accuracy_h1_zero", "Decision 2 (h1 = 0)", "^--"),
    )
    for prefix, label, fmt in series:
        ax.errorbar(
            x,
            group_binned[f"{prefix}_mean"].to_numpy(float),
            yerr=group_binned[f"{prefix}_sem"].to_numpy(float),
            fmt=fmt,
            capsize=3,
            label=label,
        )
    ax.axhline(0.5, linestyle=":", linewidth=1)
    ax.set_xlabel("Discriminability |s| / sigma")
    ax.set_ylabel("Proportion correct (mean ± SEM across seeds)")
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(0.45, 1.02)
    ax.set_title("Group dual-decision accuracy")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_group_differences(group_binned: pd.DataFrame, path: Path) -> None:
    x = group_binned["d_center"].to_numpy(float)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for prefix, label, fmt in (
        ("t2_minus_t1", "T2 - T1", "o-"),
        ("memory_gain", "Memory gain", "s-"),
    ):
        ax.errorbar(
            x,
            group_binned[f"{prefix}_mean"].to_numpy(float),
            yerr=group_binned[f"{prefix}_sem"].to_numpy(float),
            fmt=fmt,
            capsize=3,
            label=label,
        )
    ax.axhline(0.0, linestyle=":", linewidth=1)
    ax.set_xlabel("Discriminability |s| / sigma")
    ax.set_ylabel("Accuracy difference (mean ± SEM across seeds)")
    ax.set_xlim(0.0, 2.0)
    ax.set_title("Group T2 advantage and memory gain")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_overall_effects(subject_summary: pd.DataFrame, path: Path) -> None:
    metrics = ["t2_minus_t1", "memory_gain"]
    labels = ["T2 - T1", "Memory gain"]
    fig, ax = plt.subplots(figsize=(7, 5.2))
    n = len(subject_summary)
    offsets = np.linspace(-0.10, 0.10, n) if n > 1 else np.array([0.0])
    for i, metric in enumerate(metrics):
        values = subject_summary[metric].to_numpy(float)
        finite = np.isfinite(values)
        ax.scatter(i + offsets[finite], values[finite], alpha=0.65, label=None)
        if np.sum(finite) >= 1:
            mean = float(np.mean(values[finite]))
            sem = (
                float(np.std(values[finite], ddof=1) / np.sqrt(np.sum(finite)))
                if np.sum(finite) >= 2
                else float("nan")
            )
            ax.errorbar(i, mean, yerr=sem, fmt="D", capsize=5, markersize=7)
    ax.axhline(0.0, linestyle=":", linewidth=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Accuracy difference")
    ax.set_title("Overall effects across simulated subjects")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_group_auc(group_binned: pd.DataFrame, path: Path) -> None:
    """Hard-label ROC-AUC against stimulus difficulty, mean ± seed SEM."""
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    x = group_binned["d_center"].to_numpy(float)
    for metric, label, fmt, color in (
        ("decision1_auc", "Decision 1", "o-", "#2767a0"),
        ("decision2_auc_memory", "Decision 2 (memory)", "s-", "#c87522"),
        ("decision2_auc_h1_zero", "Decision 2 (h1 = 0)", "^--", "#7b679d"),
    ):
        ax.errorbar(x, group_binned[f"{metric}_mean"].to_numpy(float),
                    yerr=group_binned[f"{metric}_sem"].to_numpy(float),
                    fmt=fmt, color=color, capsize=3, linewidth=1.7, label=label)
    ax.axhline(.5, color="#777777", linestyle=":", linewidth=1, label="AUC = 0.5")
    ax.set(xlabel="Discriminability |s| / sigma", ylabel="Hard-label ROC-AUC (mean ± SEM)",
           ylim=(0, 1.02), title="Group ROC-AUC across stimulus difficulty")
    ax.set_xlim(float(group_binned.d_lower.min()), float(group_binned.d_upper.max()))
    ax.grid(axis="y", color="#dddddd", linewidth=.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right")
    counts = group_binned[[f"{metric}_n" for metric in AUC_BINNED_METRICS[:3]]].to_numpy(int)
    fig.text(.5, .015, f"AUC from discrete 0/1 responses; valid seeds per bin: {counts.min()}–{counts.max()}.",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_group_auc_differences(group_binned: pd.DataFrame, path: Path) -> None:
    """Differences are paired within seed before group aggregation."""
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    x = group_binned["d_center"].to_numpy(float)
    for metric, label, fmt, color in (
        ("auc_t2_minus_t1", "AUC(T2 memory) - AUC(T1)", "o-", "#2767a0"),
        ("auc_memory_gain", "AUC(T2 memory) - AUC(T2 h1 = 0)", "s--", "#c87522"),
    ):
        ax.errorbar(x, group_binned[f"{metric}_mean"].to_numpy(float),
                    yerr=group_binned[f"{metric}_sem"].to_numpy(float),
                    fmt=fmt, color=color, capsize=3, linewidth=1.7, label=label)
    ax.axhline(0, color="#777777", linestyle=":", linewidth=1)
    ax.set(xlabel="Discriminability |s| / sigma", ylabel="AUC difference (mean ± SEM)",
           title="Group ROC-AUC: T2 advantage and memory gain")
    ax.set_xlim(float(group_binned.d_lower.min()), float(group_binned.d_upper.max()))
    ax.grid(axis="y", color="#dddddd", linewidth=.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="best", fontsize=9)
    counts = group_binned[["auc_t2_minus_t1_n", "auc_memory_gain_n"]].to_numpy(int)
    fig.text(.5, .015, f"Paired differences within seeds; valid seeds per bin: {counts.min()}–{counts.max()}.",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_overall_auc_effects(subject_summary: pd.DataFrame, path: Path,
                             low_threshold: float = .5) -> None:
    """Show seed effects and group means for overall and low evidence."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True)
    n = len(subject_summary)
    offsets = np.linspace(-.12, .12, n) if n > 1 else np.array([0.])
    for ax, prefix, title in zip(axes, ("", "low_"),
                                 ("All trials", f"Low evidence: d < {low_threshold:g}")):
        for position, (metric, color) in enumerate((
            ("auc_t2_minus_t1", "#2767a0"), ("auc_memory_gain", "#c87522"),
        )):
            values = subject_summary[prefix + metric].to_numpy(float)
            finite = np.isfinite(values)
            ax.scatter(position + offsets[finite], values[finite], color=color,
                       alpha=.6, s=25, zorder=2)
            result = one_sample_zero_test(values, prefix + metric)
            if result["n_seeds"]:
                error = result["sem"] if np.isfinite(result["sem"]) else None
                ax.errorbar(position, result["mean"], yerr=error, fmt="D",
                            color="#222222", capsize=5, markersize=7, zorder=3)
                annotation = f"mean {result['mean']:+.4f}\np={result['p_two_sided']:.3g}; n={result['n_seeds']}"
                ax.text(position, .96, annotation, transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=9,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=.85))
        ax.axhline(0, color="#777777", linestyle=":", linewidth=1)
        ax.set(title=title, xticks=[0, 1], xticklabels=["AUC(T2) - AUC(T1)", "Memory gain"])
        ax.set_xlim(-.5, 1.5)
        ax.margins(y=.3)
        ax.grid(axis="y", color="#dddddd", linewidth=.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Hard-label ROC-AUC difference")
    fig.suptitle("ROC-AUC effects across simulated subjects", fontsize=13)
    fig.text(.5, .015, "Dots: individual seeds; diamonds: mean ± SEM. Two-sided t-tests against zero.",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, .04, 1, .95))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_group_analysis(
    *,
    results_root: Union[Path, str] = DEFAULT_RESULTS_ROOT,
    figures_root: Union[Path, str] = DEFAULT_FIGURES_ROOT,
    seeds: Iterable[int] = range(1, 33),
    stem: str = "no_bottleneck_test",
    low_threshold: float = 0.5,
    allow_missing: bool = False,
) -> Dict[str, Path]:
    """Run the complete seed-level to group-level aggregation."""
    results_root = Path(results_root)
    figures_root = Path(figures_root)
    group_results = results_root / "group"
    group_figures = figures_root / "group"
    group_results.mkdir(parents=True, exist_ok=True)
    group_figures.mkdir(parents=True, exist_ok=True)

    subject_rows: List[Dict[str, float]] = []
    binned_frames: List[pd.DataFrame] = []
    skipped: List[int] = []

    for seed in seeds:
        try:
            row, binned = load_seed_result(
                results_root,
                int(seed),
                stem=stem,
                low_threshold=low_threshold,
            )
        except FileNotFoundError:
            if allow_missing:
                skipped.append(int(seed))
                continue
            raise
        subject_rows.append(row)
        binned_frames.append(binned)

    if not subject_rows:
        raise RuntimeError("No complete seed results were found.")

    subject_summary = pd.DataFrame(subject_rows).sort_values("seed").reset_index(drop=True)
    binned_all = pd.concat(binned_frames, ignore_index=True)
    group_binned = summarize_binned_across_seeds(binned_all)
    group_stats = build_group_statistics(subject_summary)

    subject_path = group_results / "group_subject_summary.csv"
    binned_long_path = group_results / "group_binned_all_seeds.csv"
    binned_summary_path = group_results / "group_binned_summary.csv"
    stats_path = group_results / "group_statistics.csv"
    subject_summary.to_csv(subject_path, index=False)
    binned_all.to_csv(binned_long_path, index=False)
    group_binned.to_csv(binned_summary_path, index=False)
    group_stats.to_csv(stats_path, index=False)

    accuracy_plot = group_figures / "group_accuracy_curve.png"
    difference_plot = group_figures / "group_difference_curve.png"
    overall_plot = group_figures / "group_overall_effects.png"
    plot_group_accuracy(group_binned, accuracy_plot)
    plot_group_differences(group_binned, difference_plot)
    plot_overall_effects(subject_summary, overall_plot)
    auc_plot = group_figures / "group_auc_curve.png"
    auc_difference_plot = group_figures / "group_auc_difference_curve.png"
    auc_overall_plot = group_figures / "group_auc_overall_effects.png"
    plot_group_auc(group_binned, auc_plot)
    plot_group_auc_differences(group_binned, auc_difference_plot)
    plot_overall_auc_effects(subject_summary, auc_overall_plot, low_threshold)

    print("\n===== Group-level RNN analysis =====")
    print(f"Complete seeds: {len(subject_summary)}")
    if skipped:
        print(f"Skipped incomplete seeds: {skipped}")
    print(f"Mean sigma: {subject_summary['sigma'].mean():.4f}")
    print(f"Mean Decision 1 accuracy: {subject_summary['decision1_accuracy'].mean():.4f}")
    print(
        "Mean Decision 2 accuracy (memory): "
        f"{subject_summary['decision2_accuracy_memory'].mean():.4f}"
    )
    print(
        "Mean Decision 2 accuracy (h1=0): "
        f"{subject_summary['decision2_accuracy_h1_zero'].mean():.4f}"
    )
    for metric, label in (("decision1_auc", "Decision 1"),
                          ("decision2_auc_memory", "Decision 2 (memory)"),
                          ("decision2_auc_h1_zero", "Decision 2 (h1=0)")):
        print(f"Mean {label} hard-label ROC-AUC: {subject_summary[metric].mean():.4f}")
    for _, r in group_stats.iterrows():
        print(
            f"{r['metric']}: mean={r['mean']:+.4f}, "
            f"t({int(r['df'])})={r['t']:.3f}, p={r['p_two_sided']:.6g}"
        )
    print(f"Subject summary: {subject_path}")
    print(f"Binned group summary: {binned_summary_path}")
    print(f"Statistics: {stats_path}")
    print(f"Accuracy plot: {accuracy_plot}")
    print(f"Difference plot: {difference_plot}")
    print(f"ROC-AUC plot: {auc_plot}")
    print(f"ROC-AUC difference plot: {auc_difference_plot}")
    print(f"ROC-AUC overall effects: {auc_overall_plot}")

    return {
        "subject_summary": subject_path,
        "binned_all": binned_long_path,
        "binned_summary": binned_summary_path,
        "statistics": stats_path,
        "accuracy_plot": accuracy_plot,
        "difference_plot": difference_plot,
        "overall_plot": overall_plot,
        "auc_plot": auc_plot,
        "auc_difference_plot": auc_difference_plot,
        "auc_overall_plot": auc_overall_plot,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Group-level analysis across independent RNN random seeds."
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--figures-root", type=Path, default=DEFAULT_FIGURES_ROOT)
    parser.add_argument("--start-seed", type=int, default=1)
    parser.add_argument("--end-seed", type=int, default=32)
    parser.add_argument("--stem", default="no_bottleneck_test")
    parser.add_argument("--low-threshold", type=float, default=0.5)
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Skip incomplete seeds instead of failing. Useful for interim checks.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.end_seed < args.start_seed:
        raise ValueError("--end-seed must be >= --start-seed")
    run_group_analysis(
        results_root=args.results_root,
        figures_root=args.figures_root,
        seeds=range(args.start_seed, args.end_seed + 1),
        stem=args.stem,
        low_threshold=args.low_threshold,
        allow_missing=args.allow_missing,
    )


if __name__ == "__main__":
    main()
