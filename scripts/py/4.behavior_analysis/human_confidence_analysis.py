#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Human confidence-effect analysis for the dual-decision behavioral data.

Core definition used here (per participant):

    ConfidenceEffect = (T2 - T1)_{dual=1} - (T2 - T1)_{dual=0}

Mapping requested by the experimenter:
    dual = 0  -> H1 = 0 / no carry-over confidence state
    dual = 1  -> H1 != 0 / confidence state available

The script reports both:
1) the raw, all-trial participant-level effect; and
2) the same effect across absolute-s ranges. The analysis uses abs(s), so
   positive and negative evidence with the same magnitude are pooled.

At each |s| range, the participant-level confidence effect is tested against 0.
Multiple comparisons across |s| ranges are controlled with Benjamini-Hochberg
FDR; significant ranges are marked with stars on the figures.
"""

import argparse
import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


# -----------------------------------------------------------------------------
# Defaults: edit these if needed, or override with command-line arguments.
# -----------------------------------------------------------------------------
DEFAULT_DATA_PATH = r"D:\xiangmu\data\behavior_for_behavior\data_nu.txt"
DEFAULT_RESULTS_DIR = r"D:\xiangmu\results\behavior_human_confidence"
DEFAULT_FIGURES_DIR = r"D:\xiangmu\figures\behavior_human_confidence"

# s is continuous, so nearby absolute-s values are pooled in bins. By default
# the bin width is 0.5 and the upper edge is generated from the observed data,
# ensuring that the complete |s| range is retained rather than truncating at 3.
DEFAULT_BIN_WIDTH = 0.5
DEFAULT_BIN_EDGES = [0.0, 0.5, 1.0]  # fallback/example; data-driven edges are default


REQUIRED_COLUMNS = {"id", "dual", "decision", "acc", "s"}


def read_behavior(path):
    """Read the semicolon-separated behavioral file and validate its schema."""
    df = pd.read_csv(path, sep=";")
    validate_behavior(df)
    return df


def validate_behavior(df):
    missing = sorted(REQUIRED_COLUMNS.difference(df.columns))
    if missing:
        raise ValueError("Missing required columns: %s" % missing)

    dual_values = set(pd.Series(df["dual"]).dropna().astype(int).unique())
    decision_values = set(pd.Series(df["decision"]).dropna().astype(int).unique())
    acc_values = set(pd.Series(df["acc"]).dropna().astype(int).unique())

    if not dual_values.issubset({0, 1}):
        raise ValueError("dual must contain only 0/1; found %s" % sorted(dual_values))
    if not decision_values.issubset({1, 2}):
        raise ValueError(
            "decision must contain only 1/2; found %s" % sorted(decision_values)
        )
    if not acc_values.issubset({0, 1}):
        raise ValueError("acc must contain only 0/1; found %s" % sorted(acc_values))


def _cell_table(df, index_cols):
    """Create mean accuracy and trial-count tables for dual x decision cells."""
    grouped = (
        df.groupby(index_cols + ["dual", "decision"], observed=True)["acc"]
        .agg(["mean", "size"])
        .reset_index()
    )
    means = grouped.pivot(index=index_cols, columns=["dual", "decision"], values="mean")
    counts = grouped.pivot(index=index_cols, columns=["dual", "decision"], values="size")

    required_cells = [(0, 1), (0, 2), (1, 1), (1, 2)]
    missing_cells = [cell for cell in required_cells if cell not in means.columns]
    if missing_cells:
        raise ValueError("Dataset is missing dual/decision cells: %s" % missing_cells)

    complete = means[required_cells].notna().all(axis=1)
    means = means.loc[complete]
    counts = counts.loc[complete]
    return means, counts


def _build_effect_table(means, counts):
    out = pd.DataFrame(index=means.index)

    out["t1_h1_zero"] = means[(0, 1)]
    out["t2_h1_zero"] = means[(0, 2)]
    out["t1_h1_nonzero"] = means[(1, 1)]
    out["t2_h1_nonzero"] = means[(1, 2)]

    out["t2_minus_t1_h1_zero"] = out["t2_h1_zero"] - out["t1_h1_zero"]
    out["t2_minus_t1_h1_nonzero"] = (
        out["t2_h1_nonzero"] - out["t1_h1_nonzero"]
    )
    out["confidence_effect"] = (
        out["t2_minus_t1_h1_nonzero"] - out["t2_minus_t1_h1_zero"]
    )

    out["n_t1_h1_zero"] = counts[(0, 1)].astype(int)
    out["n_t2_h1_zero"] = counts[(0, 2)].astype(int)
    out["n_t1_h1_nonzero"] = counts[(1, 1)].astype(int)
    out["n_t2_h1_nonzero"] = counts[(1, 2)].astype(int)
    return out.reset_index()


def compute_subject_confidence(df):
    """Compute one raw confidence-effect value per participant.

    confidence_effect = (T2-T1)dual1 - (T2-T1)dual0
    """
    validate_behavior(df)
    means, counts = _cell_table(df, ["id"])
    return _build_effect_table(means, counts).sort_values("id").reset_index(drop=True)


def _make_bin_labels(bin_edges):
    labels = []
    for left, right in zip(bin_edges[:-1], bin_edges[1:]):
        labels.append("[%.1f, %.1f)" % (left, right))
    return labels


def _data_driven_abs_s_edges(df, bin_width=DEFAULT_BIN_WIDTH):
    """Create 0-based |s| bin edges that cover every finite s value."""
    if not np.isfinite(bin_width) or bin_width <= 0:
        raise ValueError("bin_width must be a positive finite number")
    s = pd.to_numeric(df["s"], errors="coerce").abs()
    finite = s[np.isfinite(s)]
    if finite.empty:
        raise ValueError("s contains no finite numeric values")
    max_abs_s = float(finite.max())
    upper = max(bin_width, math.ceil(max_abs_s / bin_width) * bin_width)
    # Add one extra edge only when max lies exactly on the nominal upper edge,
    # because pd.cut with right=False excludes the right endpoint.
    if np.isclose(max_abs_s, upper):
        upper += bin_width
    n_steps = int(round(upper / bin_width))
    return [i * bin_width for i in range(n_steps + 1)]


def compute_binned_confidence(df, bin_edges=None, bin_width=DEFAULT_BIN_WIDTH):
    """Compute the difference-of-differences within absolute-s ranges.

    The behavioral column ``s`` is transformed to ``abs(s)`` before binning.
    Thus, e.g. s=-1.2 and s=+1.2 contribute to the same difficulty range.
    No additional sigma conversion is performed. Only participant-range
    combinations containing all four dual x decision cells are retained.
    """
    validate_behavior(df)
    if bin_edges is None:
        bin_edges = _data_driven_abs_s_edges(df, bin_width=bin_width)
    bin_edges = list(map(float, bin_edges))
    if len(bin_edges) < 2 or any(b <= a for a, b in zip(bin_edges[:-1], bin_edges[1:])):
        raise ValueError("bin_edges must be strictly increasing")
    if bin_edges[0] < 0:
        raise ValueError("absolute-s bin edges must be non-negative")

    work = df.copy()
    work["abs_s"] = pd.to_numeric(work["s"], errors="coerce").abs()
    labels = _make_bin_labels(bin_edges)
    work["abs_s_bin_label"] = pd.cut(
        work["abs_s"],
        bins=bin_edges,
        right=False,
        include_lowest=True,
        labels=labels,
    )
    work = work.dropna(subset=["abs_s_bin_label"]).copy()

    means, counts = _cell_table(work, ["id", "abs_s_bin_label"])
    out = _build_effect_table(means, counts)

    label_to_index = {label: i for i, label in enumerate(labels)}
    out["abs_s_bin_index"] = (
        out["abs_s_bin_label"].astype(str).map(label_to_index).astype(int)
    )
    out["abs_s_left"] = out["abs_s_bin_index"].map(lambda i: bin_edges[i])
    out["abs_s_right"] = out["abs_s_bin_index"].map(lambda i: bin_edges[i + 1])
    out["abs_s_center"] = (out["abs_s_left"] + out["abs_s_right"]) / 2.0

    # Backward-compatible aliases used internally by the plotting/summary code.
    out["bin_label"] = out["abs_s_bin_label"]
    out["bin_index"] = out["abs_s_bin_index"]
    out["bin_left"] = out["abs_s_left"]
    out["bin_right"] = out["abs_s_right"]
    out["bin_center"] = out["abs_s_center"]

    return out.sort_values(["id", "abs_s_bin_index"]).reset_index(drop=True)


def compute_matched_subject_confidence(binned):
    """Equal-weight the available absolute-s ranges within participant."""
    return (
        binned.groupby("id", as_index=False)
        .agg(
            confidence_effect_matched=("confidence_effect", "mean"),
            n_complete_bins=("confidence_effect", "size"),
        )
        .sort_values("id")
        .reset_index(drop=True)
    )


def _one_sample_test(values, metric):
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    n = int(values.size)
    if n == 0:
        return {
            "metric": metric,
            "n": 0,
            "mean": np.nan,
            "sd": np.nan,
            "sem": np.nan,
            "t": np.nan,
            "df": np.nan,
            "p_two_sided": np.nan,
            "ci95_low": np.nan,
            "ci95_high": np.nan,
            "cohen_dz": np.nan,
        }

    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if n >= 2 else np.nan
    sem = float(sd / math.sqrt(n)) if n >= 2 else np.nan

    if n >= 2 and sd > 0:
        test = stats.ttest_1samp(values, popmean=0.0)
        t_value = float(test.statistic)
        p_value = float(test.pvalue)
        dfree = n - 1
        crit = float(stats.t.ppf(0.975, dfree))
        ci_low = mean - crit * sem
        ci_high = mean + crit * sem
        dz = mean / sd
    elif n >= 2 and sd == 0:
        dfree = n - 1
        t_value = np.inf if mean > 0 else -np.inf if mean < 0 else 0.0
        p_value = 0.0 if mean != 0 else 1.0
        ci_low = ci_high = mean
        dz = np.inf if mean > 0 else -np.inf if mean < 0 else 0.0
    else:
        t_value = p_value = ci_low = ci_high = dz = np.nan
        dfree = np.nan

    return {
        "metric": metric,
        "n": n,
        "mean": mean,
        "sd": sd,
        "sem": sem,
        "t": t_value,
        "df": dfree,
        "p_two_sided": p_value,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "cohen_dz": dz,
    }


def benjamini_hochberg(p_values):
    """Benjamini-Hochberg FDR correction, preserving original order."""
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan, dtype=float)
    valid = np.isfinite(p)
    if not np.any(valid):
        return out

    pv = p[valid]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    adjusted_ranked = ranked * m / np.arange(1, m + 1, dtype=float)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted_ranked = np.clip(adjusted_ranked, 0.0, 1.0)
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = adjusted_ranked
    out[valid] = adjusted
    return out


def significance_label(p_value):
    """Return star label for an FDR-adjusted p value."""
    if not np.isfinite(p_value) or p_value >= 0.05:
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    return "*"


def summarize_overall(subject, matched_subject=None):
    rows = [
        _one_sample_test(subject["t2_minus_t1_h1_zero"], "T2-T1_H1_zero"),
        _one_sample_test(subject["t2_minus_t1_h1_nonzero"], "T2-T1_H1_nonzero"),
        _one_sample_test(subject["confidence_effect"], "confidence_effect_raw"),
    ]
    if matched_subject is not None and len(matched_subject):
        rows.append(
            _one_sample_test(
                matched_subject["confidence_effect_matched"],
                "confidence_effect_abs_s_matched",
            )
        )
    return pd.DataFrame(rows)


def summarize_binned(binned):
    rows = []
    for (bin_index, bin_label, left, right, center), block in binned.groupby(
        ["bin_index", "bin_label", "bin_left", "bin_right", "bin_center"],
        observed=True,
        sort=True,
    ):
        test = _one_sample_test(block["confidence_effect"], "confidence_effect")
        row = {
            "bin_index": int(bin_index),
            "bin_label": str(bin_label),
            "bin_left": float(left),
            "bin_right": float(right),
            "bin_center": float(center),
            "n_subjects": int(block["id"].nunique()),
            "confidence_effect_mean": test["mean"],
            "confidence_effect_sd": test["sd"],
            "confidence_effect_sem": test["sem"],
            "t": test["t"],
            "df": test["df"],
            "p_two_sided": test["p_two_sided"],
            "ci95_low": test["ci95_low"],
            "ci95_high": test["ci95_high"],
            "cohen_dz": test["cohen_dz"],
            "t2_minus_t1_h1_zero_mean": float(block["t2_minus_t1_h1_zero"].mean()),
            "t2_minus_t1_h1_nonzero_mean": float(
                block["t2_minus_t1_h1_nonzero"].mean()
            ),
        }
        rows.append(row)

    out = pd.DataFrame(rows).sort_values("bin_index").reset_index(drop=True)
    out["p_fdr_bh"] = benjamini_hochberg(out["p_two_sided"].to_numpy(float))
    out["significant_raw"] = out["p_two_sided"] < 0.05
    out["significant_fdr"] = out["p_fdr_bh"] < 0.05
    out["significance_label"] = out["p_fdr_bh"].map(significance_label)
    return out


def plot_subject_confidence(subject, output_path):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(subject))
    y = subject["confidence_effect"].to_numpy(float)
    ax.scatter(x, y, s=45)
    ax.axhline(0.0, linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(subject["id"].astype(str), rotation=45)
    ax.set_xlabel("Participant")
    ax.set_ylabel("Confidence effect")
    ax.set_title("Human confidence effect: (T2-T1)dual=1 - (T2-T1)dual=0")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _annotate_significant_s_ranges(ax, summary, y_values, sem_values):
    """Add FDR-significance stars above/below the plotted confidence effect."""
    finite_y = np.asarray(y_values, dtype=float)
    finite_sem = np.nan_to_num(np.asarray(sem_values, dtype=float), nan=0.0)
    scale = np.nanmax(np.abs(finite_y) + finite_sem) if len(finite_y) else 0.1
    offset = max(0.025, 0.08 * scale)
    for i, row in summary.reset_index(drop=True).iterrows():
        label = str(row.get("significance_label", ""))
        if not label:
            continue
        y = finite_y[i]
        sem = finite_sem[i]
        ypos = y + sem + offset if y >= 0 else y - sem - offset
        va = "bottom" if y >= 0 else "top"
        ax.text(float(row["bin_center"]), ypos, label, ha="center", va=va, fontsize=12)


def plot_binned_confidence(summary, output_path):
    fig, ax = plt.subplots(figsize=(10, 5.8))
    x = summary["bin_center"].to_numpy(float)
    y = summary["confidence_effect_mean"].to_numpy(float)
    sem = summary["confidence_effect_sem"].to_numpy(float)
    ax.errorbar(x, y, yerr=sem, fmt="o-", capsize=4)
    ax.axhline(0.0, linestyle="--", linewidth=1)
    _annotate_significant_s_ranges(ax, summary, y, sem)
    low = float(np.nanmin(y - np.nan_to_num(sem, nan=0.0)))
    high = float(np.nanmax(y + np.nan_to_num(sem, nan=0.0)))
    span = max(high - low, 0.1)
    ax.set_ylim(low - 0.16 * span, high + 0.16 * span)
    ax.set_xticks(x)
    ax.set_xticklabels(summary["bin_label"].astype(str), rotation=45, ha="right")
    ax.set_xlabel("|s|")
    ax.set_ylabel("Confidence effect (mean ± SEM across participants)")
    ax.set_title("Confidence effect across |s| (* FDR q<.05, ** q<.01, *** q<.001)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_t2_minus_t1_by_s(summary, output_path):
    """Show the two T2-T1 curves; stars test their paired difference."""
    fig, ax = plt.subplots(figsize=(10, 5.8))
    x = summary["bin_center"].to_numpy(float)
    zero = summary["t2_minus_t1_h1_zero_mean"].to_numpy(float)
    nonzero = summary["t2_minus_t1_h1_nonzero_mean"].to_numpy(float)
    ax.plot(x, zero, "o-", label="dual=0 (H1=0)")
    ax.plot(x, nonzero, "s-", label="dual=1 (H1!=0)")
    ax.axhline(0.0, linestyle="--", linewidth=1)

    ymax = np.maximum(zero, nonzero)
    spread = max(0.03, 0.08 * np.nanmax(np.abs(np.r_[zero, nonzero])))
    for i, row in summary.reset_index(drop=True).iterrows():
        label = str(row.get("significance_label", ""))
        if label:
            ax.text(float(row["bin_center"]), ymax[i] + spread, label,
                    ha="center", va="bottom", fontsize=12)

    ax.set_xticks(x)
    ax.set_xticklabels(summary["bin_label"].astype(str), rotation=45, ha="right")
    ax.set_xlabel("|s|")
    ax.set_ylabel("T2 - T1 accuracy")
    ax.set_title("T2-T1 by dual condition across |s| (stars: paired confidence-effect test, FDR corrected)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

def plot_t1_t2_condition(subject, output_path):
    # Participant-level means first, then group means: participants have equal weight.
    labels = ["T1\nH1=0", "T2\nH1=0", "T1\nH1!=0", "T2\nH1!=0"]
    cols = ["t1_h1_zero", "t2_h1_zero", "t1_h1_nonzero", "t2_h1_nonzero"]
    means = [float(subject[c].mean()) for c in cols]
    sems = [float(stats.sem(subject[c], nan_policy="omit")) for c in cols]

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    x = np.arange(len(labels))
    ax.errorbar(x, means, yerr=sems, fmt="o", capsize=5, markersize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Accuracy (mean ± SEM across participants)")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Human T1/T2 accuracy by H1 condition")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)



# -----------------------------------------------------------------------------
# 2D |s1| x |s2| analysis (appended to the original 1D script)
# -----------------------------------------------------------------------------
DEFAULT_MIN_SUBJECTS_2D = 5
TRIAL_KEY_CANDIDATE_SETS = [
    ["id", "id_sess", "session", "block", "trial", "dual"],
    ["id", "id_sess", "block", "trial", "dual"],
    ["id", "id_session", "session", "block", "trial", "dual"],
    ["id", "session", "block", "trial", "dual"],
    ["id", "block", "trial", "dual"],
]


def choose_trial_keys(df):
    """Find the columns that uniquely identify one trial within one condition."""
    for keys in TRIAL_KEY_CANDIDATE_SETS:
        if not all(col in df.columns for col in keys):
            continue
        grouped = df.groupby(keys, observed=True)["decision"].agg(["nunique", "count"])
        if (grouped["nunique"] == 2).all() and (grouped["count"] == 2).all():
            return keys
    raise ValueError(
        "Could not identify a valid trial key set. Expected one decision-1 row "
        "and one decision-2 row per trial."
    )


def build_trial_table(df):
    """Collapse the long behavioral table into one row per trial.

    Output columns include:
        acc1, acc2, s1, s2, abs_s1, abs_s2
    """
    validate_behavior(df)
    keys = choose_trial_keys(df)
    pivot = df.pivot_table(
        index=keys,
        columns="decision",
        values=["acc", "s"],
        aggfunc="first",
    )
    required_cols = [("acc", 1), ("acc", 2), ("s", 1), ("s", 2)]
    missing_cols = [col for col in required_cols if col not in pivot.columns]
    if missing_cols:
        raise ValueError(
            "Missing decision-specific trial columns after pivot: %s" % missing_cols
        )

    trial_df = pivot[required_cols].dropna().copy()
    trial_df.columns = ["acc1", "acc2", "s1", "s2"]
    trial_df = trial_df.reset_index()
    trial_df["abs_s1"] = pd.to_numeric(trial_df["s1"], errors="coerce").abs()
    trial_df["abs_s2"] = pd.to_numeric(trial_df["s2"], errors="coerce").abs()
    trial_df = trial_df.dropna(subset=["abs_s1", "abs_s2"]).copy()
    return trial_df


def compute_binned_confidence_2d(df, bin_edges=None, bin_width=DEFAULT_BIN_WIDTH):
    """Compute participant-level confidence effect in |s1| x |s2| cells.

    confidence_effect = (T2-T1)dual=1 - (T2-T1)dual=0
    """
    validate_behavior(df)
    if bin_edges is None:
        bin_edges = _data_driven_abs_s_edges(df, bin_width=bin_width)
    bin_edges = list(map(float, bin_edges))
    if len(bin_edges) < 2 or any(b <= a for a, b in zip(bin_edges[:-1], bin_edges[1:])):
        raise ValueError("bin_edges must be strictly increasing")
    if bin_edges[0] < 0:
        raise ValueError("absolute-s bin edges must be non-negative")

    labels = _make_bin_labels(bin_edges)
    label_to_index = {label: i for i, label in enumerate(labels)}

    trials = build_trial_table(df)
    trials["abs_s1_bin_label"] = pd.cut(
        trials["abs_s1"],
        bins=bin_edges,
        right=False,
        include_lowest=True,
        labels=labels,
    )
    trials["abs_s2_bin_label"] = pd.cut(
        trials["abs_s2"],
        bins=bin_edges,
        right=False,
        include_lowest=True,
        labels=labels,
    )
    trials = trials.dropna(subset=["abs_s1_bin_label", "abs_s2_bin_label"]).copy()

    grouped = (
        trials.groupby(["id", "abs_s1_bin_label", "abs_s2_bin_label", "dual"], observed=True)
        [["acc1", "acc2"]]
        .agg(t1_mean=("acc1", "mean"), t2_mean=("acc2", "mean"), n_trials=("acc1", "size"))
        .reset_index()
    )

    wide = grouped.pivot_table(
        index=["id", "abs_s1_bin_label", "abs_s2_bin_label"],
        columns="dual",
        values=["t1_mean", "t2_mean", "n_trials"],
        observed=True,
    )
    required = [
        ("t1_mean", 0),
        ("t2_mean", 0),
        ("t1_mean", 1),
        ("t2_mean", 1),
        ("n_trials", 0),
        ("n_trials", 1),
    ]
    missing = [col for col in required if col not in wide.columns]
    if missing:
        raise ValueError("Missing dual-condition columns after 2D aggregation: %s" % missing)

    wide = wide.dropna(subset=required).reset_index().copy()
    out = pd.DataFrame()
    out["id"] = wide["id"]
    out["abs_s1_bin_label"] = wide["abs_s1_bin_label"].astype(str)
    out["abs_s2_bin_label"] = wide["abs_s2_bin_label"].astype(str)
    out["abs_s1_bin_index"] = out["abs_s1_bin_label"].map(label_to_index).astype(int)
    out["abs_s2_bin_index"] = out["abs_s2_bin_label"].map(label_to_index).astype(int)
    out["abs_s1_left"] = out["abs_s1_bin_index"].map(lambda i: bin_edges[i])
    out["abs_s1_right"] = out["abs_s1_bin_index"].map(lambda i: bin_edges[i + 1])
    out["abs_s2_left"] = out["abs_s2_bin_index"].map(lambda i: bin_edges[i])
    out["abs_s2_right"] = out["abs_s2_bin_index"].map(lambda i: bin_edges[i + 1])
    out["abs_s1_center"] = (out["abs_s1_left"] + out["abs_s1_right"]) / 2.0
    out["abs_s2_center"] = (out["abs_s2_left"] + out["abs_s2_right"]) / 2.0

    out["t1_h1_zero"] = wide[("t1_mean", 0)]
    out["t2_h1_zero"] = wide[("t2_mean", 0)]
    out["t1_h1_nonzero"] = wide[("t1_mean", 1)]
    out["t2_h1_nonzero"] = wide[("t2_mean", 1)]
    out["n_trials_h1_zero"] = wide[("n_trials", 0)].astype(int)
    out["n_trials_h1_nonzero"] = wide[("n_trials", 1)].astype(int)
    out["t2_minus_t1_h1_zero"] = out["t2_h1_zero"] - out["t1_h1_zero"]
    out["t2_minus_t1_h1_nonzero"] = out["t2_h1_nonzero"] - out["t1_h1_nonzero"]
    out["confidence_effect"] = (
        out["t2_minus_t1_h1_nonzero"] - out["t2_minus_t1_h1_zero"]
    )
    return out.sort_values(["id", "abs_s1_bin_index", "abs_s2_bin_index"]).reset_index(drop=True)


def summarize_binned_2d(binned_2d, min_subjects=DEFAULT_MIN_SUBJECTS_2D):
    rows = []
    for key, block in binned_2d.groupby(
        [
            "abs_s1_bin_index",
            "abs_s2_bin_index",
            "abs_s1_bin_label",
            "abs_s2_bin_label",
            "abs_s1_left",
            "abs_s1_right",
            "abs_s2_left",
            "abs_s2_right",
            "abs_s1_center",
            "abs_s2_center",
        ],
        observed=True,
        sort=True,
    ):
        (
            s1_idx,
            s2_idx,
            s1_label,
            s2_label,
            s1_left,
            s1_right,
            s2_left,
            s2_right,
            s1_center,
            s2_center,
        ) = key
        test = _one_sample_test(block["confidence_effect"], "confidence_effect")
        rows.append(
            {
                "abs_s1_bin_index": int(s1_idx),
                "abs_s2_bin_index": int(s2_idx),
                "abs_s1_bin_label": str(s1_label),
                "abs_s2_bin_label": str(s2_label),
                "abs_s1_left": float(s1_left),
                "abs_s1_right": float(s1_right),
                "abs_s2_left": float(s2_left),
                "abs_s2_right": float(s2_right),
                "abs_s1_center": float(s1_center),
                "abs_s2_center": float(s2_center),
                "n_subjects": int(block["id"].nunique()),
                "confidence_effect_mean": test["mean"],
                "confidence_effect_sd": test["sd"],
                "confidence_effect_sem": test["sem"],
                "t": test["t"],
                "df": test["df"],
                "p_two_sided": test["p_two_sided"],
                "ci95_low": test["ci95_low"],
                "ci95_high": test["ci95_high"],
                "cohen_dz": test["cohen_dz"],
                "t2_minus_t1_h1_zero_mean": float(block["t2_minus_t1_h1_zero"].mean()),
                "t2_minus_t1_h1_nonzero_mean": float(block["t2_minus_t1_h1_nonzero"].mean()),
            }
        )

    out = pd.DataFrame(rows).sort_values(["abs_s1_bin_index", "abs_s2_bin_index"]).reset_index(drop=True)
    if out.empty:
        out["included_for_fdr"] = []
        out["p_fdr_bh"] = []
        out["significant_raw"] = []
        out["significant_fdr"] = []
        out["significance_label"] = []
        return out

    out["included_for_fdr"] = out["n_subjects"] >= int(min_subjects)
    out["p_fdr_bh"] = np.nan
    valid = out["included_for_fdr"] & np.isfinite(out["p_two_sided"])
    if valid.any():
        out.loc[valid, "p_fdr_bh"] = benjamini_hochberg(
            out.loc[valid, "p_two_sided"].to_numpy(float)
        )
    out["significant_raw"] = out["included_for_fdr"] & (out["p_two_sided"] < 0.05)
    out["significant_fdr"] = out["included_for_fdr"] & (out["p_fdr_bh"] < 0.05)
    out["significance_label"] = out["p_fdr_bh"].map(significance_label)
    return out


def _build_2d_matrices(summary_2d, min_subjects=DEFAULT_MIN_SUBJECTS_2D):
    work = summary_2d.copy()
    work.loc[work["n_subjects"] < int(min_subjects), "confidence_effect_mean"] = np.nan

    x_indices = sorted(work["abs_s1_bin_index"].unique().tolist())
    y_indices = sorted(work["abs_s2_bin_index"].unique().tolist())
    x_map = {idx: i for i, idx in enumerate(x_indices)}
    y_map = {idx: i for i, idx in enumerate(y_indices)}

    grid = np.full((len(y_indices), len(x_indices)), np.nan, dtype=float)
    n_grid = np.full((len(y_indices), len(x_indices)), np.nan, dtype=float)
    label_grid = np.full((len(y_indices), len(x_indices)), "", dtype=object)

    x_labels = (
        work.drop_duplicates("abs_s1_bin_index")
        .sort_values("abs_s1_bin_index")["abs_s1_bin_label"]
        .astype(str)
        .tolist()
    )
    y_labels = (
        work.drop_duplicates("abs_s2_bin_index")
        .sort_values("abs_s2_bin_index")["abs_s2_bin_label"]
        .astype(str)
        .tolist()
    )

    for _, row in summary_2d.iterrows():
        xi = x_map[int(row["abs_s1_bin_index"])]
        yi = y_map[int(row["abs_s2_bin_index"])]
        n_grid[yi, xi] = float(row["n_subjects"])
        if row["n_subjects"] < int(min_subjects):
            continue
        if pd.notna(row["confidence_effect_mean"]):
            value = float(row["confidence_effect_mean"])
            grid[yi, xi] = value
            star = str(row.get("significance_label", ""))
            label_grid[yi, xi] = f"{value:.2f}" + (f"\n{star}" if star else "")

    return grid, n_grid, label_grid, x_labels, y_labels


def plot_binned_confidence_2d(summary_2d, output_path, min_subjects=DEFAULT_MIN_SUBJECTS_2D):
    grid, _, label_grid, x_labels, y_labels = _build_2d_matrices(
        summary_2d, min_subjects=min_subjects
    )
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad(color="#e8e8e8")
    finite = grid[np.isfinite(grid)]
    vmax = float(np.nanmax(np.abs(finite))) if finite.size else 0.1
    vmax = max(vmax, 0.1)

    fig_w = max(8.0, 0.72 * len(x_labels) + 3.0)
    fig_h = max(6.5, 0.72 * len(y_labels) + 2.6)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(grid, origin="lower", cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Confidence effect = (T2-T1)dual=1 - (T2-T1)dual=0")

    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_xticklabels(x_labels, rotation=45, ha="right")
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("|s1|")
    ax.set_ylabel("|s2|")
    ax.set_title(
        "Human |s1| x |s2| confidence-effect heatmap\n"
        f"cell text = group mean; stars = FDR-corrected one-sample test; blank cells: n < {min_subjects}"
    )
    ax.set_xticks(np.arange(-0.5, len(x_labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(y_labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)

    for yi in range(grid.shape[0]):
        for xi in range(grid.shape[1]):
            if np.isfinite(grid[yi, xi]):
                ax.text(xi, yi, label_grid[yi, xi], ha="center", va="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_binned_confidence_2d_counts(summary_2d, output_path):
    x_indices = sorted(summary_2d["abs_s1_bin_index"].unique().tolist())
    y_indices = sorted(summary_2d["abs_s2_bin_index"].unique().tolist())
    x_map = {idx: i for i, idx in enumerate(x_indices)}
    y_map = {idx: i for i, idx in enumerate(y_indices)}
    counts = np.full((len(y_indices), len(x_indices)), np.nan, dtype=float)
    for _, row in summary_2d.iterrows():
        xi = x_map[int(row["abs_s1_bin_index"])]
        yi = y_map[int(row["abs_s2_bin_index"])]
        counts[yi, xi] = float(row["n_subjects"])

    x_labels = (
        summary_2d.drop_duplicates("abs_s1_bin_index")
        .sort_values("abs_s1_bin_index")["abs_s1_bin_label"]
        .astype(str)
        .tolist()
    )
    y_labels = (
        summary_2d.drop_duplicates("abs_s2_bin_index")
        .sort_values("abs_s2_bin_index")["abs_s2_bin_label"]
        .astype(str)
        .tolist()
    )

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="#f0f0f0")
    fig_w = max(8.0, 0.72 * len(x_labels) + 3.0)
    fig_h = max(6.5, 0.72 * len(y_labels) + 2.6)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(counts, origin="lower", cmap=cmap, aspect="auto")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Participants contributing both dual conditions")
    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_xticklabels(x_labels, rotation=45, ha="right")
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("|s1|")
    ax.set_ylabel("|s2|")
    ax.set_title("Participant support across |s1| x |s2| cells")
    ax.set_xticks(np.arange(-0.5, len(x_labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(y_labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)

    for yi in range(counts.shape[0]):
        for xi in range(counts.shape[1]):
            if np.isfinite(counts[yi, xi]):
                ax.text(xi, yi, str(int(round(counts[yi, xi]))), ha="center", va="center", fontsize=8, color="white")

    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def run_analysis(
    data_path,
    results_dir,
    figures_dir,
    bin_edges=None,
    bin_width=DEFAULT_BIN_WIDTH,
    min_subjects_2d=DEFAULT_MIN_SUBJECTS_2D,
):

    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = read_behavior(data_path)
    shared_bin_edges = (
        list(map(float, bin_edges)) if bin_edges is not None else _data_driven_abs_s_edges(df, bin_width=bin_width)
    )

    # Original 1D analysis
    subject = compute_subject_confidence(df)
    binned = compute_binned_confidence(df, bin_edges=shared_bin_edges, bin_width=bin_width)
    matched_subject = compute_matched_subject_confidence(binned)
    overall_stats = summarize_overall(subject, matched_subject)
    binned_summary = summarize_binned(binned)
    subject_all = subject.merge(matched_subject, on="id", how="left")

    subject_path = results_dir / "human_confidence_subject.csv"
    binned_subject_path = results_dir / "human_confidence_by_abs_s_subject.csv"
    binned_group_path = results_dir / "human_confidence_by_abs_s_group.csv"
    stats_path = results_dir / "human_confidence_group_statistics.csv"

    subject_all.to_csv(subject_path, index=False)
    binned.to_csv(binned_subject_path, index=False)
    binned_summary.to_csv(binned_group_path, index=False)
    overall_stats.to_csv(stats_path, index=False)

    plot_subject_confidence(subject_all, figures_dir / "human_confidence_subjects.png")
    plot_binned_confidence(binned_summary, figures_dir / "human_confidence_by_abs_s.png")
    plot_t2_minus_t1_by_s(binned_summary, figures_dir / "human_t2_minus_t1_by_abs_s.png")
    plot_t1_t2_condition(subject_all, figures_dir / "human_t1_t2_by_condition.png")

    # Appended 2D analysis
    trial_table = build_trial_table(df)
    binned_2d = compute_binned_confidence_2d(df, bin_edges=shared_bin_edges, bin_width=bin_width)
    binned_2d_summary = summarize_binned_2d(binned_2d, min_subjects=min_subjects_2d)

    trial_table_path = results_dir / "human_confidence_2d_trial_table.csv"
    binned_2d_subject_path = results_dir / "human_confidence_2d_by_abs_s_subject.csv"
    binned_2d_group_path = results_dir / "human_confidence_2d_by_abs_s_group.csv"
    heatmap_path = figures_dir / "human_confidence_heatmap_by_abs_s1_abs_s2.png"
    heatmap_count_path = figures_dir / "human_confidence_heatmap_subject_counts.png"

    trial_table.to_csv(trial_table_path, index=False)
    binned_2d.to_csv(binned_2d_subject_path, index=False)
    binned_2d_summary.to_csv(binned_2d_group_path, index=False)
    plot_binned_confidence_2d(
        binned_2d_summary,
        heatmap_path,
        min_subjects=min_subjects_2d,
    )
    plot_binned_confidence_2d_counts(binned_2d_summary, heatmap_count_path)

    print("\n===== Human confidence analysis =====")
    print("Data:", data_path)
    print("Participants:", subject_all["id"].nunique())
    print("\nDefinition:")
    print("  confidence_effect = (T2-T1)_dual1 - (T2-T1)_dual0")

    raw_row = overall_stats[overall_stats["metric"] == "confidence_effect_raw"].iloc[0]
    matched_row = overall_stats[
        overall_stats["metric"] == "confidence_effect_abs_s_matched"
    ].iloc[0]
    print("\nRaw confidence effect:")
    print(
        "  mean={:+.4f}, t({})={:.3f}, p={:.6g}".format(
            raw_row["mean"], int(raw_row["df"]), raw_row["t"], raw_row["p_two_sided"]
        )
    )
    print("Absolute-s matched confidence effect (equal weight over |s| ranges):")
    print(
        "  mean={:+.4f}, t({})={:.3f}, p={:.6g}".format(
            matched_row["mean"],
            int(matched_row["df"]),
            matched_row["t"],
            matched_row["p_two_sided"],
        )
    )
    tested_2d = binned_2d_summary[binned_2d_summary["included_for_fdr"]]
    sig_2d = tested_2d[tested_2d["significant_fdr"]]
    print("\n2D |s1| x |s2| analysis:")
    print("  shared bin edges:", shared_bin_edges)
    print("  tested cells (n >= %d): %d" % (int(min_subjects_2d), len(tested_2d)))
    print("  FDR-significant cells:", len(sig_2d))

    print("\nSaved:")
    print(" ", subject_path)
    print(" ", binned_subject_path)
    print(" ", binned_group_path)
    print(" ", stats_path)
    print(" ", figures_dir / "human_confidence_subjects.png")
    print(" ", figures_dir / "human_confidence_by_abs_s.png")
    print(" ", figures_dir / "human_t2_minus_t1_by_abs_s.png")
    print(" ", figures_dir / "human_t1_t2_by_condition.png")
    print(" ", trial_table_path)
    print(" ", binned_2d_subject_path)
    print(" ", binned_2d_group_path)
    print(" ", heatmap_path)
    print(" ", heatmap_count_path)

    return {
        "subject": subject_all,
        "binned_subject": binned,
        "binned_group": binned_summary,
        "group_statistics": overall_stats,
        "trial_table_2d": trial_table,
        "binned_subject_2d": binned_2d,
        "binned_group_2d": binned_2d_summary,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Human confidence-effect analysis")
    parser.add_argument("--data", default=DEFAULT_DATA_PATH)
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--figures-dir", default=DEFAULT_FIGURES_DIR)
    parser.add_argument(
        "--bin-edges",
        nargs="+",
        type=float,
        default=None,
        help="Optional explicit non-negative |s| bin edges. If omitted, edges are generated from the data.",
    )
    parser.add_argument(
        "--bin-width",
        type=float,
        default=DEFAULT_BIN_WIDTH,
        help="Width of data-driven |s| bins when --bin-edges is omitted (default: 0.5)",
    )
    parser.add_argument(
        "--min-subjects-2d",
        type=int,
        default=DEFAULT_MIN_SUBJECTS_2D,
        help="Minimum participants required for a 2D heatmap cell to be displayed/tested (default: 5)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    run_analysis(
        data_path=args.data,
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
        bin_edges=args.bin_edges,
        bin_width=args.bin_width,
        min_subjects_2d=args.min_subjects_2d,
    )


if __name__ == "__main__":
    main()
