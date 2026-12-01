#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""23.0.group_idi_c_regression_explained_variance_score.py

One subject = one resampled_mean_erp (channels x times) and resampled_mean_c.
Target c = mean over resamples of [mean(acc2) - mean(acc1)].

Both independent metric scripts use IDENTICAL predictions:
    StandardScaler + Ridge; outer LeaveOneOut across subjects;
    inner KFold selects alpha using negative mean squared error.
Only the FINAL metric and output names differ. No binarization or in-sample scoring.

Input: <project>/results/idi_c/subXX/subXX_idi_c.npz
For existing results, --predictions-npz accepts group_idi_c_cv_results.npz.
No MNE or access to raw EEG is required at this group-analysis stage.

Run from Spyder with no mandatory arguments, or on the server:
    "$CONDA_PREFIX/bin/python" 23.0.group_idi_c_regression_explained_variance_score.py --exclude-subjects sub33

Scores and a peak-selected scatter are descriptive: no permutation test is run.
Do not interpret a positive point, or a better explained-variance value, as
statistical significance or a corrected result. Input preprocessing is unchanged.
"""
import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from group_plot_style import style_sliding_axis, save_sliding_figure, sliding_figure_path
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, explained_variance_score
from sklearn.model_selection import GridSearchCV, KFold, LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

METRIC_NAME = 'explained_variance_score'
SCRIPT_DIR = Path(__file__).resolve().parent


def _infer_project_root(script_dir):
    override = os.environ.get("XIANGMU_PROJECT_ROOT", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    if len(script_dir.parents) >= 3:
        return script_dir.parents[2]
    return script_dir


PROJECT_ROOT = _infer_project_root(SCRIPT_DIR)
RESULT_ROOT = PROJECT_ROOT / "results" / "idi_c"
FIGURE_ROOT = PROJECT_ROOT / "figures" / "idi_c"
GROUP_RESULT_DIR = RESULT_ROOT / "group"
GROUP_FIGURE_DIR = FIGURE_ROOT / "group"

DEFAULT_ALPHAS = np.array([0.01, 0.1, 1.0, 10.0, 100.0, 1000.0], dtype=float)
DEFAULT_INNER_SPLITS = 5
DEFAULT_RANDOM_STATE = 12345


def subject_sort_key(name):
    match = re.search(r"(\d+)", str(name))
    return int(match.group(1)) if match else str(name)


def parse_subject_set(values):
    out = set()
    for value in values or []:
        for token in str(value).split(","):
            token = token.strip()
            if not token:
                continue
            match = re.search(r"(\d+)", token)
            out.add(f"sub{int(match.group(1))}" if match else token)
    return out


def discover_subject_result_files(result_root=RESULT_ROOT, exclude_subjects=None):
    result_root = Path(result_root)
    excluded = parse_subject_set(exclude_subjects)
    files = []
    for path in result_root.glob("sub*/sub*_idi_c.npz"):
        subject = path.parent.name
        if subject in excluded:
            continue
        files.append(path)
    return sorted(files, key=lambda p: subject_sort_key(p.parent.name))


def _npz_scalar(data, key):
    if key not in data:
        raise RuntimeError(f"Missing required NPZ field: {key}")
    value = np.asarray(data[key])
    if value.size != 1:
        raise RuntimeError(f"Expected scalar NPZ field {key}; got shape {value.shape}")
    return float(value.reshape(-1)[0])


def _npz_string(data, key, fallback):
    if key not in data:
        return fallback
    value = np.asarray(data[key])
    if value.size < 1:
        return fallback
    item = value.reshape(-1)[0]
    if isinstance(item, bytes):
        item = item.decode("utf-8")
    return str(item)


def load_subject_record(path):
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        required = ["resampled_mean_erp", "resampled_mean_c", "times", "ch_names"]
        missing = [key for key in required if key not in data]
        if missing:
            raise RuntimeError(f"{path}: missing required fields {missing}")
        resampled_mean_erp = np.asarray(data["resampled_mean_erp"], dtype=float)
        resampled_mean_c = _npz_scalar(data, "resampled_mean_c")
        times = np.asarray(data["times"], dtype=float)
        ch_names = np.asarray(data["ch_names"]).astype(str)
        subject = _npz_string(data, "subject", path.parent.name)
        n_eligible_trials = (
            int(round(_npz_scalar(data, "n_eligible_trials")))
            if "n_eligible_trials" in data
            else np.nan
        )

    if resampled_mean_erp.ndim != 2:
        raise RuntimeError(f"{subject}: resampled_mean_erp must be channels x times; got {resampled_mean_erp.shape}")
    if times.ndim != 1 or resampled_mean_erp.shape[1] != times.size:
        raise RuntimeError(f"{subject}: resampled_mean_erp/times shape mismatch")
    if ch_names.ndim != 1 or resampled_mean_erp.shape[0] != ch_names.size:
        raise RuntimeError(f"{subject}: resampled_mean_erp/channel-name shape mismatch")
    if not np.isfinite(resampled_mean_c):
        raise RuntimeError(f"{subject}: resampled_mean_c is not finite")
    if not np.all(np.isfinite(resampled_mean_erp)):
        raise RuntimeError(f"{subject}: resampled_mean_erp contains non-finite values")

    if times.size == 0 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise RuntimeError(f"{subject}: times must be finite and strictly increasing")
    if ch_names.size == 0 or len(set(ch_names.tolist())) != ch_names.size:
        raise RuntimeError(f"{subject}: empty or duplicated channel names")
    if re.fullmatch(r"sub\d+", path.parent.name) and subject != path.parent.name:
        raise RuntimeError(f"{path}: saved subject {subject} differs from folder name")
    return {
        "subject": subject,
        "resampled_mean_erp": resampled_mean_erp,
        "resampled_mean_c": resampled_mean_c,
        "times": times,
        "ch_names": ch_names,
        "n_eligible_trials": n_eligible_trials,
        "path": str(path),
    }


def stack_subject_records(records):
    if len(records) < 3:
        raise RuntimeError(f"Need at least 3 subjects; found {len(records)}")

    names = [r["subject"] for r in records]
    if len(set(names)) != len(names):
        raise RuntimeError("Duplicate subjects in input; one observation per subject is required")
    ref = records[0]
    ref_shape = np.asarray(ref["resampled_mean_erp"]).shape
    ref_times = np.asarray(ref["times"], dtype=float)
    ref_ch = np.asarray(ref["ch_names"]).astype(str)

    for record in records[1:]:
        subject = record["subject"]
        erp = np.asarray(record["resampled_mean_erp"], dtype=float)
        times = np.asarray(record["times"], dtype=float)
        ch = np.asarray(record["ch_names"]).astype(str)
        if erp.shape != ref_shape:
            raise RuntimeError(
                f"{subject}: ERP shape mismatch {erp.shape} != {ref_shape}; "
                "all subjects must have the same channels and time samples"
            )
        if ch.shape != ref_ch.shape or not np.array_equal(ch, ref_ch):
            raise RuntimeError(f"{subject}: channel names/order mismatch")
        if times.shape != ref_times.shape or not np.allclose(times, ref_times, atol=1e-12, rtol=0):
            raise RuntimeError(f"{subject}: time vector mismatch")

    X = np.stack([np.asarray(r["resampled_mean_erp"], dtype=float) for r in records], axis=0)
    y = np.asarray([float(r["resampled_mean_c"]) for r in records], dtype=float)
    subjects = np.asarray([str(r["subject"]) for r in records])

    if np.ptp(y) <= 1e-12:
        raise RuntimeError("resampled_mean_c has no between-subject variance; R^2 decoding is undefined")

    return {
        "X": X,
        "y": y,
        "subjects": subjects,
        "times": ref_times,
        "ch_names": ref_ch,
    }


def compute_oof_metrics(y_true, y_pred_oof):
    """Score pooled held-out predictions, not single-subject test folds."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred_oof = np.asarray(y_pred_oof, dtype=float)
    if y_true.ndim != 1 or y_true.size < 2:
        raise ValueError("y_true must be 1D and contain at least two subjects")
    if y_pred_oof.ndim != 2 or y_pred_oof.shape[0] != y_true.size:
        raise ValueError("y_pred_oof must have shape (subjects, times)")
    if not np.all(np.isfinite(y_true)) or not np.all(np.isfinite(y_pred_oof)):
        raise ValueError("targets and predictions must be finite")
    if np.ptp(y_true) <= 1e-12:
        raise ValueError("Target has no variance; this score is undefined")
    scores, correlations, errors, biases = [], [], [], []
    for pred in y_pred_oof.T:
        scores.append(explained_variance_score(y_true, pred))
        errors.append(mean_absolute_error(y_true, pred))
        biases.append(np.mean(pred - y_true))
        correlations.append(
            np.nan if np.std(pred) <= 1e-15 else float(pearsonr(y_true, pred)[0])
        )
    return {"score": np.asarray(scores), "pearson_r": np.asarray(correlations),
            "mae": np.asarray(errors), "mean_prediction_bias": np.asarray(biases)}


def loso_ridge_timecourse(X, y, alphas=None, inner_splits=5, random_state=12345):
    """Nested LOSO Ridge decoding using all channels separately at every time point."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    alphas = DEFAULT_ALPHAS if alphas is None else np.asarray(alphas, dtype=float)

    if X.ndim != 3:
        raise ValueError(f"X must be subjects x channels x times; got {X.shape}")
    if y.ndim != 1 or y.size != X.shape[0]:
        raise ValueError("y must be 1D and match the number of subjects")
    if X.shape[0] < 6:
        raise RuntimeError("At least 6 subjects are required for LOSO + inner CV")
    if np.ptp(y) <= 1e-12:
        raise ValueError("resampled_mean_c has no between-subject variance")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
        raise ValueError("X and y must be finite")
    if alphas.ndim != 1 or not np.all(np.isfinite(alphas)) or np.any(alphas <= 0) or alphas.size == 0:
        raise ValueError("all Ridge alphas must be positive")

    n_subjects, _, n_times = X.shape
    y_pred_oof = np.full((n_subjects, n_times), np.nan, dtype=float)
    selected_alpha = np.full((n_subjects, n_times), np.nan, dtype=float)

    outer = LeaveOneOut()
    for train_idx, test_idx in outer.split(X):
        n_train = len(train_idx)
        n_inner = min(int(inner_splits), n_train)
        if n_inner < 2:
            raise RuntimeError("Not enough training subjects for inner CV")
        inner = KFold(n_splits=n_inner, shuffle=True, random_state=int(random_state))

        for t in range(n_times):
            model = make_pipeline(StandardScaler(), Ridge())
            search = GridSearchCV(
                estimator=model,
                param_grid={"ridge__alpha": alphas.tolist()},
                cv=inner,
                scoring="neg_mean_squared_error",
                n_jobs=1,
                refit=True,
                error_score="raise",
            )
            search.fit(X[train_idx, :, t], y[train_idx])
            idx = int(test_idx[0])
            y_pred_oof[idx, t] = float(search.predict(X[test_idx, :, t])[0])
            selected_alpha[idx, t] = float(search.best_params_["ridge__alpha"])

    if not np.all(np.isfinite(y_pred_oof)):
        raise RuntimeError("LOSO did not produce a finite prediction for every subject/time point")

    metrics = compute_oof_metrics(y, y_pred_oof)
    return {
        "y_pred_oof": y_pred_oof,
        "selected_alpha": selected_alpha,
        **metrics,
    }


def make_timecourse_table(times, result):
    return pd.DataFrame({
        "time": np.asarray(times, dtype=float),
        METRIC_NAME: result["score"],
        "pearson_r_oof": result["pearson_r"],
        "mae_oof": result["mae"],
        "mean_prediction_bias": result["mean_prediction_bias"],
        "median_selected_alpha": np.median(result["selected_alpha"], axis=0),
    })


def load_prediction_record(path, exclude_subjects=None):
    """Rescore an existing group OOF archive without changing its sample set.

    The archive must come from the previous group LOSO script or this script.
    Predictions cannot establish how their producer implemented cross-validation;
    use only an archive whose generating pipeline you have verified.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        required = ["subjects", "times", "resampled_mean_c", "y_pred_oof"]
        missing = [k for k in required if k not in data]
        if missing:
            raise RuntimeError(f"{path}: missing OOF archive fields: {missing}")
        record = {k: np.array(data[k]) for k in required}
        for key in ("selected_alpha", "alphas", "ch_names", "inner_splits", "random_state"):
            if key in data:
                record[key] = np.array(data[key])
    subjects = record["subjects"].astype(str)
    y = np.asarray(record["resampled_mean_c"], dtype=float)
    pred = np.asarray(record["y_pred_oof"], dtype=float)
    times = np.asarray(record["times"], dtype=float)
    if subjects.ndim != 1 or len(set(subjects.tolist())) != len(subjects):
        raise RuntimeError("Duplicate or invalid subjects in OOF archive")
    if set(subjects) & parse_subject_set(exclude_subjects):
        raise RuntimeError("Excluded subjects are present in cached predictions. Refit/recompute "
                           "without --predictions-npz; merely deleting prediction rows is invalid.")
    if y.shape != subjects.shape or pred.shape != (len(y), len(times)):
        raise RuntimeError("Inconsistent subject/time/prediction shapes in archive")
    if times.ndim != 1 or times.size == 0 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise RuntimeError("Cached times must be finite and strictly increasing")
    record["subjects"], record["times"] = subjects, times
    record["resampled_mean_c"], record["y_pred_oof"] = y, pred
    record.setdefault("selected_alpha", np.full_like(pred, np.nan))
    if np.asarray(record["selected_alpha"]).shape != pred.shape:
        raise RuntimeError("selected_alpha shape does not match predictions")
    record.update(compute_oof_metrics(y, pred))
    return record


def plot_metric(times, scores, save_path, n_subjects):
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(times, scores, linewidth=2)
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.axvline(0, linestyle="--", linewidth=1, alpha=.7)
    ax.set_title(f"Response1 ERP -> c | LOSO out-of-fold predictions | N={n_subjects}")
    style_sliding_axis(ax, times, lock="r1", metric=METRIC_NAME, legend=False)
    fig.tight_layout()
    save_sliding_figure(fig, save_path, dpi=220)
    plt.close(fig)


def plot_peak_scatter(y, predictions, times, score, subjects, save_path):
    # The peak is chosen from this same curve: descriptive only, not an
    # independent validation set or a statistically significant time point.
    k = int(np.nanargmax(score))
    pred = predictions[:, k]
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    ax.scatter(y, pred, s=40)
    lo, hi = min(y.min(), pred.min()), max(y.max(), pred.max())
    ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1)
    for x, yy, subject in zip(y, pred, subjects):
        ax.annotate(str(subject), (x, yy), xytext=(3, 3), textcoords="offset points", fontsize=7)
    ax.set_xlabel("Observed resampled_mean_c")
    ax.set_ylabel("LOSO predicted c")
    ax.set_title(f"Descriptive peak: {times[k]:.3f} s; {METRIC_NAME}={score[k]:.3f}", fontsize=10)
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    save_sliding_figure(fig, save_path, dpi=220)
    plt.close(fig)


def build_arg_parser():
    parser = argparse.ArgumentParser(description=f"Independent LOSO Ridge script: {METRIC_NAME}")
    parser.add_argument("--result-root", default=str(RESULT_ROOT),
                        help="Root containing subXX/subXX_idi_c.npz")
    parser.add_argument("--output-dir", default=None,
                        help="Default: <result-root>/group_<metric>")
    parser.add_argument("--figure-dir", default=None,
                        help="Default: <project>/figures/idi_c/group_<metric>")
    parser.add_argument("--exclude-subjects", nargs="*", default=[])
    parser.add_argument("--alphas", nargs="+", type=float, default=DEFAULT_ALPHAS.tolist())
    parser.add_argument("--inner-splits", type=int, default=DEFAULT_INNER_SPLITS)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--predictions-npz", default=None,
                        help="Optional existing group OOF archive: rescore/replot with no refit")
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    output_dir = Path(args.output_dir) if args.output_dir else Path(args.result_root) / ("group_" + METRIC_NAME)
    figure_dir = Path(args.figure_dir) if args.figure_dir else FIGURE_ROOT / ("group_" + METRIC_NAME)
    if args.predictions_npz:
        result = load_prediction_record(args.predictions_npz, args.exclude_subjects)
        y = result["resampled_mean_c"]
        subjects, times = result["subjects"], result["times"]
        ch_names = result.get("ch_names", np.array([], dtype=str))
        subject_table = pd.DataFrame({"subject": subjects, "resampled_mean_c": y,
                                      "source_file": str(Path(args.predictions_npz).resolve())})
        settings = {k: result[k] for k in ("alphas", "inner_splits", "random_state") if k in result}
        print(f"[REUSE] {args.predictions_npz} -- no refit", flush=True)
        source_mode = "rescore_saved_oof"
    else:
        files = discover_subject_result_files(args.result_root, args.exclude_subjects)
        if not files:
            raise FileNotFoundError(f"No sub*/sub*_idi_c.npz under {args.result_root}")
        records = [load_subject_record(path) for path in files]
        stacked = stack_subject_records(records)
        X, y = stacked["X"], stacked["y"]
        subjects, times, ch_names = stacked["subjects"], stacked["times"], stacked["ch_names"]
        print(f"[START] {METRIC_NAME}; X={X.shape}; subjects={','.join(subjects)}", flush=True)
        print("LOSO outer CV; inner KFold selects alpha by training-only negative MSE", flush=True)
        result = loso_ridge_timecourse(X, y, args.alphas, args.inner_splits, args.random_state)
        subject_table = pd.DataFrame({
            "subject": subjects, "resampled_mean_c": y,
            "n_eligible_trials": [r["n_eligible_trials"] for r in records],
            "source_file": [r["path"] for r in records],
        })
        settings = {"alphas": np.asarray(args.alphas), "inner_splits": args.inner_splits,
                    "random_state": args.random_state}
        source_mode = "nested_loso_refit"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    stem = "group_idi_c_" + METRIC_NAME
    table = make_timecourse_table(times, result)
    table.to_csv(output_dir / (stem + "_timecourse.csv"), index=False)
    subject_table.to_csv(output_dir / (stem + "_subjects.csv"), index=False)
    payload = dict(subjects=subjects, times=times, ch_names=ch_names,
                   resampled_mean_c=y, y_pred_oof=result["y_pred_oof"],
                   selected_alpha=result["selected_alpha"],
                   pearson_r_oof=result["pearson_r"], mae_oof=result["mae"],
                   mean_prediction_bias=result["mean_prediction_bias"],
                   metric_name=METRIC_NAME, source_mode=source_mode,
                   c_definition="mean_acc2_minus_mean_acc1", **settings)
    payload[METRIC_NAME] = result["score"]
    np.savez_compressed(output_dir / (stem + "_results.npz"), **payload)
    plot_metric(times, result["score"], figure_dir / (stem + ".png"), len(subjects))
    plot_peak_scatter(y, result["y_pred_oof"], times, result["score"], subjects,
                      figure_dir / (stem + "_peak_oof_scatter.png"))
    k = int(np.argmax(result["score"]))
    report = (
        f"Metric: {METRIC_NAME}\n"
        f"Subjects ({len(subjects)}): {', '.join(subjects)}\n"
        f"Mode: {source_mode}\n"
        f"c: resampled mean of mean(acc2)-mean(acc1)\n"
        f"Peak: {times[k]:.6f} s; score={result['score'][k]:.6f}\n"
        "Scores use pooled out-of-fold predictions, never one-point fold scores.\n"
        "Zero is an algebraic reference, not an empirically calibrated permutation null.\n"
        "No significance test is run here. The selected peak/scatter is descriptive.\n"
        "This analysis does not validate the physical time-zero or baseline of input ERP.\n"
    )
    (output_dir / (stem + "_summary.txt")).write_text(report, encoding="utf-8")
    print(report)
    print(f"[SAVED] results: {output_dir}; figures: {figure_dir}")


if __name__ == "__main__":
    main()
