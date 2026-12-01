# -*- coding: utf-8 -*-
"""
15.0.single_subject_sliding_confidence_distance.py

Server single-subject sliding regression for continuous confidence-distance targets.

This script follows the data-loading/alignment conventions used by
3.0.single_subject_sliding_all.py, but runs ONLY sliding regression.
There is no manual early/late session split: all behavior sessions available
for the subject are mapped to the corresponding EEG sessions automatically.

Continuous targets
------------------
Task1 Response:
    1) abs1 - w1
    2) s1   - w1

Task2 Stimulus:
    3) abs2 - w1
    4) s2   - w1

The regression model is StandardScaler + Ridge and scoring is R².
Chance/baseline for R² is 0.

Usage
-----
    python3 15.0.single_subject_sliding_confidence_distance.py --subject sub18

Outputs
-------
    ../../../results/decoding_confidence_distance_sliding_nondiscrete/{subject}/
    ../../../figures/decoding_confidence_distance_sliding_nondiscrete/{subject}/
"""

import os
import re
import argparse
import traceback
from glob import glob

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mne.decoding import SlidingEstimator, cross_val_multiscore
from mne.stats import permutation_cluster_1samp_test
from sklearn.linear_model import Ridge
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common_settings as CS
import utils

# 单个任务的默认参数；生成器会定制这些赋值。
sub = "sub18"
n_jobs = 1


CHANCE_LEVEL = 0.0
RIDGE_ALPHA = 1.0


def sub_id_from_subject(subject):
    m = re.search(r"\d+", str(subject))
    if m is None:
        raise RuntimeError(f"Cannot extract numeric subject id from: {subject}")
    return int(m.group())


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def _numeric_column(beh, column):
    if column not in beh.columns:
        raise RuntimeError(
            f"Behavior column '{column}' is required for confidence-distance regression. "
            f"Available columns: {list(beh.columns)}"
        )
    values = pd.to_numeric(beh[column], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(values)):
        bad = int((~np.isfinite(values)).sum())
        raise RuntimeError(f"Behavior column '{column}' contains {bad} NaN/inf values")
    return values


def make_regression_targets(beh_aligned, w1):
    """Create the four requested continuous targets, one value per trial."""
    w1 = float(w1)
    if not np.isfinite(w1):
        raise RuntimeError(f"w1 must be finite, got {w1}")

    abs1 = _numeric_column(beh_aligned, "abs1")
    s1 = _numeric_column(beh_aligned, "s1")
    s2 = _numeric_column(beh_aligned, "s2")

    if "abs2" in beh_aligned.columns:
        abs2 = _numeric_column(beh_aligned, "abs2")
    else:
        # In the earlier project code abs2 is defined as abs(s2).
        print("[INFO] behavior has no 'abs2' column; derive abs2 = abs(s2)")
        abs2 = np.abs(s2)

    targets = {
        "t1_abs_minus_w1": abs1 - w1,
        "t1_s_minus_w1": s1 - w1,
        "t2_abs_minus_w1": abs2 - w1,
        "t2_s_minus_w1": s2 - w1,
    }

    for name, y in targets.items():
        y = np.asarray(y, dtype=float)
        if y.ndim != 1:
            raise RuntimeError(f"{name} must be 1D, got shape={y.shape}")
        if not np.all(np.isfinite(y)):
            raise RuntimeError(f"{name} contains NaN/inf")
        targets[name] = y

    return targets



def load_subject_common(subject):
    """Load all available sessions, aligned behavior, w1, and Task1/Task2 EEG."""
    sub_id_int = sub_id_from_subject(subject)
    working_dir = os.path.join(CS.CLEAN_EEG_ROOT, subject)
    behavior_path = os.path.join(CS.BEHAVIOR_DIR, CS.BEHAVIOR_FILENAME)
    fit_par_path = os.path.join(CS.BEHAVIOR_DIR, CS.FIT_PAR_FILENAME)

    print("\n" + "=" * 90)
    print(f"LOAD SUBJECT: {subject}")
    print("=" * 90)
    print(f"working_dir: {os.path.abspath(working_dir)}")
    print(f"behavior_path: {os.path.abspath(behavior_path)}")
    print(f"fit_par_path: {os.path.abspath(fit_par_path)}")

    if not os.path.isdir(working_dir):
        raise RuntimeError(f"clean_nondiscrete subject folder does not exist: {working_dir}")

    df_pred = utils.read_behavior(behavior_path)
    df_fit = utils.read_fit_par(fit_par_path)

    behavior_sessions = utils.get_behavior_sessions_for_subject(df_pred, sub_id_int)
    keep_sessions = utils.behavior_sessions_to_eeg_sessions(behavior_sessions)
    beh_aligned = utils.get_behavior_blocks_by_sessions(
        df_pred,
        sub_id_int,
        behavior_sessions,
    )

    w1 = utils.get_subject_w1(
        df_fit,
        sub_id_int,
        model=CS.FIT_PAR_MODEL,
    )

    print(f"behavior_sessions: {behavior_sessions}")
    print(f"eeg sessions kept: {keep_sessions}")
    print(f"behavior rows: {len(beh_aligned)}")
    print(f"w1: {float(w1):.6f}")

    blocks = [beh_aligned.loc[beh_aligned["id_sess"].astype(str) == str(sid)].copy()
              for sid in behavior_sessions]
    ep_t1_resp, beh_r1 = utils.read_selected_session_epochs(
        working_dir, CS.LOCK_CONFIGS["r1"], blocks, keep_sessions
    )
    ep_t2_stim, beh_s2 = utils.read_selected_session_epochs(
        working_dir, CS.LOCK_CONFIGS["s2"], blocks, keep_sessions
    )
    if beh_r1["_epoch_trial_key"].tolist() != beh_s2["_epoch_trial_key"].tolist():
        raise utils.TrialAlignmentError("r1/s2 trial keys differ")
    beh_aligned = beh_r1

    utils.strict_length_check(
        Task1_Response_epochs=ep_t1_resp,
        Task2_Stim_epochs=ep_t2_stim,
        Behavior_rows=beh_aligned,
    )

    targets = make_regression_targets(beh_aligned, w1)

    print("\n[INFO] continuous target summary")
    for key, y in targets.items():
        print(
            f"  {key}: n={len(y)}, mean={np.mean(y):.6f}, "
            f"sd={np.std(y):.6f}, min={np.min(y):.6f}, max={np.max(y):.6f}"
        )

    X_t1_resp = ep_t1_resp.get_data(copy=False)
    X_t2_stim = ep_t2_stim.get_data(copy=False)

    return {
        "subject": subject,
        "sub_id_int": sub_id_int,
        "beh_aligned": beh_aligned,
        "behavior_sessions": behavior_sessions,
        "keep_sessions": keep_sessions,
        "w1": float(w1),
        "targets": targets,
        "ep_t1_resp": ep_t1_resp,
        "ep_t2_stim": ep_t2_stim,
        "X_t1_resp": X_t1_resp,
        "X_t2_stim": X_t2_stim,
        "times_t1_resp": ep_t1_resp.times.copy(),
        "times_t2_stim": ep_t2_stim.times.copy(),
    }


def validate_regression_input(X, y, times, condition_name):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    times = np.asarray(times, dtype=float)

    if X.ndim != 3:
        raise RuntimeError(f"{condition_name}: X must be 3D, got {X.shape}")
    if y.ndim != 1:
        raise RuntimeError(f"{condition_name}: y must be 1D, got {y.shape}")
    if len(y) != X.shape[0]:
        raise RuntimeError(
            f"{condition_name}: X/y length mismatch {X.shape[0]} != {len(y)}"
        )
    if len(times) != X.shape[2]:
        raise RuntimeError(
            f"{condition_name}: X/time mismatch {X.shape[2]} != {len(times)}"
        )
    if len(y) < 10:
        raise RuntimeError(f"{condition_name}: too few trials: {len(y)}")
    if len(np.unique(y)) < 3:
        raise RuntimeError(f"{condition_name}: target has fewer than 3 unique values")
    if float(np.std(y)) == 0.0:
        raise RuntimeError(f"{condition_name}: target variance is zero")
    if not np.all(np.isfinite(X)):
        raise RuntimeError(f"{condition_name}: X contains NaN/inf")
    if not np.all(np.isfinite(y)):
        raise RuntimeError(f"{condition_name}: y contains NaN/inf")


def run_sliding_regression_core(
    X,
    y,
    times,
    random_state,
    test_size,
    n_splits,
    n_jobs=1,
):
    """Cross-validated time-resolved Ridge regression scored with R²."""
    validate_regression_input(X, y, times, "sliding regression")

    estimator = make_pipeline(
        StandardScaler(),
        Ridge(alpha=RIDGE_ALPHA),
    )

    decoder = SlidingEstimator(
        estimator,
        scoring="r2",
        n_jobs=1,
        verbose=False,
    )

    cv = ShuffleSplit(
        n_splits=n_splits,
        test_size=test_size,
        random_state=random_state,
    )

    scores = cross_val_multiscore(
        decoder,
        X,
        y,
        cv=cv,
        n_jobs=n_jobs,
        verbose=False,
    )
    scores = np.asarray(scores, dtype=float)

    if scores.ndim != 2:
        raise RuntimeError(f"Unexpected sliding score shape: {scores.shape}")
    if not np.all(np.isfinite(scores)):
        raise RuntimeError("Sliding scores contain NaN/inf")

    scores_mean = np.mean(scores, axis=0)
    scores_sem = np.std(scores, axis=0, ddof=1) / np.sqrt(scores.shape[0])

    return {
        "scores": scores,
        "scores_mean": scores_mean,
        "scores_sem": scores_sem,
        "times": np.asarray(times, dtype=float),
    }


def cluster_indices_to_mask(cluster, n_times):
    """Convert MNE 1D cluster outputs to a boolean time mask.

    Depending on MNE version and ``out_type``, a 1D cluster may be returned
    as ``(slice(start, stop),)``, ``(integer_indices,)``, or a boolean mask.
    """
    component = cluster[0] if isinstance(cluster, tuple) else cluster
    mask = np.zeros(n_times, dtype=bool)

    if isinstance(component, slice):
        start, stop, step = component.indices(n_times)
        mask[np.arange(start, stop, step, dtype=int)] = True
        return mask

    arr = np.asarray(component)
    if arr.dtype == bool:
        arr = arr.squeeze()
        if arr.shape == (n_times,):
            return arr.astype(bool, copy=False)
        return mask

    idx = np.asarray(arr, dtype=int).ravel()
    idx = idx[(idx >= 0) & (idx < n_times)]
    mask[idx] = True
    return mask


def plot_subject_curve(result, permutation_result, title, save_path):
    times = result["times"]
    mean_r2 = result["scores_mean"]
    sem_r2 = result["scores_sem"]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(times, mean_r2, linewidth=2, color="black", label="mean R²")
    ax.fill_between(times, mean_r2 - sem_r2, mean_r2 + sem_r2, alpha=0.25)
    ax.axhline(CHANCE_LEVEL, linestyle="--", linewidth=1, color="black")
    ax.axvline(0, linestyle="--", linewidth=1, color="black")

    ymin = min(float(np.min(mean_r2 - sem_r2)), CHANCE_LEVEL) - 0.03
    ymax = max(float(np.max(mean_r2 + sem_r2)), CHANCE_LEVEL) + 0.04
    ax.set_ylim(ymin, ymax)

    if permutation_result is not None:
        _, clusters, cluster_p_vals, _ = permutation_result
        sig_y = ymax - 0.015
        first = True
        for clu, pval in zip(clusters, cluster_p_vals):
            if float(pval) >= CS.DEFAULT_ALPHA:
                continue
            mask = cluster_indices_to_mask(clu, len(times))
            idx = np.where(mask)[0]
            if idx.size == 0:
                continue
            ax.plot(
                [times[idx.min()], times[idx.max()]],
                [sig_y, sig_y],
                color="yellow",
                linewidth=4,
                solid_capstyle="butt",
                label="cluster permutation p < 0.05" if first else None,
                zorder=10,
            )
            first = False

    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("R²")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"[SAVE] figure: {os.path.abspath(save_path)}")


def run_sliding_condition(
    X,
    y,
    times,
    subject,
    condition_name,
    figure_prefix,
    figures_dir,
    random_state,
):
    print("\n" + "=" * 90)
    print(f"RUN SLIDING REGRESSION: {condition_name}")
    print("=" * 90)

    try:
        validate_regression_input(X, y, times, condition_name)
        result = run_sliding_regression_core(
            X=X,
            y=y,
            times=times,
            random_state=random_state,
            test_size=CS.DEFAULT_TEST_SIZE,
            n_splits=CS.DEFAULT_N_SPLITS,
            n_jobs=n_jobs,
        )

        # Subject-level display only; formal inference is performed in script 16.0
        permutation_result = permutation_cluster_1samp_test(
            result["scores"] - CHANCE_LEVEL,
            n_permutations=CS.DEFAULT_N_PERMUTATIONS,
            tail=1,
            threshold=None,
            out_type="mask",
            seed=random_state,
            n_jobs=1,
            verbose=False,
        )

        T_obs, clusters, cluster_p_vals, H0 = permutation_result
        result["T_obs"] = T_obs
        result["clusters"] = clusters
        result["cluster_p_vals"] = cluster_p_vals
        result["H0"] = H0

        fig_path = os.path.join(
            figures_dir,
            f"{subject}_{figure_prefix}_cluster_nondiscrete.png",
        )
        plot_subject_curve(
            result=result,
            permutation_result=permutation_result,
            title=f"{condition_name} ({subject})",
            save_path=fig_path,
        )

        print(
            f"[DONE] {condition_name}: mean R² range "
            f"[{result['scores_mean'].min():.4f}, {result['scores_mean'].max():.4f}]"
        )
        return result, "done", "success"

    except Exception as e:
        msg = repr(e)
        print(f"[SKIP] {condition_name}: {msg}")
        print(traceback.format_exc())
        return None, "skipped", msg


def add_sliding_result(save_dict, prefix, result, status, message):
    save_dict[f"{prefix}_status"] = status
    save_dict[f"{prefix}_message"] = message
    if result is None:
        return

    save_dict[f"{prefix}_scores"] = result["scores"]
    save_dict[f"{prefix}_scores_mean"] = result["scores_mean"]
    save_dict[f"{prefix}_scores_sem"] = result["scores_sem"]
    save_dict[f"{prefix}_T_obs"] = result["T_obs"]
    save_dict[f"{prefix}_cluster_p_vals"] = result["cluster_p_vals"]


def save_behavior_used(data, results_dir):
    beh_out = data["beh_aligned"].copy()
    beh_out["sub2_w1"] = data["w1"]
    for key, y in data["targets"].items():
        beh_out[key] = y

    out_path = os.path.join(
        results_dir,
        f"{data['subject']}_behavior_used_confidence_distance_sliding_nondiscrete.csv",
    )
    beh_out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[SAVE] behavior used: {os.path.abspath(out_path)}")


def run_sliding_distance(data):
    subject = data["subject"]
    results_dir = ensure_dir(
        os.path.join(CS.RESULTS_ROOT, "decoding_confidence_distance_sliding_nondiscrete", subject)
    )
    figures_dir = ensure_dir(
        os.path.join(CS.FIGURES_ROOT, "decoding_confidence_distance_sliding_nondiscrete", subject)
    )

    X_t1 = data["X_t1_resp"]
    X_t2 = data["X_t2_stim"]
    times_t1 = data["times_t1_resp"]
    times_t2 = data["times_t2_stim"]
    targets = data["targets"]

    save_dict = {
        "subject": subject,
        "metric": "r2",
        "chance_level": CHANCE_LEVEL,
        "ridge_alpha": RIDGE_ALPHA,
        "fit_par_model": CS.FIT_PAR_MODEL,
        "sub2_w1": data["w1"],
        "times_t1_resp": times_t1,
        "times_t2_stim": times_t2,
        "behavior_sessions": np.array(data["behavior_sessions"], dtype=str),
        "eeg_sessions": np.array(data["keep_sessions"], dtype=str),
        "target_rule_t1_abs": "abs1 - w1",
        "target_rule_t1_s": "s1 - w1",
        "target_rule_t2_abs": "abs2 - w1",
        "target_rule_t2_s": "s2 - w1",
    }
    for key, y in targets.items():
        save_dict[key] = y

    jobs = [
        (
            "t1_resp_abs_minus_w1",
            X_t1,
            targets["t1_abs_minus_w1"],
            times_t1,
            "Task1 Response abs1 - w1",
            "Task1Resp_abs1_minus_w1",
            CS.DEFAULT_RANDOM_STATE,
        ),
        (
            "t1_resp_s_minus_w1",
            X_t1,
            targets["t1_s_minus_w1"],
            times_t1,
            "Task1 Response s1 - w1",
            "Task1Resp_s1_minus_w1",
            CS.DEFAULT_RANDOM_STATE + 100,
        ),
        (
            "t2_stim_abs_minus_w1",
            X_t2,
            targets["t2_abs_minus_w1"],
            times_t2,
            "Task2 Stimulus abs2 - w1",
            "Task2Stim_abs2_minus_w1",
            CS.DEFAULT_RANDOM_STATE + 1000,
        ),
        (
            "t2_stim_s_minus_w1",
            X_t2,
            targets["t2_s_minus_w1"],
            times_t2,
            "Task2 Stimulus s2 - w1",
            "Task2Stim_s2_minus_w1",
            CS.DEFAULT_RANDOM_STATE + 1100,
        ),
    ]

    for prefix, X, y, times, name, fig_prefix, seed in jobs:
        result, status, message = run_sliding_condition(
            X=X,
            y=y,
            times=times,
            subject=subject,
            condition_name=name,
            figure_prefix=fig_prefix,
            figures_dir=figures_dir,
            random_state=seed,
        )
        add_sliding_result(
            save_dict,
            prefix=prefix,
            result=result,
            status=status,
            message=message,
        )

    npz_path = os.path.join(
        results_dir,
        f"{subject}_Task1Resp_Task2Stim_ConfidenceDistance_sliding_scores_nondiscrete.npz",
    )
    save_dict.update(
        preprocessing_schema=np.asarray(CS.PREPROCESSING_SCHEMA),
        baseline=np.asarray(CS.S1_BASELINE_WINDOW),
        n_jobs=np.asarray(n_jobs),
        crop_r1=np.asarray(CS.LOCK_CONFIGS["r1"]["crop"]),
        crop_s2=np.asarray(CS.LOCK_CONFIGS["s2"]["crop"]),
        resample_hz=np.asarray(CS.DEFAULT_RESAMPLE_HZ),
        n_splits=np.asarray(CS.DEFAULT_N_SPLITS),
        test_size=np.asarray(CS.DEFAULT_TEST_SIZE),
        random_state=np.asarray(CS.DEFAULT_RANDOM_STATE),
    )
    np.savez_compressed(npz_path, **save_dict)
    print(f"[SAVE] sliding regression npz: {os.path.abspath(npz_path)}")

    save_behavior_used(data, results_dir)


def main():
    global n_jobs
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--subject",
        type=str,
        default=sub,
        help="Subject folder name, e.g. sub18",
    )
    parser.add_argument("--n-jobs", type=int, default=n_jobs)
    args = parser.parse_args()
    if args.n_jobs < 1:
        raise ValueError("n_jobs must be positive")
    n_jobs = args.n_jobs

    print("\n" + "#" * 100)
    print("SERVER SINGLE SUBJECT SLIDING CONFIDENCE-DISTANCE REGRESSION")
    print(f"Subject: {args.subject}")
    print("#" * 100)

    data = load_subject_common(args.subject)
    run_sliding_distance(data)

    print("\n" + "#" * 100)
    print(f"DONE SUBJECT: {args.subject}")
    print("#" * 100)


if __name__ == "__main__":
    main()
