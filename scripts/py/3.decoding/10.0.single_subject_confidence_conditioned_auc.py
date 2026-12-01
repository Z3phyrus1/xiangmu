# -*- coding: utf-8 -*-
"""
10.0.single_subject_confidence_conditioned_auc.py

Single-subject confidence-conditioned accuracy decoding.

Purpose
-------
For each subject:

    Task1 Response:
        low-confidence trials:  decode acc1 -> AUC
        high-confidence trials: decode acc1 -> AUC

    Task2 Stimulus:
        low-confidence trials:  decode acc1 -> AUC
        high-confidence trials: decode acc1 -> AUC

Then group-level script compares:

    high-confidence AUC vs low-confidence AUC

Important
---------
This is NOT confidence decoding.

This is:
    accuracy decoding within confidence conditions.

Confidence rule
---------------
    w1 from fit_par.txt where model == "sub2"
    abs1 from data_wide_wmPred.txt

    high confidence = 1 if abs1 >= w1
    low confidence  = 0 if abs1 < w1

Accuracy label
--------------
    acc1

Output
------
../../../results/confidence_conditioned_auc/{subject}/{subject}_confidence_conditioned_auc.npz

Figures
-------
../../../figures/confidence_conditioned_auc/{subject}/

Run
---
python3 10.0.single_subject_confidence_conditioned_auc.py --subject sub18
"""

import os
import re
import argparse
import traceback
from glob import glob

import numpy as np
import pandas as pd
import mne

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mne.stats import permutation_cluster_1samp_test

import common_settings as CS
import utils

# 单个任务的默认参数；生成器会定制这些赋值。
sub = "sub18"
n_jobs = 1


# ============================================================
# Fixed settings
# ============================================================

BEHAVIOR_FILENAME = "data_wide_wmPred.txt"
FIT_PAR_FILENAME = "fit_par.txt"
FIT_PAR_MODEL = "sub2"

RESULT_SUBDIR = "confidence_conditioned_auc"
FIGURE_SUBDIR = "confidence_conditioned_auc"

CHANCE_LEVEL = CS.CHANCE_LEVEL
ALPHA = CS.DEFAULT_ALPHA

N_SPLITS = CS.DEFAULT_N_SPLITS
TEST_SIZE = CS.DEFAULT_TEST_SIZE
RANDOM_STATE = CS.DEFAULT_RANDOM_STATE
N_PERMUTATIONS = CS.DEFAULT_N_PERMUTATIONS

RESAMPLE_HZ = CS.DEFAULT_RESAMPLE_HZ

MIN_CLASS_N = 5


# ============================================================
# Basic helpers
# ============================================================

def sub_id_from_subject(subject):
    m = re.search(r"\d+", subject)
    if m is None:
        raise RuntimeError(f"Cannot extract numeric subject id from: {subject}")
    return int(m.group())


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def save_behavior_used(
    beh_aligned,
    save_path,
    w1,
    abs1_values,
    y_conf,
    y_acc1,
):
    beh_out = beh_aligned.copy()
    beh_out["sub2_w1"] = w1
    beh_out["abs1_for_confidence"] = abs1_values
    beh_out["y_conf_high1_low0"] = y_conf
    beh_out["y_acc1_for_auc"] = y_acc1

    beh_out.to_csv(
        save_path,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"[SAVE] behavior used: {os.path.abspath(save_path)}")


# ============================================================
# Subject data loading copied from current successful logic
# ============================================================

def load_subject_common(subject):
    sub_id_int = sub_id_from_subject(subject)

    working_dir = os.path.join(CS.CLEAN_EEG_ROOT, subject)

    behavior_path = os.path.join(
        CS.BEHAVIOR_DIR,
        BEHAVIOR_FILENAME,
    )

    fit_par_path = os.path.join(
        CS.BEHAVIOR_DIR,
        FIT_PAR_FILENAME,
    )

    print("\n" + "=" * 90)
    print(f"LOAD SUBJECT: {subject}")
    print("=" * 90)
    print(f"working_dir: {os.path.abspath(working_dir)}")
    print(f"behavior_path: {os.path.abspath(behavior_path)}")
    print(f"fit_par_path: {os.path.abspath(fit_par_path)}")
    print("CONFIDENCE_RULE: high=1 if abs1 >= w1, low=0 if abs1 < w1")
    print("AUC label: acc1")
    print("=" * 90)

    if not os.path.isdir(working_dir):
        raise RuntimeError(f"clean_EEG subject folder does not exist: {working_dir}")

    if not os.path.isfile(behavior_path):
        raise RuntimeError(f"behavior file does not exist: {behavior_path}")

    if not os.path.isfile(fit_par_path):
        raise RuntimeError(f"fit_par file does not exist: {fit_par_path}")

    df_pred = utils.read_behavior(behavior_path)
    df_fit = utils.read_fit_par(fit_par_path)

    behavior_sessions = utils.get_behavior_sessions_for_subject(
        df_pred,
        sub_id_int,
    )

    keep_sessions = utils.behavior_sessions_to_eeg_sessions(
        behavior_sessions,
    )

    beh_aligned = utils.get_behavior_blocks_by_sessions(
        df_pred,
        sub_id_int,
        behavior_sessions,
    )

    w1 = utils.get_subject_w1(
        df_fit,
        sub_id_int,
        model=FIT_PAR_MODEL,
    )

    print(f"behavior_sessions: {behavior_sessions}")
    print(f"eeg sessions kept: {keep_sessions}")
    print(f"behavior rows: {len(beh_aligned)}")
    print(f"sub2 w1: {w1:.6f}")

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

    y_conf, abs1_values = utils.make_confidence_label(
        beh_aligned,
        w1,
        abs_col="abs1",
    )

    y_acc1 = utils.get_behavior_accuracy_label(
        beh_aligned,
        "acc1",
        "Task1 accuracy acc1",
    )

    utils.print_label_counts(
        "Confidence label, high=1 low=0",
        y_conf,
        require_two_classes=False,
    )

    utils.print_label_counts(
        "Accuracy label acc1",
        y_acc1,
        require_two_classes=False,
    )

    print("\nFirst 20 label check:")
    print(pd.DataFrame({
        "id_sess": beh_aligned["id_sess"].values[:20],
        "abs1": abs1_values[:20],
        "w1": np.repeat(w1, min(20, len(abs1_values))),
        "y_conf_high1_low0": y_conf[:20],
        "acc1": y_acc1[:20],
    }).to_string(index=False))

    X_t1_resp = ep_t1_resp.get_data(copy=False)
    X_t2_stim = ep_t2_stim.get_data(copy=False)

    print("\nFinal shape check:")
    print(f"  X_t1_resp: {X_t1_resp.shape}")
    print(f"  X_t2_stim: {X_t2_stim.shape}")
    print(f"  y_conf:    {len(y_conf)}")
    print(f"  y_acc1:    {len(y_acc1)}")

    return {
        "subject": subject,
        "sub_id_int": sub_id_int,
        "working_dir": working_dir,
        "beh_aligned": beh_aligned,
        "behavior_sessions": behavior_sessions,
        "keep_sessions": keep_sessions,
        "w1": w1,
        "abs1_values": abs1_values,
        "y_conf": y_conf,
        "y_acc1": y_acc1,
        "ep_t1_resp": ep_t1_resp,
        "ep_t2_stim": ep_t2_stim,
        "X_t1_resp": X_t1_resp,
        "X_t2_stim": X_t2_stim,
        "times_t1_resp": ep_t1_resp.times,
        "times_t2_stim": ep_t2_stim.times,
    }


# ============================================================
# Decoding
# ============================================================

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
    print(f"RUN SLIDING: {condition_name}")
    print("=" * 90)

    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)

    if len(y) < 5:
        msg = f"too few samples: {len(y)}"
        print(f"[SKIP] {condition_name}: {msg}")
        return None, "skipped", msg

    vals, counts = np.unique(y, return_counts=True)
    count_dict = dict(zip(vals.astype(int), counts.astype(int)))
    print(f"[INFO] {condition_name} label counts: {count_dict}")

    if len(vals) < 2:
        msg = f"label has only one class: {count_dict}"
        print(f"[SKIP] {condition_name}: {msg}")
        return None, "skipped", msg

    if counts.min() < MIN_CLASS_N:
        msg = f"too few samples in one class: {count_dict}, MIN_CLASS_N={MIN_CLASS_N}"
        print(f"[SKIP] {condition_name}: {msg}")
        return None, "skipped", msg

    try:
        result = utils.run_sliding_decoding_core(
            X=X,
            y=y,
            times=times,
            random_state=random_state,
            test_size=TEST_SIZE,
            n_splits=N_SPLITS,
            n_jobs=n_jobs,
        )

        T_obs, clusters, cluster_p_vals, H0 = permutation_cluster_1samp_test(
            result["scores"] - CHANCE_LEVEL,
            n_permutations=N_PERMUTATIONS,
            tail=1,
            threshold=None,
            out_type="mask",
            seed=random_state,
            n_jobs=1,
            verbose=False,
        )

        result["T_obs"] = T_obs
        result["clusters"] = clusters
        result["cluster_p_vals"] = cluster_p_vals
        result["H0"] = H0

        fig_path = os.path.join(
            figures_dir,
            f"{subject}_{figure_prefix}_cluster.png",
        )

        utils.plot_with_cluster_highlight(
            times=times,
            scores_mean=result["scores_mean"],
            scores_sem=result["scores_sem"],
            permutation_result=(T_obs, clusters, cluster_p_vals, H0),
            title=f"{condition_name} ({subject})",
            save_path=fig_path,
            chance_level=CHANCE_LEVEL,
            alpha=ALPHA,
        )

        return result, "done", "success"

    except Exception as e:
        msg = repr(e)
        print(f"[SKIP] {condition_name}: {msg}")
        print(traceback.format_exc())
        return None, "skipped", msg


def add_result(save_dict, prefix, result, status, message, times, n_trials, n_acc0, n_acc1):
    save_dict[f"{prefix}_status"] = np.array(status)
    save_dict[f"{prefix}_message"] = np.array(message)
    save_dict[f"{prefix}_times"] = times
    save_dict[f"{prefix}_n_trials"] = np.array(n_trials)
    save_dict[f"{prefix}_n_acc0"] = np.array(n_acc0)
    save_dict[f"{prefix}_n_acc1"] = np.array(n_acc1)

    if result is None:
        return

    save_dict[f"{prefix}_scores"] = result["scores"]
    save_dict[f"{prefix}_scores_mean"] = result["scores_mean"]
    save_dict[f"{prefix}_scores_sem"] = result["scores_sem"]

    if "T_obs" in result:
        save_dict[f"{prefix}_T_obs"] = result["T_obs"]

    if "cluster_p_vals" in result:
        save_dict[f"{prefix}_cluster_p_vals"] = result["cluster_p_vals"]


def run_one_condition(
    save_dict,
    X,
    y_acc,
    mask,
    times,
    subject,
    lock_name,
    conf_name,
    prefix,
    figures_dir,
    seed,
):
    X_sub = X[mask]
    y_sub = y_acc[mask]

    n_trials = int(len(y_sub))
    n_acc0 = int(np.sum(y_sub == 0))
    n_acc1 = int(np.sum(y_sub == 1))

    condition_name = f"{lock_name} accuracy decoding within {conf_name} confidence"
    figure_prefix = f"{lock_name.replace(' ', '')}_Accuracy_within_{conf_name}"

    result, status, msg = run_sliding_condition(
        X=X_sub,
        y=y_sub,
        times=times,
        subject=subject,
        condition_name=condition_name,
        figure_prefix=figure_prefix,
        figures_dir=figures_dir,
        random_state=seed,
    )

    add_result(
        save_dict=save_dict,
        prefix=prefix,
        result=result,
        status=status,
        message=msg,
        times=times,
        n_trials=n_trials,
        n_acc0=n_acc0,
        n_acc1=n_acc1,
    )


# ============================================================
# Main
# ============================================================

def run_subject(subject):
    data = load_subject_common(subject)

    results_dir = ensure_dir(
        os.path.join(
            CS.RESULTS_ROOT,
            RESULT_SUBDIR,
            subject,
        )
    )

    figures_dir = ensure_dir(
        os.path.join(
            CS.FIGURES_ROOT,
            FIGURE_SUBDIR,
            subject,
        )
    )

    y_conf = np.asarray(data["y_conf"]).astype(int)
    y_acc1 = np.asarray(data["y_acc1"]).astype(int)

    low_mask = y_conf == 0
    high_mask = y_conf == 1

    print("\n" + "=" * 90)
    print("CONFIDENCE-CONDITIONED AUC INPUT CHECK")
    print("=" * 90)
    print(f"low confidence trials:  {int(low_mask.sum())}")
    print(f"high confidence trials: {int(high_mask.sum())}")
    print(f"low acc counts:  {dict(zip(*np.unique(y_acc1[low_mask], return_counts=True)))}")
    print(f"high acc counts: {dict(zip(*np.unique(y_acc1[high_mask], return_counts=True)))}")
    print("=" * 90)

    save_dict = {
        "subject": np.array(subject),
        "sub_id_int": np.array(data["sub_id_int"]),

        "analysis": np.array("accuracy decoding within confidence conditions"),
        "confidence_rule": np.array(CS.CONFIDENCE_RULE),
        "confidence_label_schema": np.array(CS.CONFIDENCE_LABEL_SCHEMA),
        "auc_label": np.array("acc1"),
        "fit_par_model": np.array(FIT_PAR_MODEL),
        "behavior_filename": np.array(BEHAVIOR_FILENAME),
        "fit_par_filename": np.array(FIT_PAR_FILENAME),

        "sub2_w1": np.array(data["w1"]),
        "abs1": data["abs1_values"],
        "y_conf": y_conf,
        "y_acc1": y_acc1,

        "times_t1_resp": data["times_t1_resp"],
        "times_t2_stim": data["times_t2_stim"],

        "behavior_sessions": np.array(data["behavior_sessions"], dtype=str),
        "eeg_sessions": np.array(data["keep_sessions"], dtype=str),

        "n_behavior_rows": np.array(len(data["beh_aligned"])),
        "n_task1_resp_epochs": np.array(data["X_t1_resp"].shape[0]),
        "n_task2_stim_epochs": np.array(data["X_t2_stim"].shape[0]),

        "n_low_conf": np.array(int(low_mask.sum())),
        "n_high_conf": np.array(int(high_mask.sum())),
    }

    # Task1 Response
    run_one_condition(
        save_dict=save_dict,
        X=data["X_t1_resp"],
        y_acc=y_acc1,
        mask=low_mask,
        times=data["times_t1_resp"],
        subject=subject,
        lock_name="Task1 Response",
        conf_name="low",
        prefix="task1_resp_low_conf_auc",
        figures_dir=figures_dir,
        seed=RANDOM_STATE,
    )

    run_one_condition(
        save_dict=save_dict,
        X=data["X_t1_resp"],
        y_acc=y_acc1,
        mask=high_mask,
        times=data["times_t1_resp"],
        subject=subject,
        lock_name="Task1 Response",
        conf_name="high",
        prefix="task1_resp_high_conf_auc",
        figures_dir=figures_dir,
        seed=RANDOM_STATE + 100,
    )

    # Task2 Stimulus
    run_one_condition(
        save_dict=save_dict,
        X=data["X_t2_stim"],
        y_acc=y_acc1,
        mask=low_mask,
        times=data["times_t2_stim"],
        subject=subject,
        lock_name="Task2 Stimulus",
        conf_name="low",
        prefix="task2_stim_low_conf_auc",
        figures_dir=figures_dir,
        seed=RANDOM_STATE + 1000,
    )

    run_one_condition(
        save_dict=save_dict,
        X=data["X_t2_stim"],
        y_acc=y_acc1,
        mask=high_mask,
        times=data["times_t2_stim"],
        subject=subject,
        lock_name="Task2 Stimulus",
        conf_name="high",
        prefix="task2_stim_high_conf_auc",
        figures_dir=figures_dir,
        seed=RANDOM_STATE + 1100,
    )

    npz_path = os.path.join(
        results_dir,
        f"{subject}_confidence_conditioned_auc.npz",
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
        logreg_c=np.asarray(CS.DEFAULT_LOGREG_C),
    )
    np.savez_compressed(npz_path, **save_dict)

    save_behavior_used(
        beh_aligned=data["beh_aligned"],
        save_path=os.path.join(
            results_dir,
            f"{subject}_behavior_used_for_confidence_conditioned_auc.csv",
        ),
        w1=data["w1"],
        abs1_values=data["abs1_values"],
        y_conf=y_conf,
        y_acc1=y_acc1,
    )

    print("\n" + "=" * 90)
    print("[SAVE]")
    print(f"confidence-conditioned AUC npz: {os.path.abspath(npz_path)}")
    print("=" * 90)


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
    print("SINGLE SUBJECT CONFIDENCE-CONDITIONED AUC")
    print(f"Subject: {args.subject}")
    print("#" * 100)

    run_subject(args.subject)

    print("\n" + "#" * 100)
    print(f"DONE SUBJECT: {args.subject}")
    print("#" * 100)


if __name__ == "__main__":
    main()
