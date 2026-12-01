# -*- coding: utf-8 -*-
"""
Created on Wed Jul  1 12:03:07 2026

@author: WANGLIANGFU

29.0.single_subject_cross_lock_generalization_session_compare.py

Single-subject temporal generalization decoding for early/late sessions.

Purpose
-------
For one subject and one session-set, run cross-task temporal generalization:

    Train: Task1 Response epochs
    Test:  Task2 Stimulus epochs

Session sets
------------
early = session 1-2
late  = session 3-4

Conditions
----------
1. scores_gen_acc
   label = acc1

2. scores_gen_conf
   label = abs1 >= w1

3. scores_gen_conf_correct_trials
   only acc1 == 1
   label = abs1 >= w1

Output
------
../../../results/cross_task_generalization_nondiscrete/{subject}/{session_set}/{subject}_{session_set}_generalization_results_nondiscrete.npz

Figures
-------
../../../figures/cross_task_generalization_nondiscrete/{subject}/{session_set}/

Run
---
python3 29.0.single_subject_cross_lock_generalization_session_compare.py --subject sub18 --session-set early
python3 29.0.single_subject_cross_lock_generalization_session_compare.py --subject sub18 --session-set late
"""

import os
import re
import argparse
import warnings
from pathlib import Path
from glob import glob

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mne

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit

from mne.decoding import GeneralizingEstimator

import common_settings as CS
import utils
import generalization

# 单个任务的默认参数；生成器会定制这些赋值。
sub = "sub18"
n_jobs = 1
session_set = "early"
gen_train_locks = ("s1", "r1", "s2")
gen_test_locks = ("s1", "r1", "s2")
gen_decode_types = ("acc1", "acc2", "w1")


# =============================================================================
# Paths
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]

EEG_ROOT = PROJECT_ROOT / "data" / "clean_nondiscrete"
BEHAVIOR_FILE = PROJECT_ROOT / "data" / "behavior_for_behavior" / "data_wide_wmPred.txt"
FIT_FILE = PROJECT_ROOT / "data" / "behavior_for_behavior" / "fit_par.txt"

RESULT_ROOT = PROJECT_ROOT / "results" / "cross_task_generalization_nondiscrete"
FIGURE_ROOT = PROJECT_ROOT / "figures" / "cross_task_generalization_nondiscrete"


# =============================================================================
# Parameters
# =============================================================================

# 实际窗口、基线和重采样率使用 common_settings.py 的 LOCK_CONFIGS['r1'/'s2']。

N_SPLITS = 100
TEST_SIZE = 0.2
RANDOM_STATE = 12345
N_JOBS = n_jobs

GENERALIZATION_TARGETS = {
    "accuracy": ("acc1", "acc1"),
    "confidence": ("confidence", "confidence"),
    "confidence_correct": ("confidence_correct", "confidence_correct"),
}

CHANCE_LEVEL = 0.5

HEATMAP_CMAP = "bwr"
HEATMAP_VMIN = 0.4
HEATMAP_VMAX = 0.6


# =============================================================================
# Helpers
# =============================================================================

def subject_to_id(subject):
    """
    sub18 -> 18
    """
    m = re.search(r"(\d+)", str(subject))
    if not m:
        raise RuntimeError(f"Cannot parse subject id from: {subject}")
    return int(m.group(1))


def read_table_auto(path):
    """
    Read txt/csv table with automatic separator detection.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    try:
        return pd.read_csv(path, sep=None, engine="python")
    except Exception:
        pass

    for sep in ["\t", ",", " ", r"\s+"]:
        try:
            return pd.read_csv(path, sep=sep, engine="python")
        except Exception:
            continue

    raise RuntimeError(f"Cannot read table: {path}")


def find_column(df, candidates, required=True):
    """
    Find first matching column from candidate names.
    """
    cols = list(df.columns)
    lower_map = {str(c).lower(): c for c in cols}

    for cand in candidates:
        if cand in cols:
            return cand
        if str(cand).lower() in lower_map:
            return lower_map[str(cand).lower()]

    if required:
        raise RuntimeError(
            f"Cannot find column. Candidates={candidates}, available={cols}"
        )

    return None


def get_subject_w1(df_fit, subject_id):
    """Use the intended sub2 model, never an arbitrary first model row."""
    return utils.get_subject_w1(df_fit, subject_id, model=CS.FIT_PAR_MODEL)


def filter_behavior_subject(df, subject_id):
    """
    Filter behavior rows for one subject.
    """
    subject_col = find_column(
        df,
        ["id", "sub", "subject", "Subject", "sub2", "SUBJECT"],
        required=False,
    )

    if subject_col is None:
        # Try id_sess like 18cl03
        id_sess_col = find_column(df, ["id_sess", "idsess", "session_id"], required=False)
        if id_sess_col is None:
            raise RuntimeError(
                "Cannot identify subject column in behavior table. "
                f"Available columns: {list(df.columns)}"
            )

        pat = re.compile(rf"^{int(subject_id)}\D")
        mask = df[id_sess_col].astype(str).map(lambda x: bool(pat.search(x)))
        return df.loc[mask].copy()

    sid = pd.to_numeric(df[subject_col], errors="coerce")
    return df.loc[sid == int(subject_id)].copy()


def session_number_from_text(x):
    """
    Extract session number from text.

    Supports:
        18cl01 -> 1
        sub18_cl03 -> 3
        session4 -> 4
        04 -> 4
    """
    s = str(x)

    m = re.search(r"cl0?([1-4])", s, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))

    m = re.search(r"sess(?:ion)?[_-]?0?([1-4])", s, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))

    m = re.search(r"[_-]0?([1-4])(?:\D|$)", s)
    if m:
        return int(m.group(1))

    m = re.search(r"0?([1-4])$", s)
    if m:
        return int(m.group(1))

    return None


def add_behavior_session_number(df):
    """
    Add _session_number_ column to behavior.
    """
    df = df.copy()

    sess_col = find_column(
        df,
        [
            "session",
            "sess",
            "session_id",
            "id_sess",
            "idsess",
            "idSess",
            "block",
            "run",
        ],
        required=False,
    )

    if sess_col is None:
        raise RuntimeError(
            "Cannot find session column in behavior table. "
            f"Available columns: {list(df.columns)}"
        )

    sess_num = df[sess_col].map(session_number_from_text)

    if sess_num.isna().all():
        # Maybe numeric session column
        sess_num = pd.to_numeric(df[sess_col], errors="coerce")

    df["_session_number_"] = pd.to_numeric(sess_num, errors="coerce")

    return df


def filter_behavior_session_set(df, session_set):
    """
    early = session 1,2
    late  = session 3,4
    """
    df = add_behavior_session_number(df)

    if session_set == "early":
        keep = [1, 2]
    elif session_set == "late":
        keep = [3, 4]
    else:
        raise ValueError(f"Unknown session_set: {session_set}")

    out = df.loc[df["_session_number_"].isin(keep)].copy()

    if len(out) == 0:
        raise RuntimeError(f"No behavior rows for session_set={session_set}")

    return out


def file_session_number(path):
    """
    Extract session number from filename/path.
    """
    return session_number_from_text(str(path))


def find_epoch_files(subject, session_set):
    """
    Find exactly one r1 and one s2 epoch file for every requested session.
    """
    subject_dir = EEG_ROOT / subject

    if not subject_dir.exists():
        raise FileNotFoundError(f"Subject EEG directory not found: {subject_dir}")

    if session_set == "early":
        keep_sessions = (1, 2)
    elif session_set == "late":
        keep_sessions = (3, 4)
    else:
        raise ValueError(f"Unknown session_set: {session_set}")

    def index_files(load_data):
        pattern = CS.LOCK_CONFIGS[load_data]["epoch_pattern"]
        candidates = sorted(subject_dir.glob(pattern))
        indexed = {}
        for session_number in keep_sessions:
            matches = [
                path for path in candidates
                if file_session_number(path) == session_number
            ]
            if len(matches) != 1:
                raise RuntimeError(
                    f"{subject} {load_data} session {session_number}: "
                    f"expected exactly 1 file matching {pattern}, found {len(matches)}"
                )
            indexed[session_number] = matches[0]
        return indexed

    return index_files("r1"), index_files("s2")


def read_one_session_epoch(path, load_data):
    """Read one session, retain trial provenance, then preprocess."""
    config = CS.LOCK_CONFIGS[load_data]
    epochs = utils.read_epochs_checked(str(path), preload=True, verbose="ERROR")
    md = epochs.metadata
    if md is None or not {"trial_id", "n_trials", "trial_key"}.issubset(md.columns):
        raise utils.TrialAlignmentError("Missing v2 trial provenance")
    ids = pd.to_numeric(md["trial_id"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(ids).all() or not np.equal(ids, np.floor(ids)).all():
        raise utils.TrialAlignmentError("Invalid trial_id")
    selection = ids.astype(int)
    utils.apply_analysis_baseline(epochs, config["baseline"])
    utils.crop_generalization_epochs(epochs, config["crop"])
    epochs.resample(config["resample_hz"], npad="auto")
    return epochs, selection


def result_filename(subject, session_set):
    return f"{subject}_{session_set}_generalization_results_nondiscrete.npz"


def prepare_labels(df_beh, w1):
    """
    Create labels from behavior.

    acc label:
        acc1

    confidence label:
        abs1 >= w1
        1 = high confidence
        0 = low confidence
    """
    acc_col = find_column(df_beh, ["acc1", "correct1", "accuracy1"], required=True)
    abs_col = find_column(df_beh, ["abs1", "ABS1"], required=True)

    acc1 = pd.to_numeric(df_beh[acc_col], errors="coerce").to_numpy()
    abs1 = pd.to_numeric(df_beh[abs_col], errors="coerce").to_numpy()

    good = np.isfinite(acc1) & np.isfinite(abs1)

    if not np.isin(acc1[good], [0, 1]).all():
        raise RuntimeError('acc1 must contain only 0/1 labels; refusing integer truncation')

    acc1 = acc1[good].astype(int)
    abs1 = abs1[good].astype(float)

    conf = (abs1 >= float(w1)).astype(int)

    return acc1, conf, good


def check_binary_label(y, name):
    """
    Check binary label has two classes.
    """
    y = np.asarray(y).astype(int)
    vals, counts = np.unique(y, return_counts=True)

    if len(vals) < 2:
        raise RuntimeError(f"{name} has only one class: {dict(zip(vals, counts))}")

    if counts.min() < 2:
        raise RuntimeError(f"{name} has too few samples per class: {dict(zip(vals, counts))}")

    print(f"[INFO] {name} label counts: {dict(zip(vals, counts))}")


def run_generalization_core(X_train_task, X_test_task, y_train, y_test, times_train, times_test, condition_name):
    """
    Run temporal generalization.

    X_train_task:
        Task1Resp data, n_trials x n_channels x n_train_times

    X_test_task:
        Task2Stim data, n_trials x n_channels x n_test_times
    """
    X_train_task = np.asarray(X_train_task, dtype=float)
    X_test_task = np.asarray(X_test_task, dtype=float)
    y_train = np.asarray(y_train).astype(int)
    y_test = np.asarray(y_test).astype(int)

    if X_train_task.shape[0] != len(y_train):
        raise RuntimeError(
            f"X_train/y_train length mismatch: {X_train_task.shape[0]} vs {len(y_train)}"
        )

    if X_test_task.shape[0] != len(y_test):
        raise RuntimeError(
            f"X_test/y_test length mismatch: {X_test_task.shape[0]} vs {len(y_test)}"
        )

    check_binary_label(y_train, condition_name + " train")
    check_binary_label(y_test, condition_name + " test")

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            solver="liblinear",
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
    )

    gen = GeneralizingEstimator(
        clf,
        scoring="roc_auc",
        n_jobs=N_JOBS,
        verbose=False,
    )

    cv = StratifiedShuffleSplit(
        n_splits=N_SPLITS,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    split_scores = []

    for i, (train_idx, test_idx) in enumerate(cv.split(X_train_task, y_train), start=1):
        gen.fit(X_train_task[train_idx], y_train[train_idx])
        score = gen.score(X_test_task[test_idx], y_test[test_idx])
        score = np.asarray(score, dtype=float)

        if score.shape != (len(times_train), len(times_test)):
            raise RuntimeError(
                f"Unexpected generalization score shape: {score.shape}, "
                f"expected {(len(times_train), len(times_test))}"
            )

        split_scores.append(score)

        if i % 10 == 0 or i == 1:
            print(f"[INFO] {condition_name}: split {i}/{N_SPLITS}")

    split_scores = np.stack(split_scores, axis=0)
    mean_scores = split_scores.mean(axis=0)
    sem_scores = split_scores.std(axis=0, ddof=1) / np.sqrt(split_scores.shape[0])

    return {
        "scores": split_scores,
        "scores_mean": mean_scores,
        "scores_sem": sem_scores,
    }


def plot_generalization_matrix(mat, times_train, times_test, title, save_path):
    """
    Plot one subject temporal generalization matrix.
    """
    fig, ax = plt.subplots(figsize=(7, 6))

    im = ax.imshow(
        mat,
        origin="lower",
        aspect="auto",
        extent=[
            times_test[0],
            times_test[-1],
            times_train[0],
            times_train[-1],
        ],
        cmap=HEATMAP_CMAP,
        vmin=HEATMAP_VMIN,
        vmax=HEATMAP_VMAX,
        interpolation="nearest",
    )

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("AUC")

    ax.axhline(0, linestyle="--", linewidth=1, color="black")
    ax.axvline(0, linestyle="--", linewidth=1, color="black")

    ax.set_title(title)
    ax.set_xlabel("Test time, Task2Stim (s)")
    ax.set_ylabel("Train time, Task1Resp (s)")

    fig.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)

    print(f"[OK] saved figure: {save_path}")


def put_result(save_dict, prefix, result):
    """
    Save one condition result into dict.
    """
    save_dict[f"{prefix}_status"] = np.array("done")
    save_dict[f"{prefix}_error"] = np.array("")
    save_dict[prefix] = result["scores_mean"]
    save_dict[f"{prefix}_scores"] = result["scores"]
    save_dict[f"{prefix}_scores_mean"] = result["scores_mean"]
    save_dict[f"{prefix}_scores_sem"] = result["scores_sem"]


def put_failed(save_dict, prefix, error):
    """
    Save failed status.
    """
    save_dict[f"{prefix}_status"] = np.array("failed")
    save_dict[f"{prefix}_error"] = np.array(repr(error))


# =============================================================================
# Main run
# =============================================================================

def run_subject_session_set(args):
    subject = args.subject
    session_set = args.session_set
    subject_id = subject_to_id(subject)

    out_dir = RESULT_ROOT / subject / session_set
    fig_dir = FIGURE_ROOT / subject / session_set
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    out_npz = out_dir / result_filename(subject, session_set)

    print("=" * 80)
    print("[START] single-subject generalization session compare")
    print(f"subject: {subject}")
    print(f"subject_id: {subject_id}")
    print(f"session_set: {session_set}")
    print(f"EEG_ROOT: {EEG_ROOT}")
    print(f"BEHAVIOR_FILE: {BEHAVIOR_FILE}")
    print(f"FIT_FILE: {FIT_FILE}")
    print(f"output: {out_npz}")
    print("=" * 80)

    df_beh = read_table_auto(BEHAVIOR_FILE)
    df_fit = read_table_auto(FIT_FILE)

    w1 = get_subject_w1(df_fit, subject_id)

    df_sub = filter_behavior_subject(df_beh, subject_id)
    df_sess = filter_behavior_session_set(df_sub, session_set)

    print(f"[INFO] behavior rows subject: {len(df_sub)}")
    print(f"[INFO] behavior rows session_set={session_set}: {len(df_sess)}")
    print(f"[INFO] w1: {w1}")

    session_numbers = (1, 2) if session_set == "early" else (3, 4)
    behavior_blocks = {}
    for session_number in session_numbers:
        block = df_sess.loc[
            df_sess["_session_number_"] == session_number
        ].copy()
        if block.empty:
            raise RuntimeError(
                f"No behavior trials for {subject} session {session_number}"
            )
        behavior_blocks[session_number] = block

    task1_resp_files, task2_stim_files = find_epoch_files(subject, session_set)
    task1_by_session = {}
    task2_by_session = {}
    task1_selections = {}
    task2_selections = {}

    for session_number in session_numbers:
        task1_by_session[session_number], task1_selections[session_number] = (
            read_one_session_epoch(task1_resp_files[session_number], "r1")
        )
        task2_by_session[session_number], task2_selections[session_number] = (
            read_one_session_epoch(task2_stim_files[session_number], "s2")
        )

    try:
        behavior_aligned = pd.concat([
            utils.validate_generalization_pair(task1_by_session[number], task2_by_session[number],
                                               behavior_blocks[number], number)
            for number in session_numbers
        ], ignore_index=True)
    except utils.TrialAlignmentError as error:
        report_path = out_dir / f"{subject}_{session_set}_alignment_error_nondiscrete.txt"
        report_path.write_text(str(error) + "\n", encoding="utf-8")
        raise

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        epochs_t1 = mne.concatenate_epochs(
            [task1_by_session[number] for number in session_numbers]
        )
        epochs_t2 = mne.concatenate_epochs(
            [task2_by_session[number] for number in session_numbers]
        )

    X_t1 = epochs_t1.get_data()
    X_t2 = epochs_t2.get_data()

    times_train = epochs_t1.times.copy()
    times_test = epochs_t2.times.copy()

    utils.strict_length_check(
        Task1_Response_epochs=epochs_t1,
        Task2_Stim_epochs=epochs_t2,
        Behavior_rows=behavior_aligned,
    )

    acc1, conf, good_beh = prepare_labels(behavior_aligned, w1)
    X_t1 = X_t1[good_beh]
    X_t2 = X_t2[good_beh]

    if len(acc1) == 0:
        raise RuntimeError("No usable trials after strict alignment.")

    save_dict = {
        **utils.generalization_result_metadata(
            epochs_t1, epochs_t2,
            'paired_StratifiedShuffleSplit; StandardScaler+LogisticRegression(l2,liblinear,C=1,balanced)'
        ),
        "subject": np.array(subject),
        "subject_id": np.array(subject_id),
        "session_set": np.array(session_set),
        "w1": np.array(w1),
        "n_behavior_trials": np.array(len(behavior_aligned)),
        "n_task1_epochs": np.array(X_t1.shape[0]),
        "n_task2_epochs": np.array(X_t2.shape[0]),
        "behavior_sessions": np.asarray(session_numbers, dtype=int),
        "eeg_sessions": np.asarray(session_numbers, dtype=int),
        "r1_epoch_pattern": np.array(CS.LOCK_CONFIGS["r1"]["epoch_pattern"]),
        "s2_epoch_pattern": np.array(CS.LOCK_CONFIGS["s2"]["epoch_pattern"]),
        "r1_baseline": np.asarray(CS.LOCK_CONFIGS["r1"]["baseline"], dtype=float),
        "s2_baseline": np.asarray(CS.LOCK_CONFIGS["s2"]["baseline"], dtype=float),
        "r1_crop": np.asarray(CS.LOCK_CONFIGS["r1"]["crop"], dtype=float),
        "s2_crop": np.asarray(CS.LOCK_CONFIGS["s2"]["crop"], dtype=float),
        "resample_hz": np.array(CS.LOCK_CONFIGS["r1"]["resample_hz"]),
        "n_splits": np.array(N_SPLITS),
        "test_size": np.array(TEST_SIZE),
        "random_state": np.array(RANDOM_STATE),
        "times_train": times_train,
        "times_test": times_test,
    }
    behavior_used = behavior_aligned.loc[good_beh].copy()
    behavior_used['y_acc1'] = acc1
    behavior_used['y_conf'] = conf
    behavior_used['sub2_w1'] = w1
    behavior_used.to_csv(out_dir / f'{subject}_{session_set}_behavior_used_nondiscrete.csv', index=False)

    # -------------------------------------------------------------------------
    # Accuracy generalization
    # -------------------------------------------------------------------------
    try:
        print("\n" + "-" * 80)
        print("[RUN] scores_gen_acc")
        print("-" * 80)

        result = run_generalization_core(
            X_train_task=X_t1,
            X_test_task=X_t2,
            y_train=acc1,
            y_test=acc1,
            times_train=times_train,
            times_test=times_test,
            condition_name="accuracy generalization acc1",
        )

        put_result(save_dict, "scores_gen_acc", result)

        plot_generalization_matrix(
            result["scores_mean"],
            times_train,
            times_test,
            f"{subject} {session_set}: accuracy generalization acc1",
            fig_dir / "scores_gen_acc_nondiscrete.png",
        )

    except Exception as e:
        print(f"[ERROR] scores_gen_acc failed: {repr(e)}")
        put_failed(save_dict, "scores_gen_acc", e)

    # -------------------------------------------------------------------------
    # Confidence all trials
    # -------------------------------------------------------------------------
    try:
        print("\n" + "-" * 80)
        print("[RUN] scores_gen_conf")
        print("-" * 80)

        result = run_generalization_core(
            X_train_task=X_t1,
            X_test_task=X_t2,
            y_train=conf,
            y_test=conf,
            times_train=times_train,
            times_test=times_test,
            condition_name="confidence generalization all trials",
        )

        put_result(save_dict, "scores_gen_conf", result)

        plot_generalization_matrix(
            result["scores_mean"],
            times_train,
            times_test,
            f"{subject} {session_set}: confidence generalization all trials",
            fig_dir / "scores_gen_conf_nondiscrete.png",
        )

    except Exception as e:
        print(f"[ERROR] scores_gen_conf failed: {repr(e)}")
        put_failed(save_dict, "scores_gen_conf", e)

    # -------------------------------------------------------------------------
    # Confidence correct trials only
    # -------------------------------------------------------------------------
    try:
        print("\n" + "-" * 80)
        print("[RUN] scores_gen_conf_correct_trials")
        print("-" * 80)

        mask_correct = acc1 == 1

        if mask_correct.sum() < 4:
            raise RuntimeError(f"Too few correct trials: {mask_correct.sum()}")

        X_t1_c = X_t1[mask_correct]
        X_t2_c = X_t2[mask_correct]
        conf_c = conf[mask_correct]

        result = run_generalization_core(
            X_train_task=X_t1_c,
            X_test_task=X_t2_c,
            y_train=conf_c,
            y_test=conf_c,
            times_train=times_train,
            times_test=times_test,
            condition_name="confidence generalization correct trials only",
        )

        put_result(save_dict, "scores_gen_conf_correct_trials", result)

        plot_generalization_matrix(
            result["scores_mean"],
            times_train,
            times_test,
            f"{subject} {session_set}: confidence generalization correct trials only",
            fig_dir / "scores_gen_conf_correct_trials_nondiscrete.png",
        )

    except Exception as e:
        print(f"[ERROR] scores_gen_conf_correct_trials failed: {repr(e)}")
        put_failed(save_dict, "scores_gen_conf_correct_trials", e)

    np.savez_compressed(out_npz, **save_dict)

    print(f"[OK] saved result: {out_npz}")
    print("[DONE]")


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--subject",
        default=sub,
        help="Subject name, e.g. sub18",
    )

    parser.add_argument(
        "--session-set",
        default=session_set,
        choices=["early", "late"],
        help="early=session1-2, late=session3-4",
    )

    parser.add_argument("--n-jobs", type=int, default=n_jobs)
    generalization.add_selection_arguments(parser, gen_train_locks, gen_test_locks, gen_decode_types)
    parser.add_argument("--legacy-generalization", action="store_true")
    return parser.parse_args()


def main():
    global N_JOBS
    args = parse_args()
    if args.n_jobs < 1:
        raise ValueError('n_jobs must be positive')
    N_JOBS = args.n_jobs
    if args.legacy_generalization:
        return run_subject_session_set(args)
    return generalization.run_selection(
        args.subject, args.train_lock, args.test_lock, args.gen_decode_types,
        RESULT_ROOT, FIGURE_ROOT, session_set=args.session_set,
        eeg_root=EEG_ROOT, behavior_path=BEHAVIOR_FILE, fit_par_path=FIT_FILE,
        n_splits=N_SPLITS, test_size=TEST_SIZE, random_state=RANDOM_STATE,
        n_jobs=N_JOBS, estimator_kind='fixed_l2')


if __name__ == "__main__":
    main()
