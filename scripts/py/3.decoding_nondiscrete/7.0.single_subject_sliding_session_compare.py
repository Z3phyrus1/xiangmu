# -*- coding: utf-8 -*-
"""
Created on Sun Jun 28 15:13:25 2026

@author: WANGLIANGFU

Purpose
-------
Compare EEG decoding between:
    early sessions: session 1-2
    late sessions:  session 3-4

This script uses original trial counts.
No downsampling / trial-count matching is performed.

Behavior source:
    data_nu.txt

Behavior structure:
    long format, one row per decision/task.
    This script converts it to trial-level wide format:
        acc1, acc2
        s1, s2
        abs1, abs2

Label definitions:
    Task1Resp:
        accuracy label   = acc1
        confidence label = abs1 >= w1

    Task2Stim:
        accuracy label   = acc2
        confidence label = abs2 >= w1

    1 = correct / high confidence
    0 = incorrect / low confidence

Outputs
-------
../../../results/decoding_session_compare_nondiscrete/{subject}/{session_set}/
../../../figures/decoding_session_compare_nondiscrete/{subject}/{session_set}/

Example
-------
python3 server_single_subject_decoding_session_compare.py --subject sub18 --session-set early
python3 server_single_subject_decoding_session_compare.py --subject sub18 --session-set late
"""

import os
import re
import sys
import glob
import argparse
import warnings
from pathlib import Path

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
from mne.decoding import SlidingEstimator, cross_val_multiscore
from mne.stats import permutation_cluster_1samp_test

import common_settings as CS
import utils


# =============================================================================
# User settings (CLI arguments override these values)
# =============================================================================

sub = "sub18"
load_data = "r1"
decode_type = "acc1"  # acc1 / acc2 / w1; acc is a legacy alias
decode_method = "sliding"
n_jobs = 4
session_set = "early"


# =============================================================================
# Paths
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent

PROJECT_ROOT = SCRIPT_DIR.parents[2]
# Expected:
# /home/ChenQi_13/xiangmu/scripts/py/bash_decoding_jobs_all
# parents[0] = scripts/py
# parents[1] = scripts
# parents[2] = xiangmu

DATA_ROOT = PROJECT_ROOT / "data"
EEG_ROOT = DATA_ROOT / "clean_nondiscrete"
BEHAVIOR_PATH = DATA_ROOT / "behavior_for_behavior" / "data_nu.txt"
FIT_PAR_PATH = DATA_ROOT / "behavior_for_behavior" / "fit_par.txt"

RESULT_ROOT = PROJECT_ROOT / "results" / "decoding_session_compare_nondiscrete"
FIGURE_ROOT = PROJECT_ROOT / "figures" / "decoding_session_compare_nondiscrete"


# =============================================================================
# Decoding parameters
# =============================================================================

DEFAULT_RESAMPLE_HZ = 100
DEFAULT_N_SPLITS = 100
DEFAULT_TEST_SIZE = 0.2
DEFAULT_RANDOM_STATE = 12345
DEFAULT_ALPHA = 0.05
CHANCE_LEVEL = 0.5

# Keep these configurable through CLI.
DEFAULT_CROP_TMIN = -0.5
DEFAULT_CROP_TMAX = 0.8

# Baseline can be changed if needed.
DEFAULT_BASELINE = None


# =============================================================================
# Utility functions
# =============================================================================

def subject_to_int(subject):
    """
    Convert 'sub18' or '18' to integer 18.
    """
    if isinstance(subject, int):
        return subject
    s = str(subject)
    m = re.search(r"(\d+)", s)
    if m is None:
        raise ValueError(f"Cannot parse subject id from: {subject}")
    return int(m.group(1))


def subject_to_name(subject):
    """
    Convert 18 or '18' to 'sub18'.
    Keep 'sub18' as 'sub18'.
    """
    sid = subject_to_int(subject)
    return f"sub{sid}"

def session_set_to_sessions(session_set):
    """
    Map session set name to behavior session numbers and EEG filename session tokens.

    EEG filenames use:
        sess1, sess2, sess3, sess4

    Behavior data_nu uses:
        session = 1, 2, 3, 4
    """
    if session_set == "early":
        return [1, 2], ["sess1", "sess2"]
    if session_set == "late":
        return [3, 4], ["sess3", "sess4"]

    raise ValueError(
        f"Unknown session_set: {session_set}. "
        "Allowed values are: early, late"
    )


def read_fit_par(fit_path):
    """
    Robustly read fit_par.txt.

    Supported subject-id columns:
        sub2
        id

    Supported threshold column:
        w1

    Also handles quoted column names such as:
        "model", "w1", "id"
    """
    fit_path = Path(fit_path)
    if not fit_path.exists():
        raise FileNotFoundError(f"fit_par not found: {fit_path}")

    # Try common separators.
    df = None
    last_error = None

    for sep in ["\t", ";", ",", r"\s+"]:
        try:
            temp = pd.read_csv(fit_path, sep=sep, engine="python")
            if temp.shape[1] >= 2:
                df = temp
                break
        except Exception as e:
            last_error = e

    if df is None:
        raise RuntimeError(
            f"Cannot read fit_par file: {fit_path}\n"
            f"Last error: {repr(last_error)}"
        )

    # Clean column names: remove spaces and quotes.
    df.columns = [
        str(c).strip().strip('"').strip("'")
        for c in df.columns
    ]

    print("[INFO] fit_par columns after cleaning:")
    print(list(df.columns))

    if "w1" not in df.columns:
        raise RuntimeError(
            f"fit_par file does not contain column 'w1'. "
            f"Columns are: {list(df.columns)}"
        )

    # Use sub2 if available; otherwise use id.
    if "sub2" in df.columns:
        subject_col = "sub2"
    elif "id" in df.columns:
        subject_col = "id"
    else:
        raise RuntimeError(
            "fit_par file does not contain subject id column. "
            "Expected 'sub2' or 'id'. "
            f"Columns are: {list(df.columns)}"
        )

    df[subject_col] = pd.to_numeric(df[subject_col], errors="coerce")
    df["w1"] = pd.to_numeric(df["w1"], errors="coerce")

    # Save the resolved subject column name for later.
    df.attrs["subject_col"] = subject_col

    print(f"[INFO] fit_par subject column uses: {subject_col}")

    return df


def get_subject_w1(df_fit, subject):
    """
    Get w1 for one subject.

    Works with either:
        sub2
        id
    """
    sid = subject_to_int(subject)

    subject_col = df_fit.attrs.get("subject_col", None)

    if subject_col is None:
        if "sub2" in df_fit.columns:
            subject_col = "sub2"
        elif "id" in df_fit.columns:
            subject_col = "id"
        else:
            raise RuntimeError(
                "Cannot determine subject id column in fit_par. "
                "Expected 'sub2' or 'id'."
            )

    temp = df_fit[df_fit[subject_col] == sid].copy()

    if temp.empty:
        raise RuntimeError(
            f"No w1 found for subject {sid} in fit_par "
            f"using subject column '{subject_col}'."
        )

    temp = temp.dropna(subset=["w1"])

    if temp.empty:
        raise RuntimeError(
            f"w1 is NA for subject {sid} in fit_par "
            f"using subject column '{subject_col}'."
        )

    # If there are multiple models/rows for this subject, use the first valid row.
    # This matches the minimal-change logic.
    w1 = float(temp.iloc[0]["w1"])

    print(f"[INFO] subject {sid} w1 = {w1}")
    print(f"[INFO] w1 source column: {subject_col}")

    return w1

def read_data_nu(path):
    """
    Read data_nu.txt.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"data_nu not found: {path}")

    df = pd.read_csv(path, sep=";")
    df.columns = [str(c).strip() for c in df.columns]

    required = [
        "id_sess",
        "block",
        "trial",
        "decision",
        "task",
        "acc",
        "id",
        "session",
        "s",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(
            f"data_nu missing required columns: {missing}\n"
            f"Current columns: {list(df.columns)}"
        )

    df["id"] = pd.to_numeric(df["id"], errors="coerce").astype("Int64")
    df["session"] = pd.to_numeric(df["session"], errors="coerce").astype("Int64")
    df["block"] = pd.to_numeric(df["block"], errors="coerce").astype("Int64")
    df["trial"] = pd.to_numeric(df["trial"], errors="coerce").astype("Int64")
    df["decision"] = pd.to_numeric(df["decision"], errors="coerce").astype("Int64")
    df["acc"] = pd.to_numeric(df["acc"], errors="coerce")
    df["s"] = pd.to_numeric(df["s"], errors="coerce")

    return df


def data_nu_to_wide_trials(df_nu, subject, behavior_sessions, required_columns=None):
    """
    Convert data_nu long format to trial-level wide format.

    One output row = one behavioral trial.

    Output columns:
        id
        session
        id_sess
        block
        trial
        acc1
        acc2
        s1
        s2
        abs1
        abs2
        task1
        task2
    """
    sid = subject_to_int(subject)

    df = df_nu[
        (df_nu["id"] == sid)
        & (df_nu["session"].isin(behavior_sessions))
    ].copy()

    if df.empty:
        raise RuntimeError(
            f"No behavior rows found in data_nu for subject {sid}, "
            f"sessions {behavior_sessions}."
        )

    df = df[df["decision"].isin([1, 2])].copy()

    if df.empty:
        raise RuntimeError(
            f"No decision 1/2 rows found for subject {sid}, "
            f"sessions {behavior_sessions}."
        )

    key_cols = ["id", "session", "id_sess", "block", "trial"]

    # Each trial should have decision 1 and decision 2 rows.
    wide_acc = (
        df.pivot_table(
            index=key_cols,
            columns="decision",
            values="acc",
            aggfunc="first",
        )
        .rename(columns={1: "acc1", 2: "acc2"})
    )

    wide_s = (
        df.pivot_table(
            index=key_cols,
            columns="decision",
            values="s",
            aggfunc="first",
        )
        .rename(columns={1: "s1", 2: "s2"})
    )

    wide_task = (
        df.pivot_table(
            index=key_cols,
            columns="decision",
            values="task",
            aggfunc="first",
        )
        .rename(columns={1: "task1", 2: "task2"})
    )

    wide = pd.concat([wide_acc, wide_s, wide_task], axis=1).reset_index()

    for column in ("acc1", "acc2", "s1", "s2"):
        if column in wide:
            wide[column] = pd.to_numeric(wide[column], errors="coerce")
    for source, target in (("s1", "abs1"), ("s2", "abs2")):
        if source in wide:
            wide[target] = wide[source].abs()
    required = list(required_columns) if required_columns is not None else ["acc1", "acc2", "abs1", "abs2"]
    missing = [column for column in required if column not in wide]
    if missing:
        raise RuntimeError(f"Wide behavior table missing requested labels: {missing}")
    wide = wide.sort_values(["session", "block", "trial"]).reset_index(drop=True)
    bad = wide[required].isna().any(axis=1)
    if bad.any():
        if required_columns is not None:
            raise utils.TrialAlignmentError("Missing requested label; refusing to drop/reindex behavioral trials")
        print(f"[WARN] Dropping {int(bad.sum())} trials with NA acc/abs labels.")
        wide = wide.loc[~bad].copy().reset_index(drop=True)

    print("[INFO] behavior wide table created")
    print(f"  subject: {sid}")
    print(f"  sessions: {behavior_sessions}")
    print(f"  n_trials: {len(wide)}")
    print("  rows by session:")
    print(wide.groupby("session").size().to_string())

    return wide


def list_subject_fif_files(subject):
    """
    Recursively list all fif files for one subject.
    """
    subject_name = subject_to_name(subject)
    sub_dir = EEG_ROOT / subject_name

    if not sub_dir.exists():
        raise FileNotFoundError(f"Subject EEG directory not found: {sub_dir}")

    files = sorted(glob.glob(str(sub_dir / "**" / "*.fif"), recursive=True))

    if not files:
        raise FileNotFoundError(f"No .fif files found under: {sub_dir}")

    return files


def filename_has_any(name, tokens):
    name = name.lower()
    return any(t.lower() in name for t in tokens)


def filter_files_by_session(files, eeg_sessions):
    """
    Keep files whose filename or path contains one of sess1/sess2/sess3/sess4.

    Expected EEG filename examples:
        clean_epochs_response1_ICA_sub18_clr1_sess1-epo.fif
        clean_epochs_task2_ICA_sub18_clr1_sess1-epo.fif
    """
    keep = []
    for f in files:
        low = f.lower()
        low_norm = low.replace("-", "_").replace(" ", "_")
        if any(sess.lower() in low_norm for sess in eeg_sessions):
            keep.append(f)
    return sorted(keep)
def filter_task_files(files, task_name):
    """
    Filter epoch files by analysis type.

    Expected filenames:
        Task1Resp:
            clean_epochs_response1_ICA_sub18_clr1_sess1-epo.fif
            clean_epochs_response1_ICA_sub18_clr1_sess2-epo.fif
            ...

        Task2Stim:
            clean_epochs_task2_ICA_sub18_clr1_sess1-epo.fif
            clean_epochs_task2_ICA_sub18_clr1_sess2-epo.fif
            ...

    Notes
    -----
    We intentionally use clean_epochs_* and exclude AR_epochs_*.
    """
    out = []

    for f in files:
        base = os.path.basename(f).lower()
        text = base.replace("-", "_").replace(" ", "_")

        # Only use clean epochs.
        if not text.startswith("clean_epochs"):
            continue

        # Exclude reject logs or non-epoch files if any slipped in.
        if "reject_log" in text:
            continue

        if not text.endswith("epo.fif"):
            continue

        if task_name == "task1_resp":
            # clean_epochs_response1_ICA_sub18_clr1_sess1-epo.fif
            if "response1" in text or "response_1" in text:
                out.append(f)

        elif task_name == "task2_stim":
            # clean_epochs_task2_ICA_sub18_clr1_sess1-epo.fif
            if "task2" in text or "task_2" in text:
                out.append(f)

        else:
            raise ValueError(f"Unknown task_name: {task_name}")

    return sorted(out)

def print_file_list(label, files, max_show=20):
    print(f"[INFO] {label}: n = {len(files)}")
    for f in files[:max_show]:
        print(f"  {f}")
    if len(files) > max_show:
        print(f"  ... {len(files) - max_show} more files")


def find_epoch_files(subject, eeg_sessions):
    """
    Find Task1 Response and Task2 Stimulus epoch files for one subject/session set.
    """
    all_files = list_subject_fif_files(subject)
    sess_files = filter_files_by_session(all_files, eeg_sessions)

    task1_resp_files = filter_task_files(sess_files, "task1_resp")
    task2_stim_files = filter_task_files(sess_files, "task2_stim")

    print_file_list("all session-matched fif files", sess_files, max_show=12)
    print_file_list("Task1 Response files", task1_resp_files)
    print_file_list("Task2 Stimulus files", task2_stim_files)

    if not task1_resp_files:
        raise FileNotFoundError(
            "No Task1 Response files found. "
            "Please check filename pattern for task1 response epochs."
        )

    if not task2_stim_files:
        raise FileNotFoundError(
            "No Task2 Stimulus files found. "
            "Please check filename pattern for task2 stimulus epochs."
        )

    return task1_resp_files, task2_stim_files


def find_lock_epoch_files(subject, eeg_sessions, load_data):
    """Find the exact configured epoch family for one selected lock."""
    subject_name = subject_to_name(subject)
    subject_dir = EEG_ROOT / subject_name
    pattern = CS.LOCK_CONFIGS[load_data]["epoch_pattern"]
    candidates = sorted(glob.glob(str(subject_dir / pattern)))
    selected = filter_files_by_session(candidates, eeg_sessions)
    if len(selected) != len(eeg_sessions):
        raise RuntimeError(
            f"{subject_name} {load_data}: expected {len(eeg_sessions)} files "
            f"matching {pattern}, found {len(selected)}"
        )
    for session_token in eeg_sessions:
        matches = [path for path in selected if session_token in Path(path).name]
        if len(matches) != 1:
            raise RuntimeError(
                f"{subject_name} {load_data} {session_token}: expected 1 file, found {len(matches)}"
            )
    return selected


def read_concat_epochs(
    files,
    crop_tmin=None,
    crop_tmax=None,
    baseline=None,
    resample_hz=None,
):
    """
    Read and concatenate epochs.

    Important:
    S1 baseline metadata is preserved during concatenation. The native local
    MNE baseline field stays None; common-S1 state lives in metadata.
    """
    epochs_list = []

    for f in files:
        print(f"[INFO] reading epochs: {f}")
        ep = utils.read_epochs_checked(f, preload=True, verbose="ERROR")

        utils.apply_analysis_baseline(ep, baseline)

        if crop_tmin is not None or crop_tmax is not None:
            ep.crop(tmin=crop_tmin, tmax=crop_tmax)

        if resample_hz is not None:
            ep.resample(resample_hz)

        # The common-S1 correction is not a target-local MNE baseline.
        ep.baseline = None

        # Preserve the per-trial S1 means and correction flags across files.

        epochs_list.append(ep)

    if len(epochs_list) == 1:
        epochs = epochs_list[0]
    else:
        epochs = mne.concatenate_epochs(epochs_list, verbose="ERROR")

    epochs.baseline = None

    print("[INFO] concatenated epochs")
    print(f"  n_epochs: {len(epochs)}")
    print(f"  n_channels: {len(epochs.ch_names)}")
    print(f"  time range: [{epochs.times[0]:.3f}, {epochs.times[-1]:.3f}]")
    print(f"  baseline metadata: {epochs.baseline}")

    return epochs


def strict_length_check(label, epochs, behavior):
    """
    Require EEG epoch number and behavior trial number to match.
    """
    n_ep = len(epochs)
    n_beh = len(behavior)

    if n_ep != n_beh:
        raise RuntimeError(
            f"[LENGTH ERROR] {label}: EEG epochs and behavior trials do not match.\n"
            f"  EEG epochs: {n_ep}\n"
            f"  Behavior trials: {n_beh}\n"
            "Do not continue before checking alignment."
        )

    print(f"[OK] length check passed for {label}: {n_ep} epochs/trials")


def print_label_counts(name, y, require_two_classes=True):
    """
    Print label counts and optionally require two classes.
    """
    y = np.asarray(y)
    unique, counts = np.unique(y, return_counts=True)
    count_dict = {int(k): int(v) for k, v in zip(unique, counts)}

    print(f"[INFO] {name} counts: {count_dict}")

    if require_two_classes and len(unique) < 2:
        raise RuntimeError(
            f"{name} has only one class: {count_dict}. "
            "Decoding requires two classes."
        )

    return count_dict


def make_labels(behavior_wide, w1):
    """
    Generate task-specific labels.

    Returns a dict of label arrays and masks.
    """
    y = {}

    y["task1_acc"] = behavior_wide["acc1"].astype(int).to_numpy()
    y["task2_acc"] = behavior_wide["acc2"].astype(int).to_numpy()

    y["task1_conf"] = (behavior_wide["abs1"].to_numpy() >= w1).astype(int)
    y["task2_conf"] = (behavior_wide["abs2"].to_numpy() >= w1).astype(int)

    y["task1_correct_mask"] = y["task1_acc"] == 1
    y["task2_correct_mask"] = y["task2_acc"] == 1

    print_label_counts("Task1 accuracy", y["task1_acc"], require_two_classes=False)
    print_label_counts("Task2 accuracy", y["task2_acc"], require_two_classes=False)
    print_label_counts("Task1 confidence", y["task1_conf"], require_two_classes=False)
    print_label_counts("Task2 confidence", y["task2_conf"], require_two_classes=False)

    print(
        f"[INFO] Task1 correct trials: {int(y['task1_correct_mask'].sum())} / {len(y['task1_correct_mask'])}"
    )
    print(
        f"[INFO] Task2 correct trials: {int(y['task2_correct_mask'].sum())} / {len(y['task2_correct_mask'])}"
    )

    return y


def get_X_y(epochs, y):
    """
    Convert epochs to X and validate y length.
    """
    X = epochs.get_data()
    y = np.asarray(y).astype(int)

    if len(X) != len(y):
        raise RuntimeError(
            f"X/y length mismatch: X has {len(X)} trials, y has {len(y)} labels."
        )

    return X, y


def run_sliding_decoding(
    X,
    y,
    times,
    condition_name,
    n_splits=DEFAULT_N_SPLITS,
    test_size=DEFAULT_TEST_SIZE,
    random_state=DEFAULT_RANDOM_STATE,
    n_jobs=1,
):
    """
    Run time-resolved decoding with AUC scoring.
    """
    y = np.asarray(y).astype(int)
    print_label_counts(condition_name, y, require_two_classes=True)

    # Basic class-count safety check.
    unique, counts = np.unique(y, return_counts=True)
    min_count = int(counts.min())

    if min_count < 4:
        raise RuntimeError(
            f"{condition_name}: too few samples in one class. "
            f"Class counts: {dict(zip(unique, counts))}"
        )

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            solver="liblinear",
            max_iter=1000,
            random_state=random_state,
        ),
    )

    time_decod = SlidingEstimator(
        clf,
        scoring="roc_auc",
        n_jobs=n_jobs,
        verbose=False,
    )

    cv = StratifiedShuffleSplit(
        n_splits=n_splits,
        test_size=test_size,
        random_state=random_state,
    )

    print(f"[INFO] start decoding: {condition_name}")
    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}")
    print(f"  n_splits: {n_splits}")
    print(f"  test_size: {test_size}")

    scores = cross_val_multiscore(
        time_decod,
        X,
        y,
        cv=cv,
        n_jobs=n_jobs,
        verbose=False,
    )

    scores_mean = scores.mean(axis=0)
    scores_sem = scores.std(axis=0, ddof=1) / np.sqrt(scores.shape[0])

    print(f"[OK] finished decoding: {condition_name}")
    print(f"  scores shape: {scores.shape}")
    print(f"  mean AUC range: [{scores_mean.min():.4f}, {scores_mean.max():.4f}]")

    return {
        "status": "ok",
        "scores": scores,
        "scores_mean": scores_mean,
        "scores_sem": scores_sem,
        "times": times,
        "condition_name": condition_name,
    }


def compute_cluster(scores, chance=CHANCE_LEVEL, alpha=DEFAULT_ALPHA, n_permutations=1000):
    """
    Cluster-based permutation correction across CV splits.

    Note
    ----
    This is a within-subject descriptive significance display across CV splits.
    Formal inference should still be done at the group level across subjects.
    """
    try:
        X = np.asarray(scores, dtype=float) - chance

        if X.ndim != 2:
            raise RuntimeError(f"scores should be 2D (cv_splits x time), got shape={X.shape}")

        T_obs, clusters, cluster_p_values, H0 = permutation_cluster_1samp_test(
            X,
            n_permutations=n_permutations,
            threshold=None,
            tail=0,
            out_type="mask",
            seed=DEFAULT_RANDOM_STATE,
            verbose=False,
        )

        return {
            "T_obs": T_obs,
            "clusters": clusters,
            "cluster_p_values": cluster_p_values,
            "H0": H0,
        }

    except Exception as e:
        print(f"[WARN] cluster permutation failed: {repr(e)}")
        return None

def plot_decoding_curve(
    result,
    save_path,
    title,
    chance=CHANCE_LEVEL,
    alpha=DEFAULT_ALPHA,
):
    """
    Plot mean AUC with SEM and cluster-permutation-corrected yellow significance lines.
    """
    times = result["times"]
    mean = result["scores_mean"]
    sem = result["scores_sem"]
    scores = result["scores"]

    cluster_result = compute_cluster(scores, chance=chance, alpha=alpha)

    fig, ax = plt.subplots(figsize=(8, 4.8))

    ax.plot(times, mean, linewidth=2, color="black")
    ax.fill_between(times, mean - sem, mean + sem, alpha=0.25)

    ax.axhline(chance, linestyle="--", linewidth=1, color="black")
    ax.axvline(0, linestyle="--", linewidth=1, color="black")

    ymin = min(float(np.nanmin(mean - sem)), chance) - 0.02
    ymax = max(float(np.nanmax(mean + sem)), chance) + 0.03
    ax.set_ylim(ymin, ymax)

    # 显著性用黄色横线，不再用整块填充
    if cluster_result is not None:
        clusters = cluster_result["clusters"]
        cluster_p_values = cluster_result["cluster_p_values"]

        sig_y = ymax - 0.01
        first_sig = True

        for clu, pval in zip(clusters, cluster_p_values):
            if pval >= alpha:
                continue

            mask = np.asarray(clu).astype(bool)
            mask = np.squeeze(mask)

            if mask.ndim != 1 or mask.shape[0] != len(times) or not mask.any():
                continue

            idx = np.where(mask)[0]

            ax.plot(
                [times[idx.min()], times[idx.max()]],
                [sig_y, sig_y],
                color="yellow",
                linewidth=4,
                solid_capstyle="butt",
                label="cluster permutation p < 0.05" if first_sig else None,
                zorder=5,
            )
            first_sig = False

    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("AUC")
    ax.grid(True, alpha=0.25)

    if ax.get_legend_handles_labels()[0]:
        ax.legend()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)

    print(f"[OK] saved figure: {save_path}")
    """
    Plot mean AUC with SEM and optional cluster highlights.
    """
    times = result["times"]
    mean = result["scores_mean"]
    sem = result["scores_sem"]
    scores = result["scores"]

    cluster_result = compute_cluster(scores, chance=chance, alpha=alpha)

    fig, ax = plt.subplots(figsize=(8, 4.8))

    ax.plot(times, mean, linewidth=2)
    ax.fill_between(times, mean - sem, mean + sem, alpha=0.25)

    ax.axhline(chance, linestyle="--", linewidth=1)
    ax.axvline(0, linestyle="--", linewidth=1)

    ymin = min(float(np.nanmin(mean - sem)), chance) - 0.02
    ymax = max(float(np.nanmax(mean + sem)), chance) + 0.02

    if cluster_result is not None:
        T_obs, clusters, cluster_p_values, H0 = cluster_result
        for clu, pval in zip(clusters, cluster_p_values):
            if pval < alpha:
                mask = np.asarray(clu).astype(bool)
                if mask.ndim > 1:
                    mask = mask.squeeze()
                if mask.shape[0] == len(times):
                    ax.fill_between(
                        times,
                        ymin,
                        ymax,
                        where=mask,
                        alpha=0.15,
                    )

    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("AUC")
    ax.set_ylim(ymin, ymax)
    ax.grid(True, alpha=0.25)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)

    print(f"[OK] saved figure: {save_path}")

def run_one_condition(
    X,
    y,
    times,
    condition_key,
    condition_title,
    fig_dir,
    n_splits,
    test_size,
    random_state,
    n_jobs,
):
    """
    Run one decoding condition.

    Important:
    Decoding result should still be saved even if plotting or cluster display fails.
    """
    try:
        result = run_sliding_decoding(
            X=X,
            y=y,
            times=times,
            condition_name=condition_title,
            n_splits=n_splits,
            test_size=test_size,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    except Exception as e:
        print(f"[ERROR] decoding failed: {condition_title}")
        print(f"  error: {repr(e)}")
        return {
            "status": "failed",
            "error": repr(e),
            "condition_name": condition_title,
            "times": times,
        }

    # Plotting failure should not invalidate decoded scores.
    try:
        fig_path = fig_dir / f"{condition_key}_cluster_perm_nondiscrete.png"

        plot_decoding_curve(
            result=result,
            save_path=fig_path,
            title=condition_title,
        )

    except Exception as e:
        print(f"[WARN] plotting failed: {condition_title}")
        print(f"  error: {repr(e)}")
        print("[WARN] decoding scores are still valid and will be saved.")

    return result
def save_results(result_path, results, metadata):
    """
    Save all condition results to one npz.
    """
    result_path = Path(result_path)
    result_path.parent.mkdir(parents=True, exist_ok=True)

    save_dict = {}

    for k, v in metadata.items():
        save_dict[k] = np.array(v)

    for key, res in results.items():
        save_dict[f"{key}_status"] = np.array(res.get("status", "unknown"))

        if res.get("status") == "ok":
            save_dict[f"{key}_scores"] = res["scores"]
            save_dict[f"{key}_scores_mean"] = res["scores_mean"]
            save_dict[f"{key}_scores_sem"] = res["scores_sem"]
            save_dict[f"{key}_times"] = res["times"]
        else:
            save_dict[f"{key}_error"] = np.array(res.get("error", ""))

    np.savez_compressed(result_path, **save_dict)

    print(f"[OK] saved results: {result_path}")


# =============================================================================
# Main pipeline
# =============================================================================

def run_selected_sliding(args):
    subject_name = subject_to_name(args.subject)
    subject_id = subject_to_int(args.subject)
    behavior_sessions, eeg_sessions = session_set_to_sessions(args.session_set)
    request = args.request

    out_result_dir = RESULT_ROOT / subject_name / args.session_set
    out_figure_dir = FIGURE_ROOT / subject_name / args.session_set
    out_result_dir.mkdir(parents=True, exist_ok=True)
    out_figure_dir.mkdir(parents=True, exist_ok=True)

    w1 = None
    if request["decode_type"] == "w1":
        w1 = get_subject_w1(read_fit_par(args.fit_par_path), subject_id)
    df_nu = read_data_nu(args.behavior_path)
    selected_rows = df_nu[(df_nu["id"] == subject_id) & df_nu["session"].isin(behavior_sessions)]
    if selected_rows.duplicated(["id", "session", "block", "trial", "decision"]).any():
        raise utils.TrialAlignmentError("duplicate behavior decision rows")
    requested_columns = ("abs1",) if request["decode_type"] == "w1" else (request["accuracy_column"],)
    behavior_wide = data_nu_to_wide_trials(
        df_nu, subject_id, behavior_sessions, required_columns=requested_columns
    )
    blocks = [behavior_wide.loc[behavior_wide["session"] == number].copy()
              for number in behavior_sessions]
    epochs, behavior_wide = utils.read_selected_session_epochs(
        EEG_ROOT / subject_name, request, blocks, eeg_sessions
    )
    y, label_definition = utils.select_sliding_label(behavior_wide, request, w1)
    request = {**request, "label_definition": label_definition}
    X, y = get_X_y(epochs, y)

    core_name = utils.build_decoding_core_name(
        subject_name,
        request["load_data"],
        request["decode_type"],
        request["decode_method"],
    )
    result = run_one_condition(
        X=X,
        y=y,
        times=epochs.times,
        condition_key=f"{core_name}_{args.session_set}",
        condition_title=f"{core_name} {args.session_set}",
        fig_dir=out_figure_dir,
        n_splits=args.n_splits,
        test_size=args.test_size,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
    )
    if result.get("status") != "ok":
        raise RuntimeError(result.get("error", "selected sliding decoding failed"))

    result_path = out_result_dir / f"{core_name}_{args.session_set}_scores_nondiscrete.npz"
    utils.save_standard_sliding_npz(
        result_path,
        {
            "scores_raw": result["scores"],
            "scores_mean": result["scores_mean"],
            "scores_sem": result["scores_sem"],
            "times": result["times"],
        },
        request,
        {
            "session_set": args.session_set,
            "cv_description": (
                f"StratifiedShuffleSplit(n_splits={args.n_splits}, "
                f"test_size={args.test_size}, random_state={args.random_state})"
            ),
            "behavior_sessions": np.asarray(behavior_sessions, dtype=int),
            "eeg_sessions": np.asarray(eeg_sessions, dtype=str),
            "n_trials": np.array(len(y)),
            "n_jobs": np.array(args.n_jobs),
        },
    )
    behavior_used = behavior_wide.copy()
    behavior_used["decoding_label"] = y
    behavior_used.to_csv(
        out_result_dir / f"{core_name}_{args.session_set}_behavior_nondiscrete.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (out_result_dir / f"{core_name}_{args.session_set}_alignment_nondiscrete.txt").write_text(
        f"behavior_sessions={behavior_sessions}\n"
        f"eeg_sessions={eeg_sessions}\n"
        f"n_trials={len(y)}\n",
        encoding="utf-8",
    )
    print(f"[OK] saved selected result: {result_path}")


def run_subject_session_set(args):
    if not args.legacy_all:
        return run_selected_sliding(args)

    subject_name = subject_to_name(args.subject)
    subject_id = subject_to_int(args.subject)

    behavior_sessions, eeg_sessions = session_set_to_sessions(args.session_set)

    print("=" * 80)
    print("[START] session compare decoding")
    print(f"subject: {subject_name}")
    print(f"session_set: {args.session_set}")
    print(f"behavior_sessions: {behavior_sessions}")
    print(f"eeg_sessions: {eeg_sessions}")
    print("=" * 80)

    out_result_dir = RESULT_ROOT / subject_name / args.session_set
    out_figure_dir = FIGURE_ROOT / subject_name / args.session_set
    out_result_dir.mkdir(parents=True, exist_ok=True)
    out_figure_dir.mkdir(parents=True, exist_ok=True)

    df_fit = read_fit_par(args.fit_par_path)
    w1 = get_subject_w1(df_fit, subject_id)

    df_nu = read_data_nu(args.behavior_path)
    behavior_wide = data_nu_to_wide_trials(
        df_nu=df_nu,
        subject=subject_id,
        behavior_sessions=behavior_sessions,
    )

    task1_resp_files, task2_stim_files = find_epoch_files(
        subject=subject_name,
        eeg_sessions=eeg_sessions,
    )

    task1_resp_epochs = read_concat_epochs(
        task1_resp_files,
        crop_tmin=args.crop_tmin,
        crop_tmax=args.crop_tmax,
        baseline=DEFAULT_BASELINE,
        resample_hz=args.resample_hz,
    )

    task2_stim_epochs = read_concat_epochs(
        task2_stim_files,
        crop_tmin=args.crop_tmin,
        crop_tmax=args.crop_tmax,
        baseline=DEFAULT_BASELINE,
        resample_hz=args.resample_hz,
    )

    strict_length_check("Task1Resp vs behavior", task1_resp_epochs, behavior_wide)
    strict_length_check("Task2Stim vs behavior", task2_stim_epochs, behavior_wide)

    labels = make_labels(behavior_wide, w1=w1)

    X_task1, _ = get_X_y(task1_resp_epochs, labels["task1_acc"])
    X_task2, _ = get_X_y(task2_stim_epochs, labels["task2_acc"])

    times_task1 = task1_resp_epochs.times.copy()
    times_task2 = task2_stim_epochs.times.copy()

    results = {}

    # -------------------------------------------------------------------------
    # Task1 Response decoding
    # -------------------------------------------------------------------------
    results["task1_conf_all"] = run_one_condition(
        X=X_task1,
        y=labels["task1_conf"],
        times=times_task1,
        condition_key=f"{subject_name}_{args.session_set}_Task1Resp_Confidence_all",
        condition_title=f"{subject_name} {args.session_set} Task1Resp Confidence all",
        fig_dir=out_figure_dir,
        n_splits=args.n_splits,
        test_size=args.test_size,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
    )

    task1_mask = labels["task1_correct_mask"]
    results["task1_conf_correct"] = run_one_condition(
        X=X_task1[task1_mask],
        y=labels["task1_conf"][task1_mask],
        times=times_task1,
        condition_key=f"{subject_name}_{args.session_set}_Task1Resp_Confidence_correct",
        condition_title=f"{subject_name} {args.session_set} Task1Resp Confidence correct",
        fig_dir=out_figure_dir,
        n_splits=args.n_splits,
        test_size=args.test_size,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
    )

    results["task1_acc"] = run_one_condition(
        X=X_task1,
        y=labels["task1_acc"],
        times=times_task1,
        condition_key=f"{subject_name}_{args.session_set}_Task1Resp_Accuracy",
        condition_title=f"{subject_name} {args.session_set} Task1Resp Accuracy",
        fig_dir=out_figure_dir,
        n_splits=args.n_splits,
        test_size=args.test_size,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
    )

    # -------------------------------------------------------------------------
    # Task2 Stimulus decoding
    # -------------------------------------------------------------------------
    results["task2_conf_all"] = run_one_condition(
        X=X_task2,
        y=labels["task2_conf"],
        times=times_task2,
        condition_key=f"{subject_name}_{args.session_set}_Task2Stim_Confidence_all",
        condition_title=f"{subject_name} {args.session_set} Task2Stim Confidence all",
        fig_dir=out_figure_dir,
        n_splits=args.n_splits,
        test_size=args.test_size,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
    )

    task2_mask = labels["task2_correct_mask"]
    results["task2_conf_correct"] = run_one_condition(
        X=X_task2[task2_mask],
        y=labels["task2_conf"][task2_mask],
        times=times_task2,
        condition_key=f"{subject_name}_{args.session_set}_Task2Stim_Confidence_correct",
        condition_title=f"{subject_name} {args.session_set} Task2Stim Confidence correct",
        fig_dir=out_figure_dir,
        n_splits=args.n_splits,
        test_size=args.test_size,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
    )

    results["task2_acc"] = run_one_condition(
        X=X_task2,
        y=labels["task2_acc"],
        times=times_task2,
        condition_key=f"{subject_name}_{args.session_set}_Task2Stim_Accuracy",
        condition_title=f"{subject_name} {args.session_set} Task2Stim Accuracy",
        fig_dir=out_figure_dir,
        n_splits=args.n_splits,
        test_size=args.test_size,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
    )

    result_path = (
        out_result_dir
        / f"{subject_name}_{args.session_set}_Task1Resp_Task2Stim_scores_nondiscrete.npz"
    )

    metadata = {
        "subject": subject_name,
        "subject_id": subject_id,
        "session_set": args.session_set,
        "behavior_sessions": np.array(behavior_sessions),
        "eeg_sessions": np.array(eeg_sessions),
        "w1": w1,
        "n_behavior_trials": len(behavior_wide),
        "n_task1_epochs": len(task1_resp_epochs),
        "n_task2_epochs": len(task2_stim_epochs),
        "crop_tmin": args.crop_tmin,
        "crop_tmax": args.crop_tmax,
        "resample_hz": args.resample_hz,
        "n_splits": args.n_splits,
        "test_size": args.test_size,
        "random_state": args.random_state,
    }

    save_results(result_path, results, metadata)

    print("=" * 80)
    print("[DONE] session compare decoding")
    print(f"subject: {subject_name}")
    print(f"session_set: {args.session_set}")
    print(f"result: {result_path}")
    print("=" * 80)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Run early-vs-late session decoding for one subject."
    )

    parser.add_argument(
        "--subject",
        default=sub,
        help="Subject name or id, e.g. sub18 or 18.",
    )

    parser.add_argument(
        "--session-set",
        default=session_set,
        choices=["early", "late"],
        help="early=session 1-2, late=session 3-4.",
    )

    parser.add_argument("--load-data", choices=("s1", "r1", "s2"), default=load_data)
    parser.add_argument("--decode-type", choices=CS.VALID_DECODE_TYPES, default=decode_type)
    parser.add_argument(
        "--decode-method", choices=("sliding",), default=decode_method
    )
    parser.add_argument(
        "--legacy-all",
        action="store_true",
        help="Run the original six-condition early/late sliding workflow.",
    )

    parser.add_argument(
        "--behavior-path",
        default=str(BEHAVIOR_PATH),
        help="Path to data_nu.txt.",
    )

    parser.add_argument(
        "--fit-par-path",
        default=str(FIT_PAR_PATH),
        help="Path to fit_par.txt.",
    )

    parser.add_argument(
        "--crop-tmin",
        type=float,
        default=DEFAULT_CROP_TMIN,
        help="Epoch crop tmin.",
    )

    parser.add_argument(
        "--crop-tmax",
        type=float,
        default=DEFAULT_CROP_TMAX,
        help="Epoch crop tmax.",
    )

    parser.add_argument(
        "--resample-hz",
        type=float,
        default=DEFAULT_RESAMPLE_HZ,
        help="Resample frequency. Use 0 to disable resampling.",
    )

    parser.add_argument(
        "--n-splits",
        type=int,
        default=DEFAULT_N_SPLITS,
        help="Number of CV splits.",
    )

    parser.add_argument(
        "--test-size",
        type=float,
        default=DEFAULT_TEST_SIZE,
        help="Test size for StratifiedShuffleSplit.",
    )

    parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_RANDOM_STATE,
        help="Random seed.",
    )

    parser.add_argument(
        "--n-jobs",
        type=int,
        default=n_jobs,
        help="Parallel jobs for decoding.",
    )

    return parser


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    parser = build_arg_parser()
    args = parser.parse_args()

    if args.n_jobs < 1:
        raise ValueError("--n-jobs must be at least 1")
    args.request = utils.resolve_decoding_request(
        subject_to_name(args.subject),
        args.load_data,
        args.decode_type,
        args.decode_method,
    )
    if not args.legacy_all and args.request["decode_method"] != "sliding":
        raise ValueError("7.0 only supports sliding; same-lock generalization uses 9.0 and cross-lock uses 29.0")

    if args.resample_hz is not None and args.resample_hz <= 0:
        args.resample_hz = None

    run_subject_session_set(args)


if __name__ == "__main__":
    main()
