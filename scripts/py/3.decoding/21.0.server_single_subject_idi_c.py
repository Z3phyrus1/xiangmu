# -*- coding: utf-8 -*-
"""
21.0.server_single_subject_idi_c.py

Single-subject Response1 ERP + behavioral c estimation (input for 22.0/23.0) using repeated
50-trial subsampling.

Behavioral logic
----------------
1. Read data_nu.txt and convert the long table to one row per trial.
2. Keep only trials satisfying the ABSOLUTE-difficulty criterion:
       |s1| <= 1 and |s2| <= 1
3. Within each resample, draw 50 eligible trials WITHOUT replacement.
4. Repeat the draw 100 times (default), allowing different resamples to share
   original trials.
5. For each resample r, compute:
       mean_acc1[r] = mean(acc1 across the sampled trials)
       mean_acc2[r] = mean(acc2 across the sampled trials)
       c[r] = mean_acc2[r] - mean_acc1[r]
6. Use the exact same sampled trial indices to compute a Response1 ERP for that
   resample.
7. Average ACROSS resamples to obtain one resampled-mean subject-level estimate:
       resampled_mean_c   = mean(c[r])
       resampled_mean_erp = mean(ERP[r], axis=resample)

Important
---------
The 100 resamples are used to average the subject-level ERP and c across resamples. They are
NOT treated as 100 independent training/test observations. This script does no
R^2 regression or decoding. The independent unit for later group analysis is
one subject.

Expected server location
------------------------
Place under <project>/scripts/py/3.decoding/ (or an equivalent directory where
SCRIPT_DIR.parents[2] resolves to the project root).

Inputs
------
    <project>/data/behavior_for_behavior/data_nu.txt
    <project>/data/clean_EEG/subXX/**/clean_epochs_response1_ICA_*-epo.fif

Outputs
-------
    <project>/results/idi_c/subXX/
    <project>/figures/idi_c/subXX/

Example
-------
    "$CONDA_PREFIX/bin/python" 21.0.server_single_subject_idi_c.py --subject sub18
"""

import os
import re
import glob
import math
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mne
from eeg_baseline import read_epochs_checked, apply_analysis_baseline



# =============================================================================
# Paths
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent

def _infer_project_root(script_dir):
    """Resolve project root while allowing a test/local override."""
    override = os.environ.get("XIANGMU_PROJECT_ROOT", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    if len(script_dir.parents) >= 3:
        return script_dir.parents[2]
    return script_dir

PROJECT_ROOT = _infer_project_root(SCRIPT_DIR)

DATA_ROOT = PROJECT_ROOT / "data"
EEG_ROOT = DATA_ROOT / "clean_EEG"
BEHAVIOR_PATH = DATA_ROOT / "behavior_for_behavior" / "data_nu.txt"

RESULT_ROOT = PROJECT_ROOT / "results" / "idi_c"
FIGURE_ROOT = PROJECT_ROOT / "figures" / "idi_c"


# =============================================================================
# Parameters
# =============================================================================

DEFAULT_S1_MAX = 1.0
DEFAULT_S2_MAX = 1.0
DEFAULT_SAMPLE_SIZE = 50
DEFAULT_N_RESAMPLES = 100

DEFAULT_CROP_TMIN = -0.5
DEFAULT_CROP_TMAX = 0.8
DEFAULT_RESAMPLE_HZ = 100
DEFAULT_BASELINE = None

DEFAULT_RANDOM_STATE = 12345


# =============================================================================
# Basic helpers
# =============================================================================

def subject_to_int(subject):
    """Convert 'sub18' or '18' to integer 18."""
    if isinstance(subject, int):
        return subject
    match = re.search(r"(\d+)", str(subject))
    if match is None:
        raise ValueError(f"Cannot parse subject id from: {subject}")
    return int(match.group(1))


def subject_to_name(subject):
    """Convert 18 or '18' to 'sub18'."""
    return f"sub{subject_to_int(subject)}"


def read_data_nu(path):
    """Read and validate the semicolon-separated data_nu.txt file."""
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

    for col in ["id", "session", "block", "trial", "decision"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    df["acc"] = pd.to_numeric(df["acc"], errors="coerce")
    df["s"] = pd.to_numeric(df["s"], errors="coerce")
    return df


def get_subject_behavior_sessions(df_nu, subject):
    """Return sorted behavior session numbers present for one subject."""
    sid = subject_to_int(subject)
    sessions = (
        df_nu.loc[df_nu["id"] == sid, "session"]
        .dropna()
        .astype(int)
        .drop_duplicates()
        .sort_values()
        .tolist()
    )
    if not sessions:
        raise RuntimeError(f"No behavior sessions found for subject {sid}.")
    return sessions


def behavior_sessions_to_eeg_tokens(behavior_sessions):
    """Map behavior session numbers [1,2,...] to filename tokens ['sess1',...]."""
    return [f"sess{int(session)}" for session in behavior_sessions]


# =============================================================================
# Behavior conversion and filtering
# =============================================================================

def data_nu_to_wide_trials(df_nu, subject, behavior_sessions):
    """Convert data_nu long format to one row per behavioral trial.

    Output columns include:
        id, session, id_sess, block, trial,
        acc1, acc2, s1, s2, abs1, abs2, task1, task2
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

    required_wide = ["acc1", "acc2", "s1", "s2"]
    missing = [c for c in required_wide if c not in wide.columns]
    if missing:
        raise RuntimeError(
            f"Wide behavior table missing columns {missing}. "
            "This usually means some decisions are missing."
        )

    for col in ["acc1", "acc2", "s1", "s2"]:
        wide[col] = pd.to_numeric(wide[col], errors="coerce")

    wide["abs1"] = wide["s1"].abs()
    wide["abs2"] = wide["s2"].abs()
    wide = wide.sort_values(["session", "block", "trial"]).reset_index(drop=True)

    bad = wide[["acc1", "acc2", "abs1", "abs2"]].isna().any(axis=1)
    if bad.any():
        n_bad = int(bad.sum())
        print(f"[WARN] Dropping {n_bad} trials with NA acc/s values.")
        wide = wide.loc[~bad].copy().reset_index(drop=True)

    print("[INFO] behavior wide table created")
    print(f"  subject: {sid}")
    print(f"  sessions: {behavior_sessions}")
    print(f"  n_trials: {len(wide)}")
    print("  rows by session:")
    print(wide.groupby("session").size().to_string())
    return wide


def select_difficult_trials(behavior_wide, s1_max=1.0, s2_max=1.0):
    """Keep trials with 0 <= |s1| <= s1_max and 0 <= |s2| <= s2_max.

    Returns
    -------
    eligible : DataFrame
        Filtered behavior table, preserving original row index in column
        ``aligned_trial_index``.
    mask : ndarray of bool
        Boolean mask aligned to the original wide behavior / EEG epoch order.
    """
    mask = (
        behavior_wide["abs1"].between(0.0, float(s1_max), inclusive="both")
        & behavior_wide["abs2"].between(0.0, float(s2_max), inclusive="both")
    ).to_numpy(dtype=bool)

    eligible = behavior_wide.loc[mask].copy()
    eligible.insert(0, "aligned_trial_index", np.flatnonzero(mask))
    eligible = eligible.reset_index(drop=True)
    return eligible, mask


# =============================================================================
# EEG file handling and strict alignment
# =============================================================================

def list_subject_fif_files(subject):
    """Recursively list all FIF files for one subject."""
    subject_name = subject_to_name(subject)
    sub_dir = EEG_ROOT / subject_name
    if not sub_dir.exists():
        raise FileNotFoundError(f"Subject EEG directory not found: {sub_dir}")

    files = sorted(glob.glob(str(sub_dir / "**" / "*.fif"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No .fif files found under: {sub_dir}")
    return files


def filter_files_by_session(files, eeg_sessions):
    """Keep EEG files containing one of the requested sessX tokens."""
    keep = []
    for file_path in files:
        normalized = file_path.lower().replace("-", "_").replace(" ", "_")
        if any(token.lower() in normalized for token in eeg_sessions):
            keep.append(file_path)
    return sorted(keep)


def filter_response1_files(files):
    """Keep clean Response1 epoch FIF files and exclude AR/reject files."""
    out = []
    for file_path in files:
        base = os.path.basename(file_path).lower()
        text = base.replace("-", "_").replace(" ", "_")
        if not text.startswith("clean_epochs"):
            continue
        if "reject_log" in text:
            continue
        if not text.endswith("epo.fif"):
            continue
        if "response1" in text or "response_1" in text:
            out.append(file_path)
    return sorted(out)


def find_response1_epoch_files(subject, eeg_sessions):
    """Find Response1 epoch files for one subject and matched sessions."""
    all_files = list_subject_fif_files(subject)
    session_files = filter_files_by_session(all_files, eeg_sessions)
    response1_files = filter_response1_files(session_files)

    print(f"[INFO] Response1 files: n={len(response1_files)}")
    for file_path in response1_files:
        print(f"  {file_path}")

    if not response1_files:
        raise FileNotFoundError(
            f"No clean Response1 epoch files found for {subject}; sessions={eeg_sessions}."
        )
    return response1_files


def read_concat_epochs(
    files,
    crop_tmin=None,
    crop_tmax=None,
    baseline=None,
    resample_hz=None,
):
    """Read, preprocess and concatenate epoch files in filename order."""
    epochs_list = []
    for file_path in files:
        print(f"[INFO] reading epochs: {file_path}")
        epochs = read_epochs_checked(file_path, preload=True, verbose="ERROR")

        if crop_tmin is not None or crop_tmax is not None:
            epochs.crop(tmin=crop_tmin, tmax=crop_tmax)
        apply_analysis_baseline(epochs, baseline)
        if resample_hz is not None:
            epochs.resample(resample_hz)

        epochs.baseline = None

        epochs_list.append(epochs)

    if len(epochs_list) == 1:
        epochs = epochs_list[0]
    else:
        epochs = mne.concatenate_epochs(epochs_list, verbose="ERROR")

    epochs.baseline = None

    print("[INFO] concatenated Response1 epochs")
    print(f"  n_epochs: {len(epochs)}")
    print(f"  n_channels: {len(epochs.ch_names)}")
    print(f"  time range: [{epochs.times[0]:.3f}, {epochs.times[-1]:.3f}]")
    return epochs


def strict_length_check(label, epochs, behavior):
    """Require exact EEG epoch / behavioral trial count matching."""
    n_epochs = len(epochs)
    n_behavior = len(behavior)
    if n_epochs != n_behavior:
        raise RuntimeError(
            f"[LENGTH ERROR] {label}: EEG epochs and behavior trials do not match.\n"
            f"  EEG epochs: {n_epochs}\n"
            f"  Behavior trials: {n_behavior}\n"
            "Do not continue before checking alignment."
        )
    print(f"[OK] length check passed for {label}: {n_epochs} epochs/trials")


# =============================================================================
# Resampling
# =============================================================================

def generate_unique_resample_indices(
    n_available,
    sample_size=DEFAULT_SAMPLE_SIZE,
    n_resamples=DEFAULT_N_RESAMPLES,
    random_state=DEFAULT_RANDOM_STATE,
):
    """Generate unique random subsets without replacement within each resample.

    Returned indices are relative to the eligible-trial array, not the original
    unfiltered behavior/EEG array.
    """
    n_available = int(n_available)
    sample_size = int(sample_size)
    n_resamples = int(n_resamples)

    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    if n_available < sample_size:
        raise RuntimeError(
            f"Not enough eligible trials: available={n_available}, "
            f"sample_size={sample_size}."
        )

    possible = math.comb(n_available, sample_size)
    if possible < n_resamples:
        raise RuntimeError(
            f"Cannot create {n_resamples} unique resamples of size {sample_size} "
            f"from only {n_available} trials; only {possible} unique subsets exist."
        )

    rng = np.random.default_rng(int(random_state))
    seen = set()
    rows = []
    max_attempts = max(1000, n_resamples * 1000)
    attempts = 0

    while len(rows) < n_resamples:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError(
                f"Could not generate {n_resamples} unique resamples after "
                f"{max_attempts} attempts."
            )
        idx = np.sort(rng.choice(n_available, size=sample_size, replace=False))
        key = tuple(idx.tolist())
        if key in seen:
            continue
        seen.add(key)
        rows.append(idx)

    return np.asarray(rows, dtype=int)


def build_resample_dataset(X_eligible, behavior_eligible, sample_indices):
    """Average EEG and behavior within each sampled 50-trial set."""
    X_eligible = np.asarray(X_eligible, dtype=float)
    sample_indices = np.asarray(sample_indices, dtype=int)

    if X_eligible.ndim != 3:
        raise ValueError(
            f"X_eligible must be 3D (trials, channels, times); got {X_eligible.shape}"
        )
    if len(X_eligible) != len(behavior_eligible):
        raise RuntimeError(
            f"Eligible EEG/behavior length mismatch: {len(X_eligible)} vs "
            f"{len(behavior_eligible)}"
        )
    if sample_indices.ndim != 2:
        raise ValueError("sample_indices must be a 2D array")

    acc1 = behavior_eligible["acc1"].to_numpy(dtype=float)
    acc2 = behavior_eligible["acc2"].to_numpy(dtype=float)

    X_resampled = X_eligible[sample_indices].mean(axis=1)
    mean_acc1 = acc1[sample_indices].mean(axis=1)
    mean_acc2 = acc2[sample_indices].mean(axis=1)
    c = mean_acc2 - mean_acc1

    return {
        "X_resampled": X_resampled,
        "mean_acc1": mean_acc1,
        "mean_acc2": mean_acc2,
        "c": c,
    }


def make_resample_summary(behavior_eligible, sample_indices, dataset):
    """Create a CSV-friendly table describing each resample."""
    aligned_indices = behavior_eligible["aligned_trial_index"].to_numpy(dtype=int)
    rows = []
    for resample_id, relative_idx in enumerate(sample_indices, start=1):
        original_idx = aligned_indices[relative_idx]
        rows.append(
            {
                "resample_id": resample_id,
                "mean_acc1": float(dataset["mean_acc1"][resample_id - 1]),
                "mean_acc2": float(dataset["mean_acc2"][resample_id - 1]),
                "c": float(dataset["c"][resample_id - 1]),
                "n_trials": int(len(relative_idx)),
                "eligible_relative_indices": ",".join(map(str, relative_idx.tolist())),
                "aligned_trial_indices": ",".join(map(str, original_idx.tolist())),
            }
        )
    return pd.DataFrame(rows)



# =============================================================================
# Resampled-mean subject-level estimation
# =============================================================================

def compute_resampled_mean_estimates(dataset):
    """Average repeated resamples into ONE resampled-mean estimate for one subject."""
    X_resampled = np.asarray(dataset["X_resampled"], dtype=float)
    mean_acc1 = np.asarray(dataset["mean_acc1"], dtype=float)
    mean_acc2 = np.asarray(dataset["mean_acc2"], dtype=float)
    c = np.asarray(dataset["c"], dtype=float)

    if X_resampled.ndim != 3:
        raise ValueError(
            f"X_resampled must be 3D (resamples, channels, times); got {X_resampled.shape}"
        )
    n_resamples = X_resampled.shape[0]
    if n_resamples < 1:
        raise RuntimeError("No resamples available for resampled-mean estimation")
    if not (len(mean_acc1) == len(mean_acc2) == len(c) == n_resamples):
        raise RuntimeError("Resample EEG and behavior arrays have inconsistent lengths")

    resampled_mean_erp = X_resampled.mean(axis=0)
    if n_resamples > 1:
        erp_sd_across_resamples = X_resampled.std(axis=0, ddof=1)
        erp_sem_across_resamples = erp_sd_across_resamples / np.sqrt(n_resamples)
        c_sd = float(c.std(ddof=1))
        c_sem = c_sd / np.sqrt(n_resamples)
    else:
        erp_sd_across_resamples = np.zeros_like(resampled_mean_erp)
        erp_sem_across_resamples = np.zeros_like(resampled_mean_erp)
        c_sd = 0.0
        c_sem = 0.0

    resampled_mean_acc1 = float(mean_acc1.mean())
    resampled_mean_acc2 = float(mean_acc2.mean())
    resampled_mean_c = float(c.mean())
    resampled_mean_c_from_acc = resampled_mean_acc2 - resampled_mean_acc1

    if not np.isclose(resampled_mean_c, resampled_mean_c_from_acc, atol=1e-12, rtol=1e-12):
        raise RuntimeError(
            "Internal c inconsistency: mean(c) != mean(mean_acc2)-mean(mean_acc1)"
        )

    c_percentile_2_5, c_percentile_97_5 = np.percentile(c, [2.5, 97.5])

    return {
        "resampled_mean_erp": resampled_mean_erp,
        "erp_sd_across_resamples": erp_sd_across_resamples,
        "erp_sem_across_resamples": erp_sem_across_resamples,
        "resampled_mean_acc1": resampled_mean_acc1,
        "resampled_mean_acc2": resampled_mean_acc2,
        "resampled_mean_c": resampled_mean_c,
        "c_sd_across_resamples": c_sd,
        "c_sem_across_resamples": c_sem,
        "c_percentile_2_5": float(c_percentile_2_5),
        "c_percentile_97_5": float(c_percentile_97_5),
    }


def compute_sampling_counts(n_available, sample_indices):
    """Count how often each eligible real trial was selected across resamples."""
    sample_indices = np.asarray(sample_indices, dtype=int)
    if sample_indices.ndim != 2:
        raise ValueError("sample_indices must be a 2D array")
    if n_available <= 0:
        raise ValueError("n_available must be positive")
    flat = sample_indices.ravel()
    if flat.size and (flat.min() < 0 or flat.max() >= n_available):
        raise ValueError("sample_indices contain out-of-range trial indices")
    return np.bincount(flat, minlength=int(n_available)).astype(int)



def make_sampling_count_table(behavior_eligible, sample_indices):
    """Attach sampling frequency to every eligible real trial."""
    counts = compute_sampling_counts(len(behavior_eligible), sample_indices)
    out = behavior_eligible.copy()
    out["sampling_count"] = counts
    out["sampling_rate"] = counts / float(sample_indices.shape[0])
    return out


def plot_c_resamples(c, resampled_mean_c, save_path, subject_name):
    """Plot the resample-level c distribution and its resampled-mean subject estimate."""
    c = np.asarray(c, dtype=float)
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    ax.hist(c, bins=15, alpha=0.75)
    ax.axvline(0.0, linestyle="--", linewidth=1, color="black", label="c = 0")
    ax.axvline(resampled_mean_c, linewidth=2, color="black", label=f"resampled mean c = {resampled_mean_c:+.3f}")
    ax.set_xlabel("c = mean(acc2) - mean(acc1)")
    ax.set_ylabel("Number of resamples")
    ax.set_title(f"{subject_name}: c stability across resamples")
    ax.grid(True, alpha=0.2)
    ax.legend()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"[OK] saved figure: {save_path}")


def plot_resampled_mean_erp(resampled_mean_erp, times, ch_names, save_path, subject_name, resampled_mean_c):
    """Plot all channel-wise resampled-mean Response1 ERP traces plus their channel mean."""
    resampled_mean_erp = np.asarray(resampled_mean_erp, dtype=float)
    times = np.asarray(times, dtype=float)
    if resampled_mean_erp.ndim != 2 or resampled_mean_erp.shape[1] != len(times):
        raise RuntimeError("resampled_mean_erp/times shape mismatch")

    erp_uv = resampled_mean_erp * 1e6
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    for row in erp_uv:
        ax.plot(times, row, linewidth=0.6, alpha=0.25)
    ax.plot(times, erp_uv.mean(axis=0), linewidth=2.0, color="black", label="channel mean")
    ax.axvline(0.0, linestyle="--", linewidth=1, color="black")
    ax.axhline(0.0, linestyle="--", linewidth=1, color="black", alpha=0.6)
    ax.set_xlabel("Time relative to Response1 (s)")
    ax.set_ylabel("Amplitude (uV)")
    ax.set_title(f"{subject_name}: resampled-mean Response1 ERP, c={resampled_mean_c:+.3f}")
    ax.grid(True, alpha=0.2)
    ax.legend()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"[OK] saved figure: {save_path}")


def plot_sampling_counts(counts, save_path, subject_name):
    """Diagnostic plot: number of times each real eligible trial was sampled."""
    counts = np.asarray(counts, dtype=int)
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.plot(np.arange(len(counts)), counts, marker="o", markersize=2.5, linewidth=1)
    ax.axhline(counts.mean(), linestyle="--", linewidth=1, color="black", label=f"mean={counts.mean():.1f}")
    ax.set_xlabel("Eligible trial index")
    ax.set_ylabel("Times selected")
    ax.set_title(f"{subject_name}: trial inclusion across resamples")
    ax.grid(True, alpha=0.2)
    ax.legend()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"[OK] saved figure: {save_path}")


def save_npz(result_path, dataset, resampled_mean, sample_indices, metadata):
    """Save resamples, one resampled-mean subject-level estimate, and metadata."""
    save_dict = {
        "times": np.asarray(metadata["times"], dtype=float),
        "X_resampled": dataset["X_resampled"],
        "mean_acc1": dataset["mean_acc1"],
        "mean_acc2": dataset["mean_acc2"],
        "c": dataset["c"],
        "resampled_mean_erp": resampled_mean["resampled_mean_erp"],
        "erp_sd_across_resamples": resampled_mean["erp_sd_across_resamples"],
        "erp_sem_across_resamples": resampled_mean["erp_sem_across_resamples"],
        "resampled_mean_acc1": np.array(resampled_mean["resampled_mean_acc1"]),
        "resampled_mean_acc2": np.array(resampled_mean["resampled_mean_acc2"]),
        "resampled_mean_c": np.array(resampled_mean["resampled_mean_c"]),
        "c_sd_across_resamples": np.array(resampled_mean["c_sd_across_resamples"]),
        "c_sem_across_resamples": np.array(resampled_mean["c_sem_across_resamples"]),
        "c_percentile_2_5": np.array(resampled_mean["c_percentile_2_5"]),
        "c_percentile_97_5": np.array(resampled_mean["c_percentile_97_5"]),
        "sample_indices_eligible": sample_indices,
    }
    for key, value in metadata.items():
        if key == "times":
            continue
        save_dict[key] = np.array(value)

    result_path = Path(result_path)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(result_path, **save_dict)
    print(f"[OK] saved results: {result_path}")


def build_subject_summary(
    subject_name,
    n_aligned_trials,
    n_eligible_trials,
    sample_size,
    n_resamples,
    resampled_mean,
):
    """Build a one-row subject summary containing only resampling-based estimates."""
    return pd.DataFrame([
        {
            "subject": subject_name,
            "n_aligned_trials": int(n_aligned_trials),
            "n_eligible_trials": int(n_eligible_trials),
            "sample_size": int(sample_size),
            "n_resamples": int(n_resamples),
            "resampled_mean_acc1": float(resampled_mean["resampled_mean_acc1"]),
            "resampled_mean_acc2": float(resampled_mean["resampled_mean_acc2"]),
            "resampled_mean_c": float(resampled_mean["resampled_mean_c"]),
            "c_sd_across_resamples": float(resampled_mean["c_sd_across_resamples"]),
            "c_sem_across_resamples_descriptive": float(resampled_mean["c_sem_across_resamples"]),
            "c_percentile_2_5": float(resampled_mean["c_percentile_2_5"]),
            "c_percentile_97_5": float(resampled_mean["c_percentile_97_5"]),
        }
    ])


# =============================================================================
# Main single-subject pipeline
# =============================================================================

def run_subject(args):
    subject_name = subject_to_name(args.subject)
    subject_id = subject_to_int(args.subject)

    result_dir = RESULT_ROOT / subject_name
    figure_dir = FIGURE_ROOT / subject_name
    result_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    result_path = result_dir / f"{subject_name}_idi_c.npz"
    summary_path = result_dir / f"{subject_name}_idi_c_resample_summary.csv"
    eligible_path = result_dir / f"{subject_name}_idi_c_eligible_trials.csv"
    subject_summary_path = result_dir / f"{subject_name}_idi_c_subject_summary.csv"
    sampling_counts_path = result_dir / f"{subject_name}_idi_c_sampling_counts.csv"

    if args.skip_existing and result_path.exists():
        print(f"[SKIP] existing result: {result_path}")
        return

    print("=" * 80)
    print("[START] resampled-mean Response1 ERP + c estimation")
    print(f"subject: {subject_name}")
    print(f"behavior: {args.behavior_path}")
    print(f"EEG root: {EEG_ROOT}")
    print(f"difficulty filter: |s1| <= {args.s1_max}, |s2| <= {args.s2_max}")
    print(f"sample size: {args.sample_size}")
    print(f"n resamples: {args.n_resamples}")
    print("c = mean(acc2) - mean(acc1)")
    print("100 resamples are averaged into one subject-level ERP and c; they are not independent decoding samples")
    print("=" * 80)

    df_nu = read_data_nu(args.behavior_path)
    behavior_sessions = get_subject_behavior_sessions(df_nu, subject_id)
    eeg_sessions = behavior_sessions_to_eeg_tokens(behavior_sessions)

    print(f"[INFO] behavior sessions: {behavior_sessions}")
    print(f"[INFO] EEG session tokens: {eeg_sessions}")

    behavior_wide = data_nu_to_wide_trials(
        df_nu=df_nu,
        subject=subject_id,
        behavior_sessions=behavior_sessions,
    )

    response1_files = find_response1_epoch_files(
        subject=subject_name,
        eeg_sessions=eeg_sessions,
    )
    response1_epochs = read_concat_epochs(
        response1_files,
        crop_tmin=args.crop_tmin,
        crop_tmax=args.crop_tmax,
        baseline=DEFAULT_BASELINE,
        resample_hz=args.resample_hz,
    )

    strict_length_check("Response1 vs behavior", response1_epochs, behavior_wide)

    X_all = response1_epochs.get_data()
    times = response1_epochs.times.copy()

    behavior_eligible, eligible_mask = select_difficult_trials(
        behavior_wide,
        s1_max=args.s1_max,
        s2_max=args.s2_max,
    )
    X_eligible = X_all[eligible_mask]

    if len(X_eligible) != len(behavior_eligible):
        raise RuntimeError(
            f"Eligible EEG/behavior mismatch: {len(X_eligible)} vs {len(behavior_eligible)}"
        )

    print("[INFO] absolute-difficulty filter")
    print(f"  all aligned trials: {len(behavior_wide)}")
    print(f"  eligible trials: {len(behavior_eligible)}")
    print(f"  removed trials: {len(behavior_wide) - len(behavior_eligible)}")

    if len(behavior_eligible) < args.sample_size:
        raise RuntimeError(
            f"{subject_name} has only {len(behavior_eligible)} eligible trials, "
            f"fewer than sample_size={args.sample_size}."
        )

    sample_indices = generate_unique_resample_indices(
        n_available=len(behavior_eligible),
        sample_size=args.sample_size,
        n_resamples=args.n_resamples,
        random_state=args.random_state,
    )
    dataset = build_resample_dataset(
        X_eligible=X_eligible,
        behavior_eligible=behavior_eligible,
        sample_indices=sample_indices,
    )
    resampled_mean = compute_resampled_mean_estimates(dataset)

    resample_summary = make_resample_summary(
        behavior_eligible=behavior_eligible,
        sample_indices=sample_indices,
        dataset=dataset,
    )
    resample_summary.to_csv(summary_path, index=False)
    print(f"[OK] saved resample summary: {summary_path}")

    sampling_table = make_sampling_count_table(behavior_eligible, sample_indices)
    sampling_table.to_csv(sampling_counts_path, index=False)
    sampling_table.drop(columns=["sampling_count", "sampling_rate"]).to_csv(
        eligible_path, index=False
    )
    print(f"[OK] saved eligible trials: {eligible_path}")
    print(f"[OK] saved sampling counts: {sampling_counts_path}")

    subject_summary = build_subject_summary(
        subject_name=subject_name,
        n_aligned_trials=len(behavior_wide),
        n_eligible_trials=len(behavior_eligible),
        sample_size=args.sample_size,
        n_resamples=args.n_resamples,
        resampled_mean=resampled_mean,
    )
    subject_summary.to_csv(subject_summary_path, index=False)
    print(f"[OK] saved subject summary: {subject_summary_path}")

    aligned_trial_indices = behavior_eligible["aligned_trial_index"].to_numpy(dtype=int)
    sample_indices_aligned = aligned_trial_indices[sample_indices]
    counts = compute_sampling_counts(len(behavior_eligible), sample_indices)

    metadata = {
        "subject": subject_name,
        "subject_id": subject_id,
        "behavior_sessions": np.asarray(behavior_sessions, dtype=int),
        "eeg_sessions": np.asarray(eeg_sessions),
        "n_behavior_trials_all": len(behavior_wide),
        "n_eligible_trials": len(behavior_eligible),
        "s1_max": args.s1_max,
        "s2_max": args.s2_max,
        "sample_size": args.sample_size,
        "n_resamples": args.n_resamples,
        "crop_tmin": args.crop_tmin,
        "crop_tmax": args.crop_tmax,
        "resample_hz": -1 if args.resample_hz is None else args.resample_hz,
        "random_state": args.random_state,
        "c_definition": "mean_acc2_minus_mean_acc1",
        "resample_role": "average_across_resamples_not_independent_samples",
        "sample_indices_aligned": sample_indices_aligned,
        "sampling_counts": counts,
        "ch_names": np.asarray(response1_epochs.ch_names),
        "times": times,
    }
    save_npz(
        result_path=result_path,
        dataset=dataset,
        resampled_mean=resampled_mean,
        sample_indices=sample_indices,
        metadata=metadata,
    )

    plot_c_resamples(
        dataset["c"],
        resampled_mean["resampled_mean_c"],
        figure_dir / f"{subject_name}_idi_c_resampled_c.png",
        subject_name,
    )
    plot_resampled_mean_erp(
        resampled_mean["resampled_mean_erp"],
        times,
        response1_epochs.ch_names,
        figure_dir / f"{subject_name}_resampled_mean_response1_erp.png",
        subject_name,
        resampled_mean["resampled_mean_c"],
    )
    plot_sampling_counts(
        counts,
        figure_dir / f"{subject_name}_idi_c_sampling_counts.png",
        subject_name,
    )

    print("[INFO] resampled-mean subject-level estimates")
    print(f"  resampled mean(acc1): {resampled_mean['resampled_mean_acc1']:.4f}")
    print(f"  resampled mean(acc2): {resampled_mean['resampled_mean_acc2']:.4f}")
    print(f"  resampled mean c = acc2-acc1: {resampled_mean['resampled_mean_c']:+.4f}")
    print(f"  SD(c across resamples): {resampled_mean['c_sd_across_resamples']:.4f}")
    print(
        "  resample percentile interval: "
        f"[{resampled_mean['c_percentile_2_5']:+.4f}, {resampled_mean['c_percentile_97_5']:+.4f}]"
    )
    print(
        "  trial sampling count range: "
        f"[{counts.min()}, {counts.max()}], mean={counts.mean():.2f}"
    )
    print("=" * 80)
    print("[DONE] resampled-mean Response1 ERP + c estimation")
    print(f"subject: {subject_name}")
    print(f"eligible trials: {len(behavior_eligible)}")
    print(f"resamples: {args.n_resamples} x {args.sample_size} trials")
    print(f"result: {result_path}")
    print("=" * 80)


# =============================================================================
# CLI
# =============================================================================

def build_arg_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Estimate one resampled_mean subject-level Response1 ERP and c using repeated "
            "50-trial subsampling of trials with |s1|<=1 and |s2|<=1."
        )
    )
    parser.add_argument("--subject", required=True, help="e.g. sub18 or 18")
    parser.add_argument("--behavior-path", default=str(BEHAVIOR_PATH))
    parser.add_argument("--s1-max", type=float, default=DEFAULT_S1_MAX)
    parser.add_argument("--s2-max", type=float, default=DEFAULT_S2_MAX)
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--n-resamples", type=int, default=DEFAULT_N_RESAMPLES)
    parser.add_argument("--crop-tmin", type=float, default=DEFAULT_CROP_TMIN)
    parser.add_argument("--crop-tmax", type=float, default=DEFAULT_CROP_TMAX)
    parser.add_argument(
        "--resample-hz",
        type=float,
        default=DEFAULT_RESAMPLE_HZ,
        help="EEG resampling frequency; <=0 disables EEG resampling.",
    )
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--skip-existing", action="store_true")
    return parser


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    args = build_arg_parser().parse_args()

    if args.resample_hz is not None and args.resample_hz <= 0:
        args.resample_hz = None
    if args.sample_size <= 0:
        raise ValueError("--sample-size must be positive")
    if args.n_resamples <= 0:
        raise ValueError("--n-resamples must be positive")
    if args.s1_max < 0 or args.s2_max < 0:
        raise ValueError("--s1-max and --s2-max must be non-negative")

    run_subject(args)


if __name__ == "__main__":
    main()
