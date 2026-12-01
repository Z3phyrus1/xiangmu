# -*- coding: utf-8 -*-
"""R1 ERP/c in all 25 joint absolute-difficulty combinations.

R-style bins: (0,.5], (.5,1], (1,1.5], (1.5,2], (2,20], with
both |s|<2.5 by default. Match surviving EEG to original behavioral
session/trial_id before averaging. Missing EEG subjects/sessions are skipped.
Each subject/bin contributes one resampled-mean ERP and c=mean(acc2)-mean(acc1).
Run 33.0/34.0 for pooled-bin regression with subject-grouped outer/inner CV.
Historical overall-estimate helpers below are retained for source compatibility;
the CLI writes only *_idi_c_bins_nondiscrete.npz, not old overall archives.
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
EEG_ROOT = DATA_ROOT / "clean_nondiscrete"
BEHAVIOR_PATH = DATA_ROOT / "behavior_for_behavior" / "data_nu.txt"

RESULT_ROOT = PROJECT_ROOT / "results" / "idi_c_nondiscrete"
FIGURE_ROOT = PROJECT_ROOT / "figures" / "idi_c_nondiscrete"


# =============================================================================
# Parameters
# =============================================================================

DEFAULT_S1_MAX = 1.0
DEFAULT_S2_MAX = 1.0
DEFAULT_SAMPLE_SIZE = 20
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
    if df.duplicated(key_cols + ["decision"]).any():
        raise RuntimeError("Duplicate behavior trial/decision keys; cannot align EEG")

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

    wide["_behavior_trial_id"] = wide.groupby("session", sort=False).cumcount()
    wide["_behavior_n_trials"] = wide.groupby("session")["trial"].transform("size")

    bad = ~np.isfinite(wide[["acc1", "acc2", "abs1", "abs2"]].to_numpy(dtype=float)).all(axis=1)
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



# =============================================================================
# CLI
# =============================================================================

BIN_EDGES = np.array([0., .5, 1., 1.5, 2., 20.])
BIN_SCHEMA = "idi-c-joint-bins-v1"
CATEGORY = "nondiscrete"


class MissingEEG(RuntimeError):
    """No usable EEG remains for a requested subject."""


def load_aligned_response1(subject, behavior, crop_tmin=None, crop_tmax=None, resample_hz=None):
    """Match retained R1 epochs to original within-session behavioral positions."""
    try:
        files = filter_response1_files(list_subject_fif_files(subject))
    except FileNotFoundError as error:
        raise MissingEEG(str(error)) from error
    blocks, tables, missing = [], [], []
    n_eeg_without_behavior = 0
    for session, frame in behavior.groupby("session", sort=True):
        session = int(session)
        pattern = re.compile(r"(?:^|[_-])sess" + str(session) + r"(?:[_\.\-]|$)", re.I)
        candidates = [file for file in files if pattern.search(Path(file).name)]
        if not candidates:
            missing.append(session)
            print("[SKIP] %s sess%d: no matching R1 EEG" % (subject, session), flush=True)
            continue
        if len(candidates) != 1:
            raise RuntimeError("sess%d: ambiguous R1 EEG files: %s" % (session, candidates))
        epochs = read_concat_epochs(candidates, crop_tmin=crop_tmin, crop_tmax=crop_tmax,
                                    baseline=DEFAULT_BASELINE, resample_hz=resample_hz)
        md = epochs.metadata
        if md is None or not {"trial_id", "trial_key", "n_trials"}.issubset(md):
            raise RuntimeError("Missing original trial_id/trial_key/n_trials metadata")
        ids = pd.to_numeric(md["trial_id"], errors="coerce").to_numpy(dtype=float)
        if (not np.isfinite(ids).all() or not np.equal(ids, np.floor(ids)).all()
                or np.any(ids < 0) or len(np.unique(ids)) != len(ids)):
            raise RuntimeError("Invalid or duplicate EEG trial_id")
        ids = ids.astype(int)
        expected = frame["_behavior_n_trials"].unique()
        if len(expected) != 1 or not pd.to_numeric(md["n_trials"], errors="coerce").eq(expected[0]).all():
            raise RuntimeError("sess%d: original behavior/EEG trial counts disagree; unsafe positional alignment" % session)
        if len(ids) and ids.max() >= expected[0]:
            raise RuntimeError("EEG trial_id outside original behavior range")
        if "session" in md and not pd.to_numeric(md["session"], errors="coerce").eq(session).all():
            raise RuntimeError("EEG session metadata disagrees with filename")
        if "subject" in md and not md["subject"].astype(str).eq(subject_to_name(subject)).all():
            raise RuntimeError("EEG subject metadata disagrees with requested subject")
        if frame["_behavior_trial_id"].duplicated().any():
            raise RuntimeError("Duplicate original behavior trial_id")
        positions = pd.Index(frame["_behavior_trial_id"]).get_indexer(ids)
        keep = positions >= 0
        n_eeg_without_behavior += int((~keep).sum())
        if not keep.any():
            continue
        selected = frame.iloc[positions[keep]].copy().reset_index(drop=True)
        selected["_epoch_trial_id"] = ids[keep]
        selected["_epoch_trial_key"] = md.loc[keep, "trial_key"].astype(str).to_numpy()
        tables.append(selected)
        blocks.append(epochs[np.flatnonzero(keep)])
    if not blocks:
        raise MissingEEG("No EEG trials matched valid behavior for " + subject_to_name(subject))
    epochs = blocks[0] if len(blocks) == 1 else mne.concatenate_epochs(blocks, verbose="ERROR")
    aligned = pd.concat(tables, ignore_index=True)
    if aligned["_epoch_trial_key"].duplicated().any():
        raise RuntimeError("Duplicate matched trial_key across EEG sessions")
    audit = dict(n_behavior_without_eeg=int(len(behavior)-len(aligned)),
                 n_eeg_without_behavior=n_eeg_without_behavior, missing_sessions=missing,
                 n_matched_trials=len(aligned))
    print("[ALIGN] " + str(audit), flush=True)
    return epochs, aligned, audit


def absolute_difficulty_bins(values, edges=BIN_EDGES, max_difficulty=2.5):
    """R cut(right=TRUE, include.lowest=FALSE), with the plot's <2.5 filter."""
    values, edges = np.asarray(values, dtype=float), np.asarray(edges, dtype=float)
    if edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError("Bin edges must be finite and strictly increasing")
    out = np.searchsorted(edges[1:], values, side="left").astype(int)
    valid = np.isfinite(values) & (values > edges[0]) & (values <= edges[-1]) & (values < max_difficulty)
    return np.where(valid, out, -1)


def build_joint_bin_dataset(X, behavior, sample_size=DEFAULT_SAMPLE_SIZE,
                            n_resamples=DEFAULT_N_RESAMPLES, random_state=DEFAULT_RANDOM_STATE,
                            edges=BIN_EDGES, max_difficulty=2.5):
    """One averaged ERP/c per subject and difficulty pair; resamples are not rows."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 3 or len(X) != len(behavior) or not np.isfinite(X).all():
        raise ValueError("Finite EEG must have shape trials x channels x times and match behavior")
    if sample_size < 0 or n_resamples < 1:
        raise ValueError("sample_size must be nonnegative; n_resamples must be positive")
    a = absolute_difficulty_bins(behavior["abs1"], edges, max_difficulty)
    b = absolute_difficulty_bins(behavior["abs2"], edges, max_difficulty)
    acc1, acc2 = behavior["acc1"].to_numpy(float), behavior["acc2"].to_numpy(float)
    if not np.isin(acc1, [0,1]).all() or not np.isin(acc2, [0,1]).all():
        raise ValueError("Accuracy labels must be finite binary 0/1")
    pairs = np.array([(i,j) for i in range(len(edges)-1) for j in range(len(edges)-1)])
    count = len(pairs)
    erp = np.full((count,)+X.shape[1:], np.nan)
    c = np.full(count, np.nan); n = np.zeros(count, int); valid = np.zeros(count, bool)
    actual_sample_size = np.zeros(count, int)
    c_resamples = np.full((count,n_resamples), np.nan)
    draw_width = sample_size if sample_size else max(1,len(X))
    indices = np.full((count,n_resamples,draw_width), -1, dtype=int)
    means = np.full((count,2), np.nan)
    rng = np.random.default_rng(int(random_state))
    for k,(left,right) in enumerate(pairs):
        eligible = np.flatnonzero((a == left) & (b == right)); n[k] = len(eligible)
        if len(eligible) == 0:
            continue
        valid[k] = True
        draw_n = min(sample_size, len(eligible)) if sample_size else len(eligible)
        actual_sample_size[k] = draw_n
        # Repeated subsets may coincide, including when exactly draw_n trials exist.
        draws = np.array([rng.choice(eligible, size=draw_n, replace=False) for _ in range(n_resamples)])
        indices[k,:,:draw_n] = draws
        weights = np.bincount(draws.ravel(), minlength=len(X)).astype(float) / draws.size
        erp[k] = np.tensordot(weights, X, axes=(0,0))
        c_resamples[k] = acc2[draws].mean(axis=1) - acc1[draws].mean(axis=1)
        c[k] = c_resamples[k].mean()
        means[k] = [np.dot(weights,behavior["abs1"]), np.dot(weights,behavior["abs2"])]
    return dict(bin_pairs=pairs, valid_bins=valid, n_trials_per_bin=n,
                resampled_mean_erp=erp, resampled_mean_c=c, c_resamples=c_resamples,
                sample_indices=indices, actual_sample_size=actual_sample_size, mean_absolute_difficulty=means,
                n_unbinned_trials=int(((a < 0) | (b < 0)).sum()))


def save_joint_bin_plots(dataset, times, directory, subject):
    matrix = dataset["resampled_mean_c"].reshape(5,5)
    fig, ax = plt.subplots(figsize=(6,5))
    cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("#d9d9d9")
    image = ax.imshow(np.ma.masked_invalid(matrix), origin="lower", cmap=cmap, vmin=-1, vmax=1)
    for row, col in np.argwhere(~np.isfinite(matrix)):
        ax.text(col, row, "NA", ha="center", va="center", fontsize=9)
    ax.set_xticks(range(5)); ax.set_xticklabels([1,2,3,4,5])
    ax.set_yticks(range(5)); ax.set_yticklabels([1,2,3,4,5])
    ax.set_xlabel("Task 2 absolute difficulty bin (1-5)")
    ax.set_ylabel("Task 1 absolute difficulty bin (1-5)")
    ax.set_title(subject + ": c = mean(acc2) - mean(acc1)")
    fig.colorbar(image, ax=ax); fig.tight_layout()
    fig.savefig(directory / (subject + "_idi_c_joint_bins_" + CATEGORY + ".png"), dpi=180)
    plt.close(fig)


def run_subject(args):
    subject = subject_to_name(args.subject)
    directory, figures = RESULT_ROOT / subject, FIGURE_ROOT / subject
    directory.mkdir(parents=True, exist_ok=True); figures.mkdir(parents=True, exist_ok=True)
    path = directory / (subject + "_idi_c_bins_" + CATEGORY + ".npz")
    status_path = directory / (subject + "_idi_c_run_status_" + CATEGORY + ".csv")
    pd.DataFrame([dict(subject=subject,status="pending",reason="Analysis started")]).to_csv(status_path,index=False)
    def skip(reason):
        result = dict(subject=subject, status="skipped", reason=str(reason))
        np.savez_compressed(path, schema=BIN_SCHEMA, category=CATEGORY, **result)
        pd.DataFrame([result]).to_csv(status_path,index=False)
        print("[SKIP] " + subject + ": " + str(reason), flush=True)
        return result
    # Check input availability even with --skip-existing, so absent EEG is audited.
    frame = read_data_nu(args.behavior_path)
    if not frame["id"].eq(subject_to_int(subject)).any():
        return skip("No behavior for requested EEG subject")
    sessions = get_subject_behavior_sessions(frame, subject)
    behavior = data_nu_to_wide_trials(frame, subject, sessions)
    try:
        epochs, behavior, audit = load_aligned_response1(subject, behavior,
            crop_tmin=args.crop_tmin, crop_tmax=args.crop_tmax, resample_hz=args.resample_hz)
    except MissingEEG as error:
        return skip(error)
    dataset = build_joint_bin_dataset(epochs.get_data(), behavior, args.sample_size,
        args.n_resamples, args.random_state, max_difficulty=args.max_difficulty)
    if not dataset["valid_bins"].any():
        return skip("No matched EEG trial falls in any requested difficulty combination")
    behavior.to_csv(directory / (subject + "_idi_c_matched_trials_" + CATEGORY + ".csv"),index=False)
    summaries = pd.DataFrame(dict(bin1=dataset["bin_pairs"][:,0], bin2=dataset["bin_pairs"][:,1],
        n_trials=dataset["n_trials_per_bin"], actual_sample_size=dataset["actual_sample_size"],
        valid=dataset["valid_bins"], status=np.where(dataset["valid_bins"],"done","missing_no_trials"),
        c=dataset["resampled_mean_c"]))
    summaries.to_csv(directory / (subject + "_idi_c_bin_summary_" + CATEGORY + ".csv"),index=False)
    payload = dict(dataset, schema=BIN_SCHEMA, category=CATEGORY, status="done", subject=subject,
        times=epochs.times, ch_names=np.array(epochs.ch_names), bin_edges=BIN_EDGES,
        max_difficulty=args.max_difficulty, sample_size=args.sample_size, n_resamples=args.n_resamples,
        draw_policy="min_requested_available_without_replacement",
        random_state=args.random_state, n_eligible_trials=len(behavior),
        trial_keys=behavior["_epoch_trial_key"].to_numpy(str),
        matched_session=behavior["session"].to_numpy(int),
        matched_trial_id=behavior["_epoch_trial_id"].to_numpy(int),
        n_behavior_without_eeg=audit["n_behavior_without_eeg"], n_eeg_without_behavior=audit["n_eeg_without_behavior"],
        missing_sessions=np.array(audit["missing_sessions"],int),
        baseline=np.array([],float), baseline_applied=False,
        crop=np.array([args.crop_tmin,args.crop_tmax]), sfreq=float(epochs.info["sfreq"]),
        c_definition="mean_acc2_minus_mean_acc1", resample_role="one_sample_per_subject_and_bin")
    np.savez_compressed(path, **payload)
    save_joint_bin_plots(dataset, epochs.times, figures, subject)
    result = dict(subject=subject,status="done",reason="",n_valid_bins=int(dataset["valid_bins"].sum()),
                  n_matched_trials=len(behavior),file=str(path))
    pd.DataFrame([result]).to_csv(status_path,index=False)
    print("[DONE] " + str(result),flush=True)
    return result


def build_arg_parser():
    parser = argparse.ArgumentParser(description="25 joint difficulty bins: matched R1 ERP and c per subject")
    parser.add_argument("--subject", required=True, help="sub18, 18, or auto for all behavior subjects")
    parser.add_argument("--behavior-path", default=str(BEHAVIOR_PATH))
    parser.add_argument("--sample-size",type=int,default=DEFAULT_SAMPLE_SIZE,help="0 uses all matched trials per bin")
    parser.add_argument("--n-resamples",type=int,default=DEFAULT_N_RESAMPLES)
    parser.add_argument("--max-difficulty",type=float,default=2.5,help="Both absolute difficulties must be strictly below this")
    parser.add_argument("--crop-tmin",type=float,default=DEFAULT_CROP_TMIN)
    parser.add_argument("--crop-tmax",type=float,default=DEFAULT_CROP_TMAX)
    parser.add_argument("--resample-hz",type=float,default=DEFAULT_RESAMPLE_HZ)
    parser.add_argument("--random-state",type=int,default=DEFAULT_RANDOM_STATE)
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    if args.sample_size < 0 or args.n_resamples < 1:
        raise ValueError("Invalid sample size or resampling count")
    if not np.isfinite(args.max_difficulty) or args.max_difficulty <= 0 or args.max_difficulty > BIN_EDGES[-1]:
        raise ValueError("Invalid maximum absolute difficulty")
    if args.resample_hz <= 0:
        args.resample_hz = None
    subjects = (sorted(read_data_nu(args.behavior_path)["id"].dropna().unique())
                if args.subject == "auto" else [args.subject])
    records = []
    for subject in subjects:
        item = argparse.Namespace(**vars(args)); item.subject = subject
        try:
            records.append(run_subject(item))
        except Exception as error:
            print("[ERROR] %s: %r" % (subject,error),flush=True)
            record = dict(subject=subject_to_name(subject),status="error",reason=repr(error))
            records.append(record)
            directory=RESULT_ROOT / record["subject"]; directory.mkdir(parents=True,exist_ok=True)
            pd.DataFrame([record]).to_csv(directory/(record["subject"]+"_idi_c_run_status_"+CATEGORY+".csv"),index=False)
    RESULT_ROOT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(records).to_csv(RESULT_ROOT/("idi_c_batch_status_"+CATEGORY+".csv"),index=False)
    return int(any(record["status"] == "error" for record in records))


if __name__ == "__main__":
    raise SystemExit(main())
