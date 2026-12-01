# -*- coding: utf-8 -*-
"""
Created on Mon Jun 29 15:04:24 2026

@author: WANGLIANGFU

server_single_subject_erp_2x2_difficulty_confidence.py

Single-subject ERP / averaged EEG for 2 x 2 design:

Factor A: difficulty
    easy = 0
    hard = 1

Factor B: confidence
    low  = 0
    high = 1

Four cells:
    easy_low
    easy_high
    hard_low
    hard_high

This script uses labels already saved in:
    ../../../results/decoding_confidence_by_difficulty/{subject}/{subject}_confidence_by_difficulty_scores.npz

It reads EEG epochs:
    Task1Resp: clean_epochs_response1_ICA_*_sess*-epo.fif
    Task2Stim: clean_epochs_task2_ICA_*_sess*-epo.fif

Outputs:
    ../../../results/erp_2x2_difficulty_confidence/{subject}/{subject}_erp_2x2_difficulty_confidence.npz
    ../../../figures/erp_2x2_difficulty_confidence/{subject}/...

Run:
    python3 server_single_subject_erp_2x2_difficulty_confidence.py --subject sub18
"""

import os
import re
import glob
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import utils

import mne

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =============================================================================
# Paths
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]

EEG_ROOT = PROJECT_ROOT / "data" / "clean_EEG"

LABEL_ROOT = PROJECT_ROOT / "results" / "decoding_confidence_by_difficulty"

RESULT_ROOT = PROJECT_ROOT / "results" / "erp_2x2_difficulty_confidence"
FIGURE_ROOT = PROJECT_ROOT / "figures" / "erp_2x2_difficulty_confidence"

RESULT_ROOT.mkdir(parents=True, exist_ok=True)
FIGURE_ROOT.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Cell definitions
# =============================================================================

CELLS = {
    "easy_low":  {"difficulty": 0, "confidence": 0},
    "easy_high": {"difficulty": 0, "confidence": 1},
    "hard_low":  {"difficulty": 1, "confidence": 0},
    "hard_high": {"difficulty": 1, "confidence": 1},
}

CELL_ORDER = ["easy_low", "easy_high", "hard_low", "hard_high"]


# =============================================================================
# Helpers
# =============================================================================

def subject_to_int(subject):
    m = re.search(r"(\d+)", str(subject))
    if not m:
        raise ValueError(f"Cannot parse subject id from: {subject}")
    return int(m.group(1))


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


def load_label_npz(subject):
    path = LABEL_ROOT / subject / f"{subject}_confidence_by_difficulty_scores.npz"

    if not path.exists():
        # fallback
        files = sorted(glob.glob(str(LABEL_ROOT / subject / "*confidence_by_difficulty_scores.npz")))
        if len(files) == 0:
            raise FileNotFoundError(
                f"No confidence_by_difficulty npz found for {subject} under {LABEL_ROOT / subject}"
            )
        path = Path(files[0])

    print(f"[INFO] label npz: {path}")
    with np.load(path, allow_pickle=False) as d:
        required = ["y_conf", "y_difficulty", "times_t1_resp", "times_t2_stim"]
        for k in required:
            if k not in d.files:
                raise KeyError(f"Missing key in label npz: {k}")
        saved_y = np.asarray(d["y_conf"])
        y_diff = np.asarray(d["y_difficulty"])
        if (saved_y.ndim != 1 or y_diff.shape != saved_y.shape or not len(saved_y)
                or not np.isin(saved_y,[0,1]).all() or not np.isin(y_diff,[0,1]).all()):
            raise ValueError('Confidence/difficulty labels must be matching nonempty binary vectors')
        saved_y=saved_y.astype(int); y_diff=y_diff.astype(int)
        declared = str(npz_scalar(d['confidence_rule'])) if 'confidence_rule' in d.files else None
        if 'abs1' in d.files and 'sub2_w1' in d.files:
            abs1=np.asarray(d['abs1'],dtype=float)
            if abs1.shape != saved_y.shape:
                raise ValueError('Saved abs1 and confidence label shape mismatch')
            threshold=float(npz_scalar(d['sub2_w1']))
            y_conf,_=utils.make_confidence_label(pd.DataFrame({'abs1':abs1}),threshold)
            if np.array_equal(saved_y,y_conf):
                source_polarity='high_ge'
            elif np.array_equal(saved_y,1-y_conf):
                source_polarity='legacy_low_lt'
            else:
                raise ValueError('Saved confidence direction conflicts with abs1/sub2_w1')
            if declared is not None and utils.confidence_rule_polarity(declared)!=source_polarity:
                raise ValueError('Declared confidence polarity conflicts with saved labels')
            source_rule=declared or 'inferred from saved abs1/sub2_w1: '+source_polarity
        elif declared is not None:
            source_polarity=utils.confidence_rule_polarity(declared)
            y_conf=saved_y if source_polarity=='high_ge' else 1-saved_y
            source_rule=declared
        else:
            raise ValueError('Unknown confidence polarity: need saved abs1/sub2_w1 or an explicit rule')
        eeg_sessions = ([str(npz_scalar(np.array(x))) for x in np.asarray(d['eeg_sessions']).tolist()]
                        if 'eeg_sessions' in d.files else None)
        behavior_sessions = ([str(npz_scalar(np.array(x))) for x in np.asarray(d['behavior_sessions']).tolist()]
                             if 'behavior_sessions' in d.files else None)

    return {
        "path": path,
        "y_conf": y_conf,
        "y_difficulty": y_diff,
        "eeg_sessions": eeg_sessions,
        "behavior_sessions": behavior_sessions,
        "confidence_rule": utils.CS.CONFIDENCE_LABEL_DEFINITION,
        "confidence_label_schema": utils.CS.CONFIDENCE_LABEL_SCHEMA,
        "source_confidence_rule": source_rule,
        "source_confidence_polarity": source_polarity,
    }


def normalize_session_tokens(eeg_sessions):
    """
    Convert sessions from existing npz to filename tokens.

    Accepts examples:
        3 -> sess3
        '3' -> sess3
        'sess3' -> sess3
        'cl03' -> sess3 if possible
    """
    if eeg_sessions is None or len(eeg_sessions) == 0:
        print("[WARN] eeg_sessions not found in label npz. Default to sess3/sess4.")
        return ["sess3", "sess4"]

    tokens = []

    for s in eeg_sessions:
        text = str(s).lower()

        if "sess" in text:
            m = re.search(r"sess[_-]?(\d+)", text)
            if m:
                tokens.append(f"sess{int(m.group(1))}")
                continue

        m = re.search(r"cl0?(\d+)", text)
        if m:
            tokens.append(f"sess{int(m.group(1))}")
            continue

        m = re.search(r"(\d+)", text)
        if m:
            tokens.append(f"sess{int(m.group(1))}")
            continue

    tokens = sorted(set(tokens), key=lambda x: int(re.search(r"(\d+)", x).group(1)))

    if len(tokens) == 0:
        print("[WARN] Could not parse eeg_sessions. Default to sess3/sess4.")
        tokens = ["sess3", "sess4"]

    return tokens


def list_subject_fif_files(subject):
    sub_dir = EEG_ROOT / subject
    if not sub_dir.exists():
        raise FileNotFoundError(f"Subject EEG folder not found: {sub_dir}")

    files = sorted(glob.glob(str(sub_dir / "**" / "*.fif"), recursive=True))

    if len(files) == 0:
        raise FileNotFoundError(f"No fif files found under: {sub_dir}")

    return files


def filter_epoch_files(files, subject, session_tokens, task):
    """
    task:
        t1_resp
        t2_stim
    """
    out = []

    sid = subject_to_int(subject)
    sub_patterns = [
        f"sub{sid}",
        f"sub{sid:02d}",
    ]

    for f in files:
        base = os.path.basename(f).lower()
        text = base.replace("-", "_").replace(" ", "_")

        if not text.startswith("clean_epochs"):
            continue

        if not text.endswith("epo.fif"):
            continue

        if "reject" in text:
            continue

        if not any(sp in text for sp in sub_patterns):
            continue

        if not any(sess.lower() in text for sess in session_tokens):
            continue

        if task == "t1_resp":
            if "response1" in text or "response_1" in text:
                out.append(f)

        elif task == "t2_stim":
            if "task2" in text or "task_2" in text:
                out.append(f)

        else:
            raise ValueError(f"Unknown task: {task}")

    return sorted(out)


def read_concat_epochs(files, label):
    if len(files) == 0:
        raise FileNotFoundError(f"No files for {label}")

    print(f"\n[INFO] Reading {label} epochs:")
    for f in files:
        print(" ", f)

    epochs_list = []
    for f in files:
        ep = mne.read_epochs(f, preload=True, verbose="ERROR")
        epochs_list.append(ep)

    if len(epochs_list) == 1:
        epochs = epochs_list[0]
    else:
        epochs = mne.concatenate_epochs(epochs_list, add_offset=True, verbose="ERROR")

    epochs = epochs.copy().pick_types(eeg=True, meg=False, eog=False, stim=False, exclude="bads")

    print(f"[INFO] {label}: {len(epochs)} epochs, {len(epochs.ch_names)} EEG channels, {len(epochs.times)} times")
    return epochs


def align_epochs_and_labels(epochs, y_conf, y_diff, label):
    n_ep = len(epochs)
    n_lab = len(y_conf)

    if n_ep != n_lab:
        n_min = min(n_ep, n_lab)
        print(f"[WARN] {label}: epochs/labels length mismatch: epochs={n_ep}, labels={n_lab}")
        print(f"[WARN] {label}: truncating both to n_min={n_min}")
        epochs = epochs[:n_min]
        y_conf = y_conf[:n_min]
        y_diff = y_diff[:n_min]

    return epochs, y_conf, y_diff


def compute_cell_erp(epochs, y_conf, y_diff, min_cell_n=1):
    """
    Return dict:
        data_by_cell[cell] = n_channels x n_times
        meanchan_by_cell[cell] = n_times
        counts[cell] = n
        status[cell] = ok / too_few_trials
    """
    X = epochs.get_data()  # n_trials x n_channels x n_times
    times = epochs.times
    ch_names = np.array(epochs.ch_names)

    data_by_cell = {}
    meanchan_by_cell = {}
    counts = {}
    status = {}

    for cell in CELL_ORDER:
        diff_value = CELLS[cell]["difficulty"]
        conf_value = CELLS[cell]["confidence"]

        mask = (y_diff == diff_value) & (y_conf == conf_value)
        n = int(mask.sum())

        counts[cell] = n

        if n < min_cell_n:
            status[cell] = "too_few_trials"
            data_by_cell[cell] = np.full((X.shape[1], X.shape[2]), np.nan)
            meanchan_by_cell[cell] = np.full((X.shape[2],), np.nan)
            print(f"[CELL] {cell}: n={n}, status=too_few_trials")
            continue

        erp = np.nanmean(X[mask], axis=0)  # n_channels x n_times
        data_by_cell[cell] = erp
        meanchan_by_cell[cell] = np.nanmean(erp, axis=0)
        status[cell] = "ok"

        print(f"[CELL] {cell}: n={n}, status=ok")

    return {
        "times": times,
        "ch_names": ch_names,
        "data_by_cell": data_by_cell,
        "meanchan_by_cell": meanchan_by_cell,
        "counts": counts,
        "status": status,
    }


def plot_subject_cells(subject, lock_name, result, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    times = result["times"]

    fig, ax = plt.subplots(figsize=(9, 5))

    for cell in CELL_ORDER:
        y = result["meanchan_by_cell"][cell]
        n = result["counts"][cell]
        ax.plot(times, y, linewidth=1.8, label=f"{cell}, n={n}")

    ax.axvline(0, linestyle="--", linewidth=1)
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_title(f"{subject} {lock_name}: four-cell mean ERP, channel average")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)

    fig.tight_layout()

    out_path = out_dir / f"{subject}_{lock_name}_four_cell_meanchan.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

    print(f"[OK] saved figure: {out_path}")


def save_subject_result(subject, t1_result, t2_result, label_info, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    save_dict = {
        "subject": np.array(subject),
        "label_npz_path": np.array(str(label_info["path"])),
        "behavior_sessions": np.array(label_info["behavior_sessions"] if label_info["behavior_sessions"] is not None else []),
        "eeg_sessions": np.array(label_info["eeg_sessions"] if label_info["eeg_sessions"] is not None else []),
        "y_conf": label_info["y_conf"],
        "y_difficulty": label_info["y_difficulty"],
        "cell_order": np.array(CELL_ORDER),
        "factor_A": np.array("difficulty"),
        "factor_B": np.array("confidence"),
        "confidence_rule": np.array(label_info["confidence_rule"]),
        "confidence_label_schema": np.array(label_info["confidence_label_schema"]),
        "source_confidence_rule": np.array(label_info["source_confidence_rule"]),
        "source_confidence_polarity": np.array(label_info["source_confidence_polarity"]),
        "condition_order_for_f_mway_rm": np.array("easy_low easy_high hard_low hard_high"),
    }

    for prefix, result in [("t1_resp", t1_result), ("t2_stim", t2_result)]:
        save_dict[f"{prefix}_times"] = result["times"]
        save_dict[f"{prefix}_ch_names"] = result["ch_names"]

        for cell in CELL_ORDER:
            save_dict[f"{prefix}_{cell}"] = result["data_by_cell"][cell]
            save_dict[f"{prefix}_{cell}_meanchan"] = result["meanchan_by_cell"][cell]
            save_dict[f"{prefix}_{cell}_n"] = np.array(result["counts"][cell])
            save_dict[f"{prefix}_{cell}_status"] = np.array(result["status"][cell])

    np.savez_compressed(out_path, **save_dict)
    print(f"[OK] saved npz: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", required=True, help="Subject name, e.g. sub18")
    parser.add_argument("--min-cell-n", type=int, default=1, help="Minimum trials per cell to compute ERP")
    args = parser.parse_args()

    subject = args.subject
    min_cell_n = args.min_cell_n

    print("=" * 80)
    print("[START] single-subject ERP 2x2 difficulty x confidence")
    print(f"subject: {subject}")
    print(f"EEG_ROOT: {EEG_ROOT}")
    print(f"LABEL_ROOT: {LABEL_ROOT}")
    print(f"min_cell_n: {min_cell_n}")
    print("=" * 80)

    label_info = load_label_npz(subject)
    y_conf = label_info["y_conf"]
    y_diff = label_info["y_difficulty"]

    session_tokens = normalize_session_tokens(label_info["eeg_sessions"])
    print(f"[INFO] session tokens used for EEG files: {session_tokens}")

    all_fif = list_subject_fif_files(subject)

    t1_files = filter_epoch_files(all_fif, subject, session_tokens, task="t1_resp")
    t2_files = filter_epoch_files(all_fif, subject, session_tokens, task="t2_stim")

    print(f"[INFO] found Task1Resp files: {len(t1_files)}")
    for f in t1_files:
        print(" ", f)

    print(f"[INFO] found Task2Stim files: {len(t2_files)}")
    for f in t2_files:
        print(" ", f)

    if len(t1_files) == 0:
        raise FileNotFoundError("No Task1Resp files found.")

    if len(t2_files) == 0:
        raise FileNotFoundError("No Task2Stim files found.")

    epochs_t1 = read_concat_epochs(t1_files, label="Task1Resp")
    epochs_t2 = read_concat_epochs(t2_files, label="Task2Stim")

    epochs_t1, y_conf_t1, y_diff_t1 = align_epochs_and_labels(
        epochs_t1, y_conf, y_diff, label="Task1Resp"
    )
    epochs_t2, y_conf_t2, y_diff_t2 = align_epochs_and_labels(
        epochs_t2, y_conf, y_diff, label="Task2Stim"
    )

    print("\n[Task1Resp cell ERP]")
    t1_result = compute_cell_erp(
        epochs_t1,
        y_conf_t1,
        y_diff_t1,
        min_cell_n=min_cell_n,
    )

    print("\n[Task2Stim cell ERP]")
    t2_result = compute_cell_erp(
        epochs_t2,
        y_conf_t2,
        y_diff_t2,
        min_cell_n=min_cell_n,
    )

    subject_result_dir = RESULT_ROOT / subject
    subject_figure_dir = FIGURE_ROOT / subject

    out_npz = subject_result_dir / f"{subject}_erp_2x2_difficulty_confidence.npz"

    save_subject_result(
        subject=subject,
        t1_result=t1_result,
        t2_result=t2_result,
        label_info=label_info,
        out_path=out_npz,
    )

    plot_subject_cells(
        subject=subject,
        lock_name="t1_resp",
        result=t1_result,
        out_dir=subject_figure_dir,
    )

    plot_subject_cells(
        subject=subject,
        lock_name="t2_stim",
        result=t2_result,
        out_dir=subject_figure_dir,
    )

    print("[DONE] single-subject ERP 2x2 difficulty x confidence")


if __name__ == "__main__":
    main()
