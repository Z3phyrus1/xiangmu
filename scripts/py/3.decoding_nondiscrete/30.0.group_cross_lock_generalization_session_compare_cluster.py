# -*- coding: utf-8 -*-
"""
Created on Wed Jul  1 12:45:58 2026

@author: WANGLIANGFU

group_generalization_session_separate_permutation_cluster.py

Group-level cluster permutation for early and late generalization separately.

Purpose
-------
This script does NOT compare late - early.

It separately tests:

    early group generalization AUC vs chance
    late group generalization AUC vs chance

Black outlines follow the actual significant cells, not their bounding boxes.

Input
-----
../../../results/cross_task_generalization_nondiscrete/{subject}/early/{subject}_early_generalization_results_nondiscrete.npz
../../../results/cross_task_generalization_nondiscrete/{subject}/late/{subject}_late_generalization_results_nondiscrete.npz

Conditions
----------
scores_gen_acc
scores_gen_conf
scores_gen_conf_correct_trials

Output
------
../../../results/group_cross_task_generalization_nondiscrete/cross_lock_session_compare/
../../../figures/group_cross_task_generalization_nondiscrete/cross_lock_session_compare/

Run
---
python3 group_generalization_session_separate_permutation_cluster.py
"""

import re
import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from mne.stats import permutation_cluster_1samp_test
import utils
import generalization
import argparse


# =============================================================================
# Paths
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]

INPUT_ROOT = PROJECT_ROOT / "results" / "cross_task_generalization_nondiscrete"

RESULT_ROOT = PROJECT_ROOT / "results" / "group_cross_task_generalization_nondiscrete" / "cross_lock_session_compare"
FIGURE_ROOT = PROJECT_ROOT / "figures" / "group_cross_task_generalization_nondiscrete" / "cross_lock_session_compare"



# =============================================================================
# Parameters
# =============================================================================

CHANCE_LEVEL = 0.5
ALPHA = 0.05

N_PERMUTATIONS = 5000
RANDOM_STATE = 12345

TAIL_GREATER = 1
N_JOBS = 1
MIN_SUBJECTS = 3

SAVE_SVG = False

HEATMAP_CMAP = "bwr"
HEATMAP_VMIN = 0.4
HEATMAP_VMAX = 0.6

CLUSTER_EDGE_COLOR = "black"
CLUSTER_EDGE_LINEWIDTH = 2.0

EXCLUDE_SUBJECTS = {"sub25", "sub33"}

SESSION_SETS = ["early", "late"]


# =============================================================================
# Conditions
# =============================================================================

CONDITIONS = {
    "scores_gen_acc": {
        "title": "Accuracy generalization acc1: Task1Resp -> Task2Stim",
    },
    "scores_gen_conf": {
        "title": "Confidence generalization all trials: Task1Resp -> Task2Stim",
    },
    "scores_gen_conf_correct_trials": {
        "title": "Confidence generalization correct trials only: Task1Resp -> Task2Stim",
    },
}


# =============================================================================
# Helpers
# =============================================================================

def subject_sort_key(subject_name):
    m = re.search(r"(\d+)", str(subject_name))
    if m:
        return int(m.group(1))
    return 999999


def find_subjects():
    if not INPUT_ROOT.exists():
        raise FileNotFoundError(f"Input root not found: {INPUT_ROOT}")

    subjects = []

    for p in INPUT_ROOT.iterdir():
        if p.is_dir() and p.name.startswith("sub"):
            if p.name in EXCLUDE_SUBJECTS:
                print(f"[EXCLUDE] {p.name}")
                continue
            subjects.append(p.name)

    return sorted(subjects, key=subject_sort_key)


def find_npz(subject, session_set):
    expected = (
        INPUT_ROOT
        / subject
        / session_set
        / f"{subject}_{session_set}_generalization_results_nondiscrete.npz"
    )

    if expected.exists():
        return expected

    return None


def load_npz(path):
    return np.load(path, allow_pickle=False)


def times_match(t1, t2, tol=1e-8):
    if t1 is None or t2 is None:
        return False
    if len(t1) != len(t2):
        return False
    return np.allclose(t1, t2, atol=tol, rtol=0)


def sem_across_subjects(x):
    x = np.asarray(x, dtype=float)

    if x.shape[0] <= 1:
        return np.full(x.shape[1:], np.nan)

    return np.nanstd(x, axis=0, ddof=1) / np.sqrt(x.shape[0])


def save_figure(fig, path_base):
    path_base = Path(path_base)
    path_base.parent.mkdir(parents=True, exist_ok=True)

    png_path = path_base.with_name(path_base.name + "_nondiscrete.png")
    fig.savefig(png_path, dpi=300)
    print(f"[OK] saved figure: {png_path}")

    if SAVE_SVG:
        svg_path = path_base.with_name(path_base.name + "_nondiscrete.svg")
        fig.savefig(svg_path)
        print(f"[OK] saved figure: {svg_path}")


def get_matrix_from_npz(d, condition):
    """
    Load condition matrix from npz.

    Accept either:
        condition
    or:
        {condition}_scores_mean
    """
    status_key = condition + '_status'
    if status_key in d.files and str(np.asarray(d[status_key]).item()).lower() not in ('done', 'ok', 'success'):
        raise RuntimeError(f'{condition} status is not done')
    candidate_keys = [
        condition,
        f"{condition}_scores_mean",
    ]

    found_key = None

    for k in candidate_keys:
        if k in d.files:
            found_key = k
            break

    if found_key is None:
        raise KeyError(f"Missing matrix key for condition={condition}; tried={candidate_keys}")

    if "times_train" not in d.files:
        raise KeyError("Missing key: times_train")

    if "times_test" not in d.files:
        raise KeyError("Missing key: times_test")

    mat = np.asarray(d[found_key], dtype=float)
    times_train = np.asarray(d["times_train"], dtype=float)
    times_test = np.asarray(d["times_test"], dtype=float)
    utils.validate_generalization_matrix(mat, times_train, times_test)

    if mat.ndim != 2:
        raise RuntimeError(f"{found_key} should be 2D, got shape={mat.shape}")

    if mat.shape != (len(times_train), len(times_test)):
        raise RuntimeError(
            f"matrix/time mismatch: mat={mat.shape}, "
            f"times_train={len(times_train)}, times_test={len(times_test)}"
        )

    if not np.all(np.isfinite(mat)):
        raise RuntimeError(f"{found_key} contains NaN or inf")

    return mat, times_train, times_test, found_key


# =============================================================================
# Loading group data
# =============================================================================

def load_group_data(condition, session_set):
    if condition.endswith('_generalization'):
        left, _, right, target, _ = condition.split('_')
        return generalization.load_group(INPUT_ROOT, left, right, target, session_set, EXCLUDE_SUBJECTS)
    subjects = find_subjects()

    valid_subjects = []
    mats = []
    skipped = []
    metadata_warnings = []
    reference_metadata = None

    reference_times_train = None
    reference_times_test = None
    reference_shape = None

    print("=" * 80)
    print(f"[LOAD] condition={condition}, session_set={session_set}")
    print(f"[INFO] candidate subjects after exclusion: {subjects}")
    print("=" * 80)

    for sub in subjects:
        path = find_npz(sub, session_set)

        if path is None:
            skipped.append({
                "subject": sub,
                "session_set": session_set,
                "reason": "missing npz",
                "path": "",
            })
            print(f"[SKIP] {sub}: missing npz")
            continue

        d = None
        try:
            d = load_npz(path)
            metadata, metadata_warning = utils.validate_generalization_result(d, sub, session_set)
            mat, times_train, times_test, used_key = get_matrix_from_npz(d, condition)
            if reference_metadata is not None and not utils.matching_metadata(reference_metadata, metadata):
                raise ValueError('Generalization metadata differs from group reference (including legacy/new format)')

            if reference_shape is None:
                reference_shape = mat.shape
                reference_times_train = times_train.copy()
                reference_times_test = times_test.copy()
            else:
                if mat.shape != reference_shape:
                    raise RuntimeError(
                        f"matrix shape mismatch: {mat.shape} vs {reference_shape}"
                    )

                if not times_match(reference_times_train, times_train):
                    raise RuntimeError("times_train does not match group reference")

                if not times_match(reference_times_test, times_test):
                    raise RuntimeError("times_test does not match group reference")

            valid_subjects.append(sub)
            mats.append(mat)
            reference_metadata = metadata
            if metadata_warning:
                metadata_warnings.append(dict(subject=sub, file=str(path), reason=metadata_warning))
                print(f'[WARN] {sub}: {metadata_warning}')

            print(f"[OK] {sub}: {used_key}")

        except Exception as e:
            skipped.append({
                "subject": sub,
                "session_set": session_set,
                "reason": repr(e),
                "path": str(path),
            })
            print(f"[SKIP] {sub}: {repr(e)}")
        finally:
            if d is not None:
                d.close()

    data = np.stack(mats, axis=0) if mats else np.empty((0, 0, 0))

    print(f"[INFO] valid subjects: {len(valid_subjects)}")
    print(f"[INFO] subjects: {valid_subjects}")
    print(f"[INFO] data shape: {data.shape}")

    return {
        "condition": condition,
        "session_set": session_set,
        "subjects": valid_subjects,
        "data": data,
        "times_train": reference_times_train,
        "times_test": reference_times_test,
        "skipped": skipped,
        "metadata_warnings": metadata_warnings,
    }


# =============================================================================
# Cluster permutation
# =============================================================================

def run_cluster_permutation_vs_chance(data):
    """
    One-sample cluster permutation:

        data - 0.5 > 0
    """
    X = np.asarray(data, dtype=float) - CHANCE_LEVEL

    if X.ndim != 3:
        raise RuntimeError(f"cluster input should be 3D, got shape={X.shape}")

    if X.shape[0] < MIN_SUBJECTS:
        raise RuntimeError(f"Too few subjects: {X.shape[0]}")

    if not np.all(np.isfinite(X)):
        raise RuntimeError("cluster input contains NaN or inf")

    T_obs, clusters, cluster_p_values, H0 = permutation_cluster_1samp_test(
        X,
        n_permutations=N_PERMUTATIONS,
        threshold=None,
        tail=TAIL_GREATER,
        out_type="indices",
        seed=RANDOM_STATE,
        n_jobs=N_JOBS,
        verbose=True,
    )

    return {
        "T_obs": T_obs,
        "clusters": clusters,
        "cluster_p_values": cluster_p_values,
        "H0": H0,
        "X": X,
    }


def cluster_to_train_test_indices(cluster, shape_2d):
    """
    Convert MNE cluster output to train/test indices.
    """
    if isinstance(cluster, tuple):
        if len(cluster) == 2:
            train_idx = np.asarray(cluster[0], dtype=int)
            test_idx = np.asarray(cluster[1], dtype=int)
        else:
            flat_idx = np.asarray(cluster[0], dtype=int)
            train_idx, test_idx = np.unravel_index(flat_idx, shape_2d)
    else:
        mask = np.asarray(cluster, dtype=bool)
        train_idx, test_idx = np.where(mask)

    good = (
        (train_idx >= 0)
        & (train_idx < shape_2d[0])
        & (test_idx >= 0)
        & (test_idx < shape_2d[1])
    )

    train_idx = train_idx[good]
    test_idx = test_idx[good]

    return train_idx, test_idx


def cluster_to_table(clusters, cluster_p_values, times_train, times_test, shape_2d):
    rows = []

    for i, clu in enumerate(clusters):
        train_idx, test_idx = cluster_to_train_test_indices(clu, shape_2d)

        if len(train_idx) == 0 or len(test_idx) == 0:
            continue

        p = float(cluster_p_values[i])

        rows.append({
            "cluster_index": int(i),
            "cluster_p": p,
            "significant_p05": int(p < ALPHA),
            "train_start_index": int(train_idx.min()),
            "train_end_index": int(train_idx.max()),
            "test_start_index": int(test_idx.min()),
            "test_end_index": int(test_idx.max()),
            "train_start_time": float(times_train[train_idx.min()]),
            "train_end_time": float(times_train[train_idx.max()]),
            "test_start_time": float(times_test[test_idx.min()]),
            "test_end_time": float(times_test[test_idx.max()]),
            "n_points": int(len(train_idx)),
        })

    return pd.DataFrame(rows, columns=(
        'cluster_index', 'cluster_p', 'significant_p05', 'train_start_index', 'train_end_index',
        'test_start_index', 'test_end_index', 'train_start_time', 'train_end_time',
        'test_start_time', 'test_end_time', 'n_points',
    ))


# =============================================================================
# Plotting
# =============================================================================

def time_bin_edges(times):
    """Convert sampled time centres to the edges of their plotted cells."""
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or times.size < 2
            or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0)):
        raise ValueError("Plot times must contain at least two increasing finite values.")
    return np.r_[
        times[0] - (times[1] - times[0]) / 2,
        (times[:-1] + times[1:]) / 2,
        times[-1] + (times[-1] - times[-2]) / 2,
    ]


def draw_mask_outline(
    ax,
    mask,
    times_train,
    times_test,
    color="black",
    linewidth=2.0,
):
    """Outline the exact cell union, including holes and plot-edge clusters."""
    if mask is None:
        return
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or not np.any(mask):
        return
    if mask.shape != (len(times_train), len(times_test)):
        raise ValueError("Mask shape does not match the train/test time axes.")

    x_edges = time_bin_edges(times_test)
    y_edges = time_bin_edges(times_train)
    # False padding exposes the outer border even when every cell is significant.
    horizontal = np.pad(mask, ((1, 1), (0, 0)), constant_values=False)
    vertical = np.pad(mask, ((0, 0), (1, 1)), constant_values=False)
    rows, cols = np.where(horizontal[:-1] != horizontal[1:])
    segments = [
        [(x_edges[c], y_edges[r]), (x_edges[c + 1], y_edges[r])]
        for r, c in zip(rows, cols)
    ]
    rows, cols = np.where(vertical[:, :-1] != vertical[:, 1:])
    segments.extend(
        [(x_edges[c], y_edges[r]), (x_edges[c], y_edges[r + 1])]
        for r, c in zip(rows, cols)
    )
    outline = LineCollection(
        segments, colors=[color], linewidths=[linewidth],
        zorder=3, clip_on=False,
    )
    ax.add_collection(outline)
    return outline


def plot_group_generalization(condition, title, session_set, group, cluster_result, out_dir):
    data = group["data"]
    times_train = group["times_train"]
    times_test = group["times_test"]

    mean_mat = np.nanmean(data, axis=0)

    fig, ax = plt.subplots(figsize=(7, 6))

    im = ax.pcolormesh(
        time_bin_edges(times_test),
        time_bin_edges(times_train),
        mean_mat,
        cmap=HEATMAP_CMAP,
        vmin=HEATMAP_VMIN,
        vmax=HEATMAP_VMAX,
        shading="flat",
    )

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("AUC")

    ax.axhline(0, linestyle="--", linewidth=1, color="black")
    ax.axvline(0, linestyle="--", linewidth=1, color="black")

    shape_2d = mean_mat.shape
    sig_mask = np.zeros(shape_2d, dtype=bool)

    for clu, pval in zip(
        cluster_result["clusters"],
        cluster_result["cluster_p_values"],
    ):
        if pval >= ALPHA:
            continue

        train_idx, test_idx = cluster_to_train_test_indices(clu, shape_2d)

        if len(train_idx) == 0 or len(test_idx) == 0:
            continue

        sig_mask[train_idx, test_idx] = True

    draw_mask_outline(
        ax, sig_mask, times_train, times_test,
        color=CLUSTER_EDGE_COLOR, linewidth=CLUSTER_EDGE_LINEWIDTH,
    )

    ax.set_title(f"{title}\n{session_set}: group AUC vs chance")
    ax.set_xlabel("Test time (s)")
    ax.set_ylabel("Train time (s)")

    fig.tight_layout()

    save_figure(
        fig,
        Path(out_dir) / f"{condition}_{session_set}_group_generalization_vs_chance",
    )

    plt.close(fig)


# =============================================================================
# Saving
# =============================================================================

def save_group_npz(condition, session_set, group, cluster_result, out_dir):
    out_path = Path(out_dir) / f"{condition}_{session_set}_group_generalization_vs_chance_nondiscrete.npz"

    data = group["data"]

    np.savez_compressed(
        out_path,
        condition=np.array(condition),
        **group.get("generalization_metadata", {}),
        session_set=np.array(session_set),
        subjects=np.array(group["subjects"]),
        times_train=group["times_train"],
        times_test=group["times_test"],
        data=data,
        mean_mat=np.nanmean(data, axis=0),
        sem_mat=sem_across_subjects(data),
        chance=np.array(CHANCE_LEVEL),
        alpha=np.array(ALPHA),
        n_permutations=np.array(N_PERMUTATIONS),
        random_state=np.array(RANDOM_STATE),
        excluded_subjects=np.array(sorted(EXCLUDE_SUBJECTS)),
        T_obs=cluster_result["T_obs"],
        cluster_p_values=cluster_result["cluster_p_values"],
        H0=cluster_result["H0"],
    )

    print(f"[OK] saved group npz: {out_path}")


def save_timepoint_csv(condition, session_set, group, cluster_result, out_dir):
    data = group["data"]
    times_train = group["times_train"]
    times_test = group["times_test"]
    sem_mat = sem_across_subjects(data)

    rows = []

    for i_train, t_train in enumerate(times_train):
        for i_test, t_test in enumerate(times_test):
            rows.append({
                "train_index": int(i_train),
                "test_index": int(i_test),
                "train_time": float(t_train),
                "test_time": float(t_test),
                "mean_auc": float(np.nanmean(data[:, i_train, i_test])),
                "sem_auc": float(sem_mat[i_train, i_test]),
                "T_obs": float(cluster_result["T_obs"][i_train, i_test]),
                "n_subjects": int(data.shape[0]),
            })

    df = pd.DataFrame(rows)

    out_path = Path(out_dir) / f"{condition}_{session_set}_timepoint_T_obs_nondiscrete.csv"
    df.to_csv(out_path, index=False)

    print(f"[OK] saved timepoint csv: {out_path}")


def save_cluster_table(condition, session_set, group, cluster_result, out_dir):
    df = cluster_to_table(
        clusters=cluster_result["clusters"],
        cluster_p_values=cluster_result["cluster_p_values"],
        times_train=group["times_train"],
        times_test=group["times_test"],
        shape_2d=group["data"].shape[1:],
    )

    out_path = Path(out_dir) / f"{condition}_{session_set}_clusters_nondiscrete.csv"
    df.to_csv(out_path, index=False)

    print(f"[OK] saved cluster csv: {out_path}")

    return df


# =============================================================================
# Main condition
# =============================================================================

def analyze_condition_session(condition, info, session_set):
    title = info["title"]

    result_dir = RESULT_ROOT / condition / session_set
    figure_dir = FIGURE_ROOT / condition / session_set

    result_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    group = load_group_data(condition, session_set)

    pd.DataFrame({'subject': group['subjects']}).to_csv(result_dir / 'included_subjects_nondiscrete.csv', index=False)
    pd.DataFrame(group['metadata_warnings'], columns=('subject', 'file', 'reason')).to_csv(
        result_dir / 'metadata_warnings_nondiscrete.csv', index=False)
    skipped_path = result_dir / f"{condition}_{session_set}_skipped_subjects_nondiscrete.csv"
    pd.DataFrame(group['skipped'], columns=('subject', 'session_set', 'reason', 'path')).to_csv(skipped_path, index=False)

    if len(group["subjects"]) < MIN_SUBJECTS:
        raise RuntimeError(
            f"Too few subjects for condition={condition}, session_set={session_set}: "
            f"{len(group['subjects'])}"
        )

    print(f"[OK] saved skipped subjects: {skipped_path}")

    print(f"[CLUSTER] {condition} {session_set}: AUC vs chance")
    cluster_result = run_cluster_permutation_vs_chance(group["data"])

    cluster_df = save_cluster_table(
        condition=condition,
        session_set=session_set,
        group=group,
        cluster_result=cluster_result,
        out_dir=result_dir,
    )

    save_timepoint_csv(
        condition=condition,
        session_set=session_set,
        group=group,
        cluster_result=cluster_result,
        out_dir=result_dir,
    )

    save_group_npz(
        condition=condition,
        session_set=session_set,
        group=group,
        cluster_result=cluster_result,
        out_dir=result_dir,
    )

    plot_group_generalization(
        condition=condition,
        title=title,
        session_set=session_set,
        group=group,
        cluster_result=cluster_result,
        out_dir=figure_dir,
    )

    if len(cluster_df) == 0:
        n_clusters = 0
        n_sig = 0
        min_p = np.nan
    else:
        n_clusters = int(len(cluster_df))
        n_sig = int((cluster_df["cluster_p"] < ALPHA).sum())
        min_p = float(cluster_df["cluster_p"].min())

    return {
        "condition": condition,
        "title": title,
        "session_set": session_set,
        "n_subjects": len(group["subjects"]),
        "subjects": ",".join(group["subjects"]),
        "excluded_subjects": ",".join(sorted(EXCLUDE_SUBJECTS)),
        "n_skipped_after_exclusion": len(group["skipped"]),
        "n_clusters": n_clusters,
        "n_sig_clusters_p05": n_sig,
        "min_cluster_p": min_p,
    }


# =============================================================================
# Main
# =============================================================================

def legacy_main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    print("=" * 80)
    print("[START] group generalization session separate cluster permutation")
    print(f"INPUT_ROOT:  {INPUT_ROOT}")
    print(f"RESULT_ROOT: {RESULT_ROOT}")
    print(f"FIGURE_ROOT: {FIGURE_ROOT}")
    print(f"N_PERMUTATIONS: {N_PERMUTATIONS}")
    print(f"ALPHA: {ALPHA}")
    print(f"EXCLUDE_SUBJECTS: {sorted(EXCLUDE_SUBJECTS)}")
    print("=" * 80)

    summaries = []

    for condition, info in CONDITIONS.items():
        for session_set in SESSION_SETS:
            print("\n" + "#" * 80)
            print(f"[CONDITION] {condition}, session_set={session_set}")
            print("#" * 80)

            try:
                summary = analyze_condition_session(condition, info, session_set)
                summaries.append(summary)
                print(f"[DONE] {condition} {session_set}")

            except Exception as e:
                print(f"[ERROR] failed: condition={condition}, session_set={session_set}")
                print(f"  error: {repr(e)}")

                summaries.append({
                    "condition": condition,
                    "title": info["title"],
                    "session_set": session_set,
                    "error": repr(e),
                })

    summary_df = pd.DataFrame(summaries)

    summary_path = RESULT_ROOT / "group_generalization_session_separate_summary_nondiscrete.csv"
    summary_df.to_csv(summary_path, index=False)

    print(f"[OK] saved summary: {summary_path}")

    print("\n" + "=" * 80)
    print("[SUMMARY]")
    print(summary_df.to_string(index=False))
    print("=" * 80)

    print("[DONE] group generalization session separate cluster permutation")


def build_arg_parser():
    parser = argparse.ArgumentParser()
    generalization.add_selection_arguments(parser)
    parser.add_argument('--input-root', type=Path, default=INPUT_ROOT)
    parser.add_argument('--legacy-generalization', action='store_true')
    parser.add_argument('--session-sets', nargs='+', choices=('early', 'late'), default=SESSION_SETS)
    return parser


def main():
    global INPUT_ROOT
    args = build_arg_parser().parse_args()
    INPUT_ROOT = args.input_root
    if args.legacy_generalization:
        return legacy_main()
    summaries, errors = [], []
    jobs = generalization.iter_conditions(args.train_lock, args.test_lock, args.gen_decode_types)
    for left, right, target in jobs:
        condition = generalization.condition_name(left, right, target)
        info = dict(title=f'{left} → {right}: {target}', train_lock=left, test_lock=right, decode_type=target)
        for period in args.session_sets:
            try:
                summaries.append(analyze_condition_session(condition, info, period))
            except Exception as error:
                errors.append(f'{condition} {period}: {error}')
                summaries.append(dict(condition=condition, session_set=period, error=repr(error)))
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(RESULT_ROOT / 'group_generalization_session_separate_summary_nondiscrete.csv', index=False)
    if errors:
        raise RuntimeError('Generalization group conditions failed: ' + '; '.join(errors))
    return summaries


if __name__ == "__main__":
    main()
