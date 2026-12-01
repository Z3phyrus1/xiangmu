# -*- coding: utf-8 -*-
"""
Created on Mon Jun 29 15:15:13 2026

@author: WANGLIANGFU

group_erp_2x2_permutation_f.py

Group-level 2 x 2 repeated-measures permutation cluster F-test.

Input:
    ../../../results/erp_2x2_difficulty_confidence/{subject}/{subject}_erp_2x2_difficulty_confidence.npz

Design:
    A = difficulty
        easy
        hard

    B = confidence
        low
        high

Condition order:
    easy_low
    easy_high
    hard_low
    hard_high

This order matches MNE f_mway_rm:
    A1B1 A1B2 A2B1 A2B2

This script uses channel-averaged ERP timecourses:
    t1_resp_easy_low_meanchan
    ...
    t2_stim_hard_high_meanchan

For each lock:
    t1_resp
    t2_stim

It runs three effects:
    A     difficulty main effect
    B     confidence main effect
    A:B   difficulty x confidence interaction

Outputs:
    ../../../results/group_erp_2x2_difficulty_confidence/
    ../../../figures/group_erp_2x2_difficulty_confidence/

Run:
    python3 group_erp_2x2_permutation_f.py
"""

import re
import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import utils

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mne
from mne.stats import permutation_cluster_test, f_mway_rm, f_threshold_mway_rm


# =============================================================================
# Paths
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]

INPUT_ROOT = PROJECT_ROOT / "results" / "erp_2x2_difficulty_confidence"
RESULT_ROOT = PROJECT_ROOT / "results" / "group_erp_2x2_difficulty_confidence"
FIGURE_ROOT = PROJECT_ROOT / "figures" / "group_erp_2x2_difficulty_confidence"

RESULT_ROOT.mkdir(parents=True, exist_ok=True)
FIGURE_ROOT.mkdir(parents=True, exist_ok=True)

INPUT_PATTERN = str(INPUT_ROOT / "**" / "*_erp_2x2_difficulty_confidence.npz")


# =============================================================================
# Parameters
# =============================================================================

CELL_ORDER = ["easy_low", "easy_high", "hard_low", "hard_high"]

LOCKS = {
    "t1_resp": "Task1Resp",
    "t2_stim": "Task2Stim",
}

EFFECTS = {
    "A": "difficulty_main_effect",
    "B": "confidence_main_effect",
    "A:B": "difficulty_x_confidence_interaction",
}

MIN_CELL_N = 1
MIN_SUBJECTS = 3

N_PERMUTATIONS = 5000
SEED = 12345
ALPHA_CLUSTER = 0.05

TAIL = 1
N_JOBS = 1

SAVE_SVG = False


# =============================================================================
# Helpers
# =============================================================================

def subject_sort_key(x):
    m = re.search(r"sub(\d+)", str(x))
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)", str(x))
    if m:
        return int(m.group(1))
    return 999999


def extract_subject_from_path(path):
    m = re.search(r"(sub\d+)", str(path))
    if m:
        return m.group(1)
    return Path(path).stem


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


def status_is_ok(d, key):
    if key not in d.files:
        return False
    return str(npz_scalar(d[key])) == "ok"


def times_match(t1, t2, tol=1e-8):
    if t1 is None or t2 is None:
        return False
    if len(t1) != len(t2):
        return False
    return np.allclose(t1, t2, atol=tol, rtol=0)


def find_input_files():
    files = sorted(glob.glob(INPUT_PATTERN, recursive=True))
    files = sorted(files, key=lambda f: subject_sort_key(extract_subject_from_path(f)))
    return files


def sem(x):
    x = np.asarray(x, dtype=float)
    return np.nanstd(x, axis=0, ddof=1) / np.sqrt(x.shape[0])


def save_figure(fig, path_base):
    path_base = Path(path_base)
    path_base.parent.mkdir(parents=True, exist_ok=True)

    png_path = path_base.with_suffix(".png")
    fig.savefig(png_path, dpi=300)
    print(f"[OK] saved figure: {png_path}")

    if SAVE_SVG:
        svg_path = path_base.with_suffix(".svg")
        fig.savefig(svg_path)
        print(f"[OK] saved figure: {svg_path}")


def cluster_to_ranges(clusters, cluster_p_values, times, alpha=ALPHA_CLUSTER):
    rows = []

    for i, clu in enumerate(clusters):
        p = float(cluster_p_values[i])

        if isinstance(clu, tuple):
            idx = clu[0]
        else:
            idx = np.where(clu)[0]

        if len(idx) == 0:
            continue

        rows.append({
            "cluster_index": int(i),
            "cluster_p": p,
            "significant": int(p < alpha),
            "start_index": int(np.min(idx)),
            "end_index": int(np.max(idx)),
            "start_time": float(times[np.min(idx)]),
            "end_time": float(times[np.max(idx)]),
            "n_timepoints": int(len(idx)),
        })

    return pd.DataFrame(rows)


# =============================================================================
# Loading group data
# =============================================================================

def load_lock_data(lock_name):
    """
    Load complete 2x2 data for one lock.

    Returns:
        subjects
        data
        times
        skipped

    data shape:
        n_subjects x 4_conditions x n_times
    """
    files = find_input_files()

    subjects = []
    data_list = []
    skipped = []
    reference_times = None

    print("\n" + "=" * 80)
    print(f"[LOAD] lock: {lock_name}")
    print(f"[INFO] input files: {len(files)}")
    print("=" * 80)

    for f in files:
        subject = extract_subject_from_path(f)
        d = None
        try:
            d = np.load(f, allow_pickle=False)
            if ('confidence_label_schema' not in d.files or 'confidence_rule' not in d.files
                    or str(npz_scalar(d['confidence_label_schema']))!=utils.CS.CONFIDENCE_LABEL_SCHEMA
                    or utils.confidence_rule_polarity(str(npz_scalar(d['confidence_rule'])))!='high_ge'):
                raise ValueError('Legacy/unknown confidence cell polarity: regenerate or explicitly remap subject ERP cells')

            time_key = f"{lock_name}_times"
            if time_key not in d.files:
                raise KeyError(f"Missing {time_key}")

            times = np.asarray(d[time_key], dtype=float)

            if reference_times is not None and not times_match(reference_times, times):
                raise RuntimeError("time vector does not match reference")

            curves = []
            counts = {}

            for cell in CELL_ORDER:
                status_key = f"{lock_name}_{cell}_status"
                n_key = f"{lock_name}_{cell}_n"
                data_key = f"{lock_name}_{cell}_meanchan"

                if status_key not in d.files:
                    raise KeyError(f"Missing {status_key}")

                status = str(npz_scalar(d[status_key]))

                if n_key not in d.files:
                    raise KeyError(f"Missing {n_key}")

                n = int(npz_scalar(d[n_key]))
                counts[cell] = n

                if status != "ok":
                    raise RuntimeError(f"{cell} status={status}")

                if n < MIN_CELL_N:
                    raise RuntimeError(f"{cell} n={n} < MIN_CELL_N={MIN_CELL_N}")

                if data_key not in d.files:
                    raise KeyError(f"Missing {data_key}")

                curve = np.asarray(d[data_key], dtype=float)

                if curve.ndim != 1:
                    raise RuntimeError(f"{data_key} should be 1D, got {curve.shape}")

                if len(curve) != len(times):
                    raise RuntimeError(f"{data_key} length mismatch with times")

                if not np.all(np.isfinite(curve)):
                    raise RuntimeError(f"{data_key} contains NaN or inf")

                curves.append(curve)

            subject_data = np.stack(curves, axis=0)  # 4 x n_times
            if reference_times is None:
                reference_times = times.copy()

            subjects.append(subject)
            data_list.append(subject_data)

            print(
                f"[OK] {subject}: "
                f"easy_low={counts['easy_low']}, "
                f"easy_high={counts['easy_high']}, "
                f"hard_low={counts['hard_low']}, "
                f"hard_high={counts['hard_high']}"
            )

        except Exception as e:
            skipped.append({
                "subject": subject,
                "file": f,
                "reason": repr(e),
            })
            print(f"[SKIP] {subject}: {repr(e)}")
        finally:
            if d is not None:
                d.close()

    if len(subjects) == 0:
        raise RuntimeError(f"No valid subjects for lock {lock_name}")

    order = np.argsort([subject_sort_key(s) for s in subjects])
    subjects = [subjects[i] for i in order]
    data = np.stack([data_list[i] for i in order], axis=0)

    print(f"[INFO] lock={lock_name}")
    print(f"  valid subjects: {len(subjects)}")
    print(f"  subjects: {subjects}")
    print(f"  data shape: {data.shape}  # n_subjects x 4 x n_times")

    return {
        "lock_name": lock_name,
        "subjects": subjects,
        "data": data,
        "times": reference_times,
        "skipped": skipped,
    }


# =============================================================================
# Repeated-measures ANOVA stat_fun
# =============================================================================

def make_stat_fun(effect):
    """
    Create stat_fun for permutation_cluster_test.

    permutation_cluster_test passes one array per condition:
        args[0] = easy_low,   shape n_subjects x n_times
        args[1] = easy_high,  shape n_subjects x n_times
        args[2] = hard_low,   shape n_subjects x n_times
        args[3] = hard_high,  shape n_subjects x n_times

    We stack them to:
        n_subjects x 4_conditions x n_times

    Then f_mway_rm calculates repeated-measures ANOVA.
    """
    def stat_fun(*args):
        data = np.stack(args, axis=1)  # n_subjects x 4 x n_tests

        out = f_mway_rm(
            data,
            factor_levels=[2, 2],
            effects=effect,
            correction=False,
            return_pvals=False,
        )

        if isinstance(out, tuple):
            fvals = out[0]
        else:
            fvals = out

        fvals = np.asarray(fvals)

        if fvals.ndim > 1:
            fvals = np.squeeze(fvals)

        return fvals.ravel()

    return stat_fun


def run_cluster_f_test(data, effect):
    """
    Run permutation cluster F-test for one effect.

    data:
        n_subjects x 4 x n_times
    """
    n_subjects = data.shape[0]

    X = [
        data[:, 0, :],  # easy_low
        data[:, 1, :],  # easy_high
        data[:, 2, :],  # hard_low
        data[:, 3, :],  # hard_high
    ]

    threshold = f_threshold_mway_rm(
        n_subjects=n_subjects,
        factor_levels=[2, 2],
        effects=effect,
        pvalue=0.05,
    )

    print(f"[INFO] effect={effect}, F threshold={threshold}")

    F_obs, clusters, cluster_p_values, H0 = permutation_cluster_test(
        X,
        threshold=threshold,
        n_permutations=N_PERMUTATIONS,
        tail=TAIL,
        stat_fun=make_stat_fun(effect),
        adjacency=None,
        n_jobs=N_JOBS,
        seed=SEED,
        out_type="indices",
        verbose=True,
    )

    return {
        "F_obs": F_obs,
        "clusters": clusters,
        "cluster_p_values": cluster_p_values,
        "H0": H0,
        "threshold": threshold,
    }


# =============================================================================
# Plotting
# =============================================================================

def plot_four_condition_means(lock_title, lock_name, data, times, out_dir):
    """
    Plot group mean of all four conditions.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5))

    for i, cell in enumerate(CELL_ORDER):
        y = np.nanmean(data[:, i, :], axis=0)
        se = sem(data[:, i, :])

        ax.plot(times, y, linewidth=2, label=cell)
        ax.fill_between(times, y - se, y + se, alpha=0.20)

    ax.axvline(0, linestyle="--", linewidth=1)
    ax.axhline(0, linestyle="--", linewidth=1)

    ax.set_title(f"{lock_title}: 2x2 four-condition group mean")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude, channel average")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)

    fig.tight_layout()

    save_figure(fig, out_dir / f"{lock_name}_four_condition_group_mean")
    plt.close(fig)


def plot_effect_f(lock_title, lock_name, effect_name, effect_label, times, F_obs, clusters, cluster_p_values, threshold, out_dir):
    """
    Plot F timecourse and significant clusters.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(times, F_obs, linewidth=2, label="F")
    ax.axhline(threshold, linestyle="--", linewidth=1, label="cluster-forming threshold")
    ax.axvline(0, linestyle="--", linewidth=1)

    finite_f = F_obs[np.isfinite(F_obs)]
    if finite_f.size > 0:
        ymax = max(float(np.nanmax(finite_f)), float(threshold)) + 0.5
    else:
        ymax = float(threshold) + 1.0

    sig_y = ymax * 0.96

    first = True
    for i, clu in enumerate(clusters):
        p = cluster_p_values[i]
        if p >= ALPHA_CLUSTER:
            continue

        if isinstance(clu, tuple):
            idx = clu[0]
        else:
            idx = np.where(clu)[0]

        if len(idx) == 0:
            continue

        label = "cluster p<0.05" if first else None
        ax.plot([times[np.min(idx)], times[np.max(idx)]], [sig_y, sig_y], linewidth=4, label=label)
        first = False

    ax.set_title(f"{lock_title}: {effect_label}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("F value")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)

    fig.tight_layout()

    save_figure(fig, out_dir / f"{lock_name}_{effect_name}_cluster_F")
    plt.close(fig)


# =============================================================================
# Saving
# =============================================================================

def save_lock_data(lock_name, group):
    out_dir = RESULT_ROOT / lock_name
    out_dir.mkdir(parents=True, exist_ok=True)

    skipped_path = out_dir / f"{lock_name}_skipped_subjects.csv"
    pd.DataFrame(group["skipped"]).to_csv(skipped_path, index=False)
    print(f"[OK] saved skipped: {skipped_path}")

    data_path = out_dir / f"{lock_name}_group_2x2_data.npz"
    np.savez_compressed(
        data_path,
        lock_name=np.array(lock_name),
        subjects=np.array(group["subjects"]),
        times=group["times"],
        data=group["data"],
        cell_order=np.array(CELL_ORDER),
        factor_A=np.array("difficulty"),
        factor_B=np.array("confidence"),
        condition_order=np.array("easy_low easy_high hard_low hard_high"),
        confidence_label_schema=np.array(utils.CS.CONFIDENCE_LABEL_SCHEMA),
        confidence_rule=np.array(utils.CS.CONFIDENCE_RULE),
        min_cell_n=np.array(MIN_CELL_N),
    )
    print(f"[OK] saved group data: {data_path}")


def save_effect_result(lock_name, effect_name, effect_label, times, result):
    out_dir = RESULT_ROOT / lock_name
    out_dir.mkdir(parents=True, exist_ok=True)

    F_obs = result["F_obs"]
    clusters = result["clusters"]
    cluster_p_values = result["cluster_p_values"]
    H0 = result["H0"]
    threshold = result["threshold"]

    npz_path = out_dir / f"{lock_name}_{effect_name}_cluster_F_result.npz"
    np.savez_compressed(
        npz_path,
        lock_name=np.array(lock_name),
        effect=np.array(effect_name),
        effect_label=np.array(effect_label),
        confidence_label_schema=np.array(utils.CS.CONFIDENCE_LABEL_SCHEMA),
        confidence_rule=np.array(utils.CS.CONFIDENCE_RULE),
        times=times,
        F_obs=F_obs,
        cluster_p_values=cluster_p_values,
        H0=H0,
        threshold=np.array(threshold),
        n_permutations=np.array(N_PERMUTATIONS),
        seed=np.array(SEED),
        alpha_cluster=np.array(ALPHA_CLUSTER),
    )
    print(f"[OK] saved effect npz: {npz_path}")

    cluster_df = cluster_to_ranges(
        clusters=clusters,
        cluster_p_values=cluster_p_values,
        times=times,
        alpha=ALPHA_CLUSTER,
    )

    cluster_path = out_dir / f"{lock_name}_{effect_name}_clusters.csv"
    cluster_df.to_csv(cluster_path, index=False)
    print(f"[OK] saved cluster table: {cluster_path}")

    if len(cluster_df) == 0:
        min_cluster_p = np.nan
        n_sig = 0
    else:
        min_cluster_p = float(cluster_df["cluster_p"].min())
        n_sig = int((cluster_df["cluster_p"] < ALPHA_CLUSTER).sum())

    return {
        "lock": lock_name,
        "effect": effect_name,
        "effect_label": effect_label,
        "threshold": float(threshold),
        "n_clusters": int(len(cluster_df)),
        "n_sig_clusters_p05": n_sig,
        "min_cluster_p": min_cluster_p,
    }


# =============================================================================
# Main
# =============================================================================

def analyze_lock(lock_name, lock_title):
    group = load_lock_data(lock_name)

    if len(group["subjects"]) < MIN_SUBJECTS:
        raise RuntimeError(
            f"Too few valid complete-cell subjects for {lock_name}: {len(group['subjects'])}"
        )

    save_lock_data(lock_name, group)

    lock_fig_dir = FIGURE_ROOT / lock_name
    lock_fig_dir.mkdir(parents=True, exist_ok=True)

    plot_four_condition_means(
        lock_title=lock_title,
        lock_name=lock_name,
        data=group["data"],
        times=group["times"],
        out_dir=lock_fig_dir,
    )

    summaries = []

    for effect, effect_label in EFFECTS.items():
        print("\n" + "-" * 80)
        print(f"[CLUSTER F] lock={lock_name}, effect={effect}: {effect_label}")
        print("-" * 80)

        result = run_cluster_f_test(
            data=group["data"],
            effect=effect,
        )

        summary = save_effect_result(
            lock_name=lock_name,
            effect_name=effect.replace(":", "_"),
            effect_label=effect_label,
            times=group["times"],
            result=result,
        )

        summary["n_subjects"] = len(group["subjects"])
        summary["subjects"] = ",".join(group["subjects"])
        summary["n_skipped"] = len(group["skipped"])

        summaries.append(summary)

        plot_effect_f(
            lock_title=lock_title,
            lock_name=lock_name,
            effect_name=effect.replace(":", "_"),
            effect_label=effect_label,
            times=group["times"],
            F_obs=result["F_obs"],
            clusters=result["clusters"],
            cluster_p_values=result["cluster_p_values"],
            threshold=result["threshold"],
            out_dir=lock_fig_dir,
        )

    return summaries


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    print("=" * 80)
    print("[START] group ERP 2x2 permutation cluster F")
    print(f"INPUT_ROOT: {INPUT_ROOT}")
    print(f"INPUT_PATTERN: {INPUT_PATTERN}")
    print(f"RESULT_ROOT: {RESULT_ROOT}")
    print(f"FIGURE_ROOT: {FIGURE_ROOT}")
    print(f"N_PERMUTATIONS: {N_PERMUTATIONS}")
    print(f"MIN_CELL_N: {MIN_CELL_N}")
    print("=" * 80)

    all_summaries = []

    for lock_name, lock_title in LOCKS.items():
        print("\n" + "#" * 80)
        print(f"[LOCK] {lock_name}: {lock_title}")
        print("#" * 80)

        try:
            summaries = analyze_lock(lock_name, lock_title)
            all_summaries.extend(summaries)

        except Exception as e:
            print(f"[ERROR] lock failed: {lock_name}")
            print(f"  error: {repr(e)}")
            all_summaries.append({
                "lock": lock_name,
                "error": repr(e),
            })

    summary_df = pd.DataFrame(all_summaries)
    summary_path = RESULT_ROOT / "group_erp_2x2_permutation_F_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"[OK] saved summary: {summary_path}")

    print("\n" + "=" * 80)
    print("[SUMMARY]")
    print(summary_df.to_string(index=False))
    print("=" * 80)

    print("[DONE] group ERP 2x2 permutation cluster F")


if __name__ == "__main__":
    main()
