# -*- coding: utf-8 -*-
"""
group_sliding_permutation_cluster.py

Group-level cluster permutation test for sliding decoding.

Input
-----
Default input covers all nine standard conditions (s1/r1/s2 x acc1/acc2/w1):

    {subject}_{load_data}_{decode_type}_{decode_method}_scores.npz

The historical multi-condition bundles remain available with ``--legacy-all``.
Use ``--load-data r1 --decode-type acc1`` to analyze a single condition.

Analysis
--------
The default path loads the standard ``scores_mean`` and ``times`` keys.

Then performs group-level cluster permutation against chance:

    subject-level AUC - 0.5

Statistics unit
---------------
Subject is the statistical unit.

Output
------
../../../results/group_sliding_permutation_cluster/
../../../figures/group_sliding_permutation_cluster/

Significance display
--------------------
Significant cluster bars are shown as yellow horizontal lines.
"""

import argparse
import re
import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from group_plot_style import style_sliding_axis, save_sliding_figure, sliding_figure_path

from mne.stats import permutation_cluster_1samp_test

import common_settings as CS
import utils


# =============================================================================
# Paths
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]

INPUT_ROOT = PROJECT_ROOT / "results" / "decoding_idsess"

RESULT_ROOT = PROJECT_ROOT / "results" / "group_sliding_permutation_cluster"
FIGURE_ROOT = PROJECT_ROOT / "figures" / "group_sliding_permutation_cluster"

RESULT_ROOT.mkdir(parents=True, exist_ok=True)
FIGURE_ROOT.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Parameters
# =============================================================================

CHANCE_LEVEL = 0.5
ALPHA = 0.05

N_PERMUTATIONS = 5000
RANDOM_STATE = 12345

TAIL = 1
N_JOBS = 1
MIN_SUBJECTS = 3

SAVE_SVG = False

SIG_COLOR = "yellow"
SIG_LINEWIDTH = 4

# 默认遍历全部组合；也可以缩减列表，或直接写一个字符串（如 "r1"）。
load_data = ["s1", "r1", "s2"]
decode_type = ["acc1", "acc2", "w1"]
decode_method = "sliding"


# =============================================================================
# Conditions
# =============================================================================

CONDITIONS = {
    "t1_resp_conf_all_trials": {
        "lock": "r1",
        "title": "Task1Resp Confidence all trials",
        "time_key": "times_t1_resp",
    },
    "t1_resp_conf_correct_trials": {
        "lock": "r1",
        "title": "Task1Resp Confidence correct trials only, acc1 correct",
        "time_key": "times_t1_resp",
    },
    "t1_resp_accuracy_all_trials": {
        "lock": "r1",
        "title": "Task1Resp Accuracy acc1",
        "time_key": "times_t1_resp",
    },
    "t2_stim_conf_all_trials": {
        "lock": "s2",
        "title": "Task2Stim Confidence all trials",
        "time_key": "times_t2_stim",
    },
    "t2_stim_conf_correct_trials": {
        "lock": "s2",
        "title": "Task2Stim Confidence correct trials only, acc1 correct",
        "time_key": "times_t2_stim",
    },
    "t2_stim_accuracy_all_trials": {
        "lock": "s2",
        "title": "Task2Stim Accuracy acc1",
        "time_key": "times_t2_stim",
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


def find_input_files():
    pattern = str(INPUT_ROOT / "*" / "*_Task1Resp_Task2Stim_Confidence_Accuracy_scores.npz")
    files = sorted(glob.glob(pattern))

    def sort_key(path):
        sub = Path(path).parent.name
        return subject_sort_key(sub)

    files = sorted(files, key=sort_key)
    return [Path(f) for f in files]


def load_npz(path):
    return np.load(path, allow_pickle=True)


def npz_get_scalar(d, key, default=None):
    if key not in d.files:
        return default

    x = d[key]

    try:
        if np.ndim(x) == 0:
            return x.item()
        if len(x) == 1:
            return x[0].item() if hasattr(x[0], "item") else x[0]
    except Exception:
        pass

    return x


def status_is_done(d, condition):
    key = f"{condition}_status"

    if key not in d.files:
        return False

    status = npz_get_scalar(d, key, default="")
    status = str(status).strip().lower()

    return status in ["done", "ok", "success"]


def get_subject_from_path(path):
    return Path(path).parent.name


def times_match(t1, t2, tol=1e-8):
    if t1 is None or t2 is None:
        return False
    if len(t1) != len(t2):
        return False
    return np.allclose(t1, t2, atol=tol, rtol=0)


def sem_across_subjects(x):
    x = np.asarray(x, dtype=float)
    if x.shape[0] <= 1:
        return np.full(x.shape[1], np.nan)
    return np.nanstd(x, axis=0, ddof=1) / np.sqrt(x.shape[0])


def save_figure(fig, path_base):
    path_base = Path(path_base)
    path_base.parent.mkdir(parents=True, exist_ok=True)

    png_path = path_base.with_suffix(".png")
    png_path = sliding_figure_path(png_path)
    save_sliding_figure(fig, png_path, dpi=300)
    print(f"[OK] saved figure: {png_path}")

    if SAVE_SVG:
        svg_path = path_base.with_suffix(".svg")
        svg_path = sliding_figure_path(svg_path)
        save_sliding_figure(fig, svg_path)
        print(f"[OK] saved figure: {svg_path}")


# =============================================================================
# Loading
# =============================================================================

def load_group_data(condition, time_key):
    files = find_input_files()

    print("=" * 80)
    print(f"[LOAD] {condition}")
    print(f"input files: {len(files)}")
    print("=" * 80)

    subjects = []
    curves = []
    skipped = []
    reference_times = None

    score_key = f"{condition}_scores_mean"

    for f in files:
        sub = get_subject_from_path(f)

        try:
            d = load_npz(f)

            if not status_is_done(d, condition):
                status = npz_get_scalar(d, f"{condition}_status", default="missing")
                msg = f"status not done: {status}"
                raise RuntimeError(msg)

            if score_key not in d.files:
                raise KeyError(f"missing key: {score_key}")

            if time_key not in d.files:
                raise KeyError(f"missing key: {time_key}")

            curve = np.asarray(d[score_key], dtype=float)
            times = np.asarray(d[time_key], dtype=float)

            if curve.ndim != 1:
                raise RuntimeError(f"{score_key} should be 1D, got shape={curve.shape}")

            if times.ndim != 1:
                raise RuntimeError(f"{time_key} should be 1D, got shape={times.shape}")

            if len(curve) != len(times):
                raise RuntimeError(
                    f"curve/time length mismatch: curve={len(curve)}, times={len(times)}"
                )

            if not np.all(np.isfinite(curve)):
                raise RuntimeError("curve contains NaN or inf")

            if reference_times is None:
                reference_times = times.copy()
            else:
                if not times_match(reference_times, times):
                    raise RuntimeError("time vector does not match group reference")

            subjects.append(sub)
            curves.append(curve)
            source_confidence_rules.append(source_rule)

            print(f"[OK] {sub}")

        except Exception as e:
            skipped.append({
                "subject": sub,
                "file": str(f),
                "reason": repr(e),
            })
            print(f"[SKIP] {sub}: {repr(e)}")

    if len(subjects) == 0:
        raise RuntimeError(f"No valid subject curves for {condition}")

    data = np.vstack(curves)

    print(f"[INFO] valid subjects: {len(subjects)}")
    print(f"[INFO] subjects: {subjects}")
    print(f"[INFO] data shape: {data.shape}")

    return {
        "subjects": subjects,
        "data": data,
        "times": reference_times,
        "skipped": skipped,
        "rejected": {},
    }


def _metadata_equal(left, right):
    array_keys = ("times", "baseline", "crop")
    return (
        all(np.array_equal(left[key], right[key]) for key in array_keys)
        and left["resample_hz"] == right["resample_hz"]
        and left["cv_description"] == right["cv_description"]
        and left["preprocessing_schema"] == right["preprocessing_schema"]
    )


def load_standard_group_data(input_root, selected_load_data, selected_decode_type, selected_decode_method):
    """Load exactly one standard sliding result per subject."""
    files, rejected = utils.discover_standard_results(
        input_root,
        selected_load_data,
        selected_decode_type,
        selected_decode_method,
        "scores",
    )
    subjects = []
    curves = []
    skipped = []
    reference_meta = None
    source_confidence_rules = []

    for path in files:
        subject = path.name.split("_")[0]
        try:
            with np.load(path, allow_pickle=False) as bundle:
                subject = str(np.asarray(bundle["sub"]).item())
                required = (
                    "scores_mean", "times", "baseline", "crop",
                    "resample_hz", "cv_description", "preprocessing_schema", "label_definition",
                )
                missing = [key for key in required if key not in bundle.files]
                if missing:
                    raise KeyError(f"缺少字段: {missing}")
                curve = np.asarray(bundle["scores_mean"], dtype=float)
                source_rule = str(np.asarray(bundle["label_definition"]).item()) if selected_decode_type == "w1" else ""
                if source_rule:
                    utils.confidence_auc_partition_rule(source_rule)
                meta = {
                    "times": np.asarray(bundle["times"], dtype=float),
                    "baseline": np.asarray(bundle["baseline"], dtype=float),
                    "crop": np.asarray(bundle["crop"], dtype=float),
                    "resample_hz": float(np.asarray(bundle["resample_hz"]).item()),
                    "cv_description": str(np.asarray(bundle["cv_description"]).item()),
                    "preprocessing_schema": str(np.asarray(bundle["preprocessing_schema"]).item()),
                }
            if curve.ndim != 1:
                raise ValueError(f"scores_mean 必须是一维，收到 {curve.shape}")
            if len(curve) != len(meta["times"]):
                raise ValueError("scores_mean 与 times 长度不一致")
            if not np.all(np.isfinite(curve)):
                raise ValueError("scores_mean 包含 NaN 或 inf")
            if reference_meta is not None and not _metadata_equal(reference_meta, meta):
                raise ValueError("时间或预处理/CV 元数据不一致")
            if reference_meta is None:
                reference_meta = meta
            subjects.append(subject)
            curves.append(curve)
            source_confidence_rules.append(source_rule)
            print(f"[OK] {subject}: {path}")
        except Exception as exc:
            skipped.append({
                "subject": subject,
                "file": str(path),
                "reason": repr(exc),
            })
            print(f"[SKIP] {path}: {exc!r}")

    if not subjects:
        raise RuntimeError("No valid standard sliding results")
    return {
        "subjects": subjects,
        "data": np.vstack(curves),
        "times": reference_meta["times"],
        "skipped": skipped,
        "rejected": rejected,
        "source_confidence_rules": source_confidence_rules,
    }


# =============================================================================
# Cluster permutation
# =============================================================================

def run_cluster_permutation(data):
    X = np.asarray(data, dtype=float) - CHANCE_LEVEL

    if X.ndim != 2:
        raise RuntimeError(f"cluster input should be 2D, got shape={X.shape}")

    if X.shape[0] < MIN_SUBJECTS:
        raise RuntimeError(f"Too few subjects: {X.shape[0]}")

    T_obs, clusters, cluster_p_values, H0 = permutation_cluster_1samp_test(
        X,
        n_permutations=N_PERMUTATIONS,
        threshold=None,
        tail=TAIL,
        out_type="indices",
        seed=RANDOM_STATE,
        n_jobs=N_JOBS,
        verbose=True,
    )

    return T_obs, clusters, cluster_p_values, H0


def cluster_indices_to_1d_idx(cluster, n_times):
    if isinstance(cluster, tuple):
        idx = np.asarray(cluster[0])
    else:
        idx = np.where(np.asarray(cluster))[0]

    idx = np.asarray(idx, dtype=int)
    idx = idx[(idx >= 0) & (idx < n_times)]
    idx = np.unique(idx)

    return idx


def cluster_to_table(clusters, cluster_p_values, times):
    rows = []
    n_times = len(times)

    for i, clu in enumerate(clusters):
        idx = cluster_indices_to_1d_idx(clu, n_times)

        if idx.size == 0:
            continue

        p = float(cluster_p_values[i])

        rows.append({
            "cluster_index": int(i),
            "cluster_p": p,
            "significant_p05": int(p < ALPHA),
            "start_index": int(idx.min()),
            "end_index": int(idx.max()),
            "start_time": float(times[idx.min()]),
            "end_time": float(times[idx.max()]),
            "n_timepoints": int(idx.size),
        })

    return pd.DataFrame(rows)


# =============================================================================
# Plotting
# =============================================================================

def plot_condition(condition, title, group, T_obs, clusters, cluster_p_values, out_dir, *, lock=None):
    data = group["data"]
    times = group["times"]
    subjects = group["subjects"]

    mean_auc = np.nanmean(data, axis=0)
    sem_auc = sem_across_subjects(data)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        times,
        mean_auc,
        linewidth=2,
        color="black",
        label=f"Group mean AUC (n={len(subjects)})",
    )

    ax.fill_between(
        times,
        mean_auc - sem_auc,
        mean_auc + sem_auc,
        alpha=0.25,
    )

    ax.axhline(CHANCE_LEVEL, color="black", linestyle="--", linewidth=1, label="chance")
    ax.axvline(0, color="black", linestyle="--", linewidth=1)

    ymin = min(float(np.nanmin(mean_auc - sem_auc)), CHANCE_LEVEL) - 0.02
    ymax = max(float(np.nanmax(mean_auc + sem_auc)), CHANCE_LEVEL) + 0.03
    ax.set_ylim(ymin, ymax)

    sig_y = ymax - 0.01
    first_sig = True

    for clu, pval in zip(clusters, cluster_p_values):
        if pval >= ALPHA:
            continue

        idx = cluster_indices_to_1d_idx(clu, len(times))

        if idx.size == 0:
            continue

        ax.plot(
            [times[idx.min()], times[idx.max()]],
            [sig_y, sig_y],
            color=SIG_COLOR,
            linewidth=SIG_LINEWIDTH,
            solid_capstyle="butt",
            label="cluster permutation p < 0.05" if first_sig else None,
            zorder=10,
        )

        first_sig = False

    ax.set_title(f"{title}\nGroup cluster permutation test")
    style_sliding_axis(
        ax, times, lock=lock, metric="AUC", title=title,
        legend_kwargs={"fontsize": 9},
    )

    fig.tight_layout()

    save_figure(fig, Path(out_dir) / f"{condition}_group_cluster_perm")
    plt.close(fig)


# =============================================================================
# Saving
# =============================================================================

def save_group_npz(condition, group, T_obs, clusters, cluster_p_values, H0, out_dir):
    out_path = Path(out_dir) / f"{condition}_group_cluster_perm.npz"

    data = group["data"]
    times = group["times"]
    subjects = group["subjects"]

    np.savez_compressed(
        out_path,
        condition=np.array(condition),
        subjects=np.array(subjects),
        source_confidence_rules=np.asarray(group.get("source_confidence_rules", [])),
        times=times,
        data=data,
        mean_auc=np.nanmean(data, axis=0),
        sem_auc=sem_across_subjects(data),
        chance=np.array(CHANCE_LEVEL),
        alpha=np.array(ALPHA),
        n_permutations=np.array(N_PERMUTATIONS),
        random_state=np.array(RANDOM_STATE),
        T_obs=T_obs,
        cluster_p_values=cluster_p_values,
        H0=H0,
    )

    print(f"[OK] saved group npz: {out_path}")


def save_timepoint_csv(condition, group, T_obs, out_dir):
    data = group["data"]
    times = group["times"]

    df = pd.DataFrame({
        "time": times,
        "mean_auc": np.nanmean(data, axis=0),
        "sem_auc": sem_across_subjects(data),
        "T_obs": T_obs,
        "n_subjects": data.shape[0],
    })

    out_path = Path(out_dir) / f"{condition}_timepoint_T_obs.csv"
    df.to_csv(out_path, index=False)
    print(f"[OK] saved timepoint csv: {out_path}")


# =============================================================================
# Main condition
# =============================================================================

def analyze_condition(condition, info, group=None):
    title = info["title"]
    time_key = info["time_key"]

    if group is None:
        group = load_group_data(condition, time_key)

    result_dir = RESULT_ROOT / condition
    figure_dir = FIGURE_ROOT / condition

    result_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    included_path = result_dir / "included_subjects.csv"
    skipped_path = result_dir / "skipped_subjects.csv"
    rejected_path = result_dir / "rejected_subjects.csv"
    pd.DataFrame({"subject": group["subjects"], "source_confidence_rule": group.get("source_confidence_rules", [""] * len(group["subjects"]))}).to_csv(included_path, index=False)
    pd.DataFrame(group["skipped"], columns=("subject", "file", "reason")).to_csv(
        skipped_path, index=False
    )
    pd.DataFrame(
        [
            {"subject": subject, "reason": reason}
            for subject, reason in sorted(
                group.get("rejected", {}).items(), key=lambda item: subject_sort_key(item[0])
            )
        ],
        columns=("subject", "reason"),
    ).to_csv(rejected_path, index=False)
    print(f"[OK] saved included subjects: {included_path}")
    print(f"[OK] saved skipped subjects: {skipped_path}")
    print(f"[OK] saved rejected subjects: {rejected_path}")

    if len(group["subjects"]) < MIN_SUBJECTS:
        raise RuntimeError(
            f"Too few subjects for {condition}: {len(group['subjects'])}"
        )

    T_obs, clusters, cluster_p_values, H0 = run_cluster_permutation(group["data"])

    cluster_df = cluster_to_table(
        clusters=clusters,
        cluster_p_values=cluster_p_values,
        times=group["times"],
    )

    cluster_path = result_dir / f"{condition}_clusters.csv"
    cluster_df.to_csv(cluster_path, index=False)
    print(f"[OK] saved clusters csv: {cluster_path}")

    save_timepoint_csv(
        condition=condition,
        group=group,
        T_obs=T_obs,
        out_dir=result_dir,
    )

    save_group_npz(
        condition=condition,
        group=group,
        T_obs=T_obs,
        clusters=clusters,
        cluster_p_values=cluster_p_values,
        H0=H0,
        out_dir=result_dir,
    )

    plot_condition(
        condition=condition,
        title=title,
        group=group,
        T_obs=T_obs,
        clusters=clusters,
        cluster_p_values=cluster_p_values,
        out_dir=figure_dir,
        lock=info.get("lock"),
    )

    n_sig = int((cluster_df["cluster_p"] < ALPHA).sum()) if len(cluster_df) else 0
    min_p = float(cluster_df["cluster_p"].min()) if len(cluster_df) else np.nan

    return {
        "condition": condition,
        "title": title,
        "n_subjects": len(group["subjects"]),
        "subjects": ",".join(group["subjects"]),
        "n_skipped": len(group["skipped"]),
        "n_clusters": len(cluster_df),
        "n_sig_clusters_p05": n_sig,
        "min_cluster_p": min_p,
    }


# =============================================================================
# Main
# =============================================================================

def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Group cluster permutation for standard sliding conditions (default: all nine)."
    )
    parser.add_argument("--input-root", type=Path, default=INPUT_ROOT)
    parser.add_argument("--load-data", nargs="+", default=load_data, choices=sorted(CS.LOCK_CONFIGS))
    parser.add_argument("--decode-type", nargs="+", default=decode_type, choices=sorted(CS.VALID_DECODE_TYPES))
    parser.add_argument("--decode-method", default=decode_method, choices=sorted(CS.VALID_DECODE_METHODS))
    parser.add_argument(
        "--legacy-all", action="store_true",
        help="Read the historical multi-condition result bundle.",
    )
    return parser

def main():
    args = build_arg_parser().parse_args()
    if args.decode_method != "sliding":
        raise ValueError("5.0 only accepts decode_method='sliding'.")
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    print("=" * 80)
    print("[START] group sliding cluster permutation")
    print(f"INPUT_ROOT:  {INPUT_ROOT if args.legacy_all else args.input_root}")
    print(f"RESULT_ROOT: {RESULT_ROOT}")
    print(f"FIGURE_ROOT: {FIGURE_ROOT}")
    print(f"N_PERMUTATIONS: {N_PERMUTATIONS}")
    print(f"ALPHA: {ALPHA}")
    print("=" * 80)

    summaries = []

    if not args.legacy_all:
        locks = [args.load_data] if isinstance(args.load_data, str) else args.load_data
        targets = [args.decode_type] if isinstance(args.decode_type, str) else args.decode_type
        selections = [(lock, target) for lock in dict.fromkeys(locks)
                      for target in dict.fromkeys(targets)]
        # Validate every selection before producing any output.
        for lock, target in selections:
            utils.resolve_decoding_request("sub0", lock, target, args.decode_method)
        for index, (lock, target) in enumerate(selections, start=1):
            condition = utils.build_decoding_core_name(
                "group", lock, target, args.decode_method
            )[len("group_"):]
            info = {"title": f"{lock} {target} {args.decode_method}", "time_key": "times", "lock": lock}
            print(f"\n[CONDITION {index}/{len(selections)}] {condition}")
            try:
                group = load_standard_group_data(args.input_root, lock, target, args.decode_method)
                summary = analyze_condition(condition, info, group=group)
                summary["status"] = "done"
                print(f"[DONE] standard condition: {condition}")
            except Exception as exc:
                summary = {"condition": condition, "title": info["title"],
                           "status": "error", "error": repr(exc)}
                print(f"[ERROR] {condition}: {exc!r}")
            summaries.append(summary)
            pd.DataFrame([summary]).to_csv(
                RESULT_ROOT / f"{condition}_summary.csv", index=False
            )
        summary_df = pd.DataFrame(summaries)
        summary_path = RESULT_ROOT / "standard_sliding_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"\n[SUMMARY]\n{summary_df.to_string(index=False)}")
        print(f"[OK] saved summary: {summary_path}")
        failed = [row["condition"] for row in summaries if row["status"] == "error"]
        if failed:
            raise RuntimeError(f"Failed conditions (remaining conditions were processed): {', '.join(failed)}")
        print(f"[DONE] {len(summaries)} standard conditions")
        return

    for condition, info in CONDITIONS.items():
        print("\n" + "#" * 80)
        print(f"[CONDITION] {condition}: {info['title']}")
        print("#" * 80)

        try:
            summary = analyze_condition(condition, info)
            summaries.append(summary)
            print(f"[DONE] condition: {condition}")

        except Exception as e:
            print(f"[ERROR] condition failed: {condition}")
            print(f"  error: {repr(e)}")
            summaries.append({
                "condition": condition,
                "title": info["title"],
                "error": repr(e),
            })

    summary_df = pd.DataFrame(summaries)

    summary_path = RESULT_ROOT / "group_sliding_permutation_cluster_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"[OK] saved summary: {summary_path}")

    print("\n" + "=" * 80)
    print("[SUMMARY]")
    print(summary_df.to_string(index=False))
    print("=" * 80)

    print("[DONE] group sliding cluster permutation")


if __name__ == "__main__":
    main()
