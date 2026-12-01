# -*- coding: utf-8 -*-
"""Group cluster permutation for the abs2 > 1 sliding results produced by 19.0.

Input: results/decoding_idsess_abs2_gt1/subXX/
       subXX_{lock}_{target}_sliding_gateabs2_scores.npz
One subject's scores_mean is one observation; CV splits are never observations.
Default: s1/r1/s2 x acc1/acc2/w1. Missing/failed conditions are recorded and the
remaining conditions continue. Any failed condition gives a nonzero final exit.
Statistics are corrected across time within each condition, not across nine conditions.
Legacy results without preprocessing_schema are accepted with an audit warning,
assuming a user-confirmed common pipeline; they are not pooled with versioned results.
"""
import argparse
import re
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

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
INPUT_ROOT = PROJECT_ROOT / "results" / "decoding_idsess_abs2_gt1"
RESULT_ROOT = PROJECT_ROOT / "results" / "group_sliding_gateabs2_permutation_cluster"
FIGURE_ROOT = PROJECT_ROOT / "figures" / "group_sliding_gateabs2_permutation_cluster"

# 修改这些变量即可选择分析组合；单个值也可直接写成字符串。
load_data = ["s1", "r1", "s2"]
decode_type = ["acc1", "acc2", "w1"]
decode_method = "sliding"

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
GATE_RULE = "keep trials with abs2 > 1"


def subject_sort_key(subject_name):
    m = re.search(r"(\d+)", str(subject_name))
    if m:
        return int(m.group(1))
    return 999999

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

def _metadata_equal(left, right):
    array_keys = ("times", "baseline", "crop")
    return (
        all(np.array_equal(left[key], right[key]) for key in array_keys)
        and left["resample_hz"] == right["resample_hz"]
        and left["cv_description"] == right["cv_description"]
        and left["preprocessing_schema"] == right["preprocessing_schema"]
    )

def load_group_data(input_root, selected_load_data, selected_decode_type):
    """Read gated subject means, preserving audit records even with no valid input."""
    files, rejected = utils.discover_standard_results(
        input_root, selected_load_data, selected_decode_type, "sliding", "gateabs2_scores"
    )
    subjects, curves, skipped, metadata_warnings = [], [], [], []
    source_confidence_rules = []
    reference_meta = None
    for path in files:
        subject = path.name.split("_")[0]
        try:
            with np.load(path, allow_pickle=False) as bundle:
                required = ("scores_mean", "times", "baseline", "crop", "resample_hz",
                            "cv_description", "label_definition",
                            "gate_rule", "n_trials_before_gate", "n_trials_after_gate")
                missing = [key for key in required if key not in bundle.files]
                if missing:
                    raise ValueError(f"Missing required metadata: {missing}")
                if str(bundle["gate_rule"].item()) != GATE_RULE:
                    raise ValueError("gate_rule must be: " + GATE_RULE)
                before = float(bundle["n_trials_before_gate"].item())
                after = float(bundle["n_trials_after_gate"].item())
                if not (np.isfinite(before) and np.isfinite(after)
                        and before.is_integer() and after.is_integer() and 0 < after <= before):
                    raise ValueError("Invalid before/after gate trial counts")
                curve = np.asarray(bundle["scores_mean"], dtype=float)
                source_rule = str(np.asarray(bundle["label_definition"]).item()) if selected_decode_type == "w1" else ""
                if source_rule:
                    utils.confidence_auc_partition_rule(source_rule)
                meta = {key: np.asarray(bundle[key], dtype=float)
                        for key in ("times", "baseline", "crop")}
                meta.update(
                    resample_hz=float(bundle["resample_hz"].item()),
                    cv_description=str(bundle["cv_description"].item()),
                    # None means unknown, never the current pipeline's version.
                    preprocessing_schema=(str(bundle["preprocessing_schema"].item())
                                          if "preprocessing_schema" in bundle.files else None),
                )
            times = meta["times"]
            if times.ndim != 1 or times.size < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
                raise ValueError("times must be finite, increasing and contain at least two samples")
            if curve.shape != times.shape or not np.isfinite(curve).all() or np.any((curve < 0) | (curve > 1)):
                raise ValueError("scores_mean must be a finite 1D AUC curve matching times")
            for key in ("baseline", "crop"):
                window = meta[key]
                if window.shape != (2,) or not np.isfinite(window).all() or window[0] >= window[1]:
                    raise ValueError(f"Invalid {key} window")
            if not np.isfinite(meta["resample_hz"]) or meta["resample_hz"] <= 0:
                raise ValueError("Invalid resample_hz")
            schema = meta["preprocessing_schema"]
            if not meta["cv_description"].strip() or (schema is not None and not schema.strip()):
                raise ValueError("Empty CV/preprocessing metadata")
            if reference_meta is not None and not _metadata_equal(reference_meta, meta):
                raise ValueError("Time axis or preprocessing/CV metadata differ from group reference")
            if reference_meta is None:
                reference_meta = meta
            subjects.append(subject)
            curves.append(curve)
            source_confidence_rules.append(source_rule)
            if schema is None:
                reason = ("Missing preprocessing_schema: legacy result accepted under user-confirmed "
                          "common pipeline; version remains unknown. Other metadata checks still apply.")
                metadata_warnings.append({"subject": subject, "file": str(path), "reason": reason})
                print(f"[WARN] {subject}: {reason}")
            print(f"[OK] {subject}: {path}")
        except Exception as exc:
            skipped.append({"subject": subject, "file": str(path), "reason": repr(exc)})
            print(f"[SKIP] {subject}: {exc!r}")
    return {
        "subjects": subjects,
        "data": np.vstack(curves) if curves else np.empty((0, 0)),
        "times": reference_meta["times"] if reference_meta is not None else np.array([]),
        "skipped": skipped,
        "rejected": rejected,
        "source_confidence_rules": source_confidence_rules,
        "metadata_warnings": metadata_warnings,
        "preprocessing_schema": reference_meta["preprocessing_schema"] if reference_meta else None,
    }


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

    return pd.DataFrame(rows, columns=(
        "cluster_index", "cluster_p", "significant_p05", "start_index", "end_index",
        "start_time", "end_time", "n_timepoints",
    ))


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
        gate_rule=np.array(GATE_RULE),
        preprocessing_schema=np.array(group["preprocessing_schema"] or ""),
        preprocessing_schema_known=np.array(group["preprocessing_schema"] is not None),
        tail=np.array(TAIL),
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

def analyze_condition(condition, info, group):
    title = info["title"]
    result_dir = RESULT_ROOT / condition
    figure_dir = FIGURE_ROOT / condition

    result_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    included_path = result_dir / "included_subjects.csv"
    skipped_path = result_dir / "skipped_subjects.csv"
    rejected_path = result_dir / "rejected_subjects.csv"
    warnings_path = result_dir / "metadata_warnings.csv"
    pd.DataFrame(group["metadata_warnings"], columns=("subject", "file", "reason")).to_csv(
        warnings_path, index=False
    )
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
    print(f"[OK] saved metadata warnings: {warnings_path}")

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
        "n_metadata_warnings": len(group["metadata_warnings"]),
        "n_clusters": len(cluster_df),
        "n_sig_clusters_p05": n_sig,
        "min_cluster_p": min_p,
    }


# =============================================================================
# Main
# =============================================================================

def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=INPUT_ROOT)
    parser.add_argument("--load-data", nargs="+", default=load_data, choices=sorted(CS.LOCK_CONFIGS))
    parser.add_argument("--decode-type", nargs="+", default=decode_type, choices=("acc", "acc1", "acc2", "w1"))
    parser.add_argument("--decode-method", default=decode_method, choices=("sliding",))
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    if args.decode_method != "sliding":
        raise ValueError("20.0 only accepts sliding results")
    locks = [args.load_data] if isinstance(args.load_data, str) else args.load_data
    targets = [args.decode_type] if isinstance(args.decode_type, str) else args.decode_type
    selections = [(lock, target) for lock in dict.fromkeys(locks)
                  for target in dict.fromkeys(targets)]
    if not selections:
        raise ValueError("Select at least one lock and decoding target")
    for lock, target in selections:
        utils.resolve_decoding_request("sub0", lock, target, args.decode_method)
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"[START] group sliding, {GATE_RULE}")
    print(f"INPUT_ROOT: {args.input_root}\nRESULT_ROOT: {RESULT_ROOT}\nFIGURE_ROOT: {FIGURE_ROOT}")
    print(f"N_PERMUTATIONS: {N_PERMUTATIONS}; ALPHA: {ALPHA}; TAIL: {TAIL}")
    summaries = []
    for index, (lock, target) in enumerate(selections, start=1):
        condition = f"{lock}_{target}_sliding_gateabs2"
        info = {"title": f"{lock} {target} sliding | abs2 > 1", "lock": lock}
        print(f"\n[CONDITION {index}/{len(selections)}] {condition}")
        group = None
        try:
            group = load_group_data(args.input_root, lock, target)
            summary = analyze_condition(condition, info, group)
            summary["status"] = "done"
            print(f"[DONE] {condition}")
        except Exception as exc:
            summary = {"condition": condition, "title": info["title"],
                       "status": "error", "error": repr(exc)}
            if group is not None:
                summary.update(n_subjects=len(group["subjects"]),
                               subjects=",".join(group["subjects"]),
                               n_skipped=len(group["skipped"]),
                               n_metadata_warnings=len(group["metadata_warnings"]))
            print(f"[ERROR] {condition}: {exc!r}")
        summaries.append(summary)
        pd.DataFrame([summary]).to_csv(RESULT_ROOT / f"{condition}_summary.csv", index=False)
        # Refresh after every condition so a long/interrupted run retains progress.
        pd.DataFrame(summaries).to_csv(RESULT_ROOT / "gateabs2_sliding_summary.csv", index=False)
    print("\n[SUMMARY]\n" + pd.DataFrame(summaries).to_string(index=False))
    failed = [row["condition"] for row in summaries if row["status"] == "error"]
    if failed:
        raise RuntimeError("Failed conditions (others were processed): " + ", ".join(failed))
    print(f"[DONE] {len(summaries)} gateabs2 conditions")


if __name__ == "__main__":
    main()
