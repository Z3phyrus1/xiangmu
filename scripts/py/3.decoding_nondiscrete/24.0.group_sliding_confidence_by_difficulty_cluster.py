# -*- coding: utf-8 -*-
"""Group ROC-AUC for 23.0 confidence-by-difficulty sliding; one mean curve per subject."""

import re
from collections import Counter
import glob
import warnings
from pathlib import Path

from group_plot_style import style_sliding_axis, save_sliding_figure, sliding_figure_path
import numpy as np
import pandas as pd
import utils
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mne.stats import permutation_cluster_1samp_test


SCRIPT_DIR = Path(__file__).resolve().parent

def resolve_project_root(script_dir):
    # Server layout follows the reference scripts, where the file lives deep
    # enough that parents[2] is the project root. The fallback only makes the
    # script importable for local verification when copied to a shallow folder.
    parents = script_dir.parents
    return parents[2] if len(parents) > 2 else script_dir

PROJECT_ROOT = resolve_project_root(SCRIPT_DIR)

INPUT_ROOT = PROJECT_ROOT / "results" / "decoding_confidence_by_difficulty_nondiscrete"
RESULT_ROOT = PROJECT_ROOT / "results" / "group_sliding_confidence_by_difficulty_cluster_nondiscrete"
FIGURE_ROOT = PROJECT_ROOT / "figures" / "group_sliding_confidence_by_difficulty_cluster_nondiscrete"

RESULT_ROOT.mkdir(parents=True, exist_ok=True)
FIGURE_ROOT.mkdir(parents=True, exist_ok=True)

CHANCE_LEVEL = 0.5
AUC_YLIM = (0.45, 0.65)
ALPHA = 0.05
N_PERMUTATIONS = 5000
RANDOM_STATE = 12345
TAIL = 1
N_JOBS = 1
MIN_SUBJECTS = 3
SAVE_SVG = False
SIG_COLOR = "yellow"
SIG_LINEWIDTH = 4

CONDITIONS = {'t1_resp_conf_all': {'title': 'R1 confidence all', 'time_key': 'times_t1_resp'}, 't1_resp_conf_easy': {'title': 'R1 confidence easy', 'time_key': 'times_t1_resp'}, 't1_resp_conf_hard': {'title': 'R1 confidence hard', 'time_key': 'times_t1_resp'}, 't2_stim_conf_all': {'title': 'S2 confidence all', 'time_key': 'times_t2_stim'}, 't2_stim_conf_easy': {'title': 'S2 confidence easy', 'time_key': 'times_t2_stim'}, 't2_stim_conf_hard': {'title': 'S2 confidence hard', 'time_key': 'times_t2_stim'}}


def subject_sort_key(subject_name):
    m = re.search(r"(\d+)", str(subject_name))
    return int(m.group(1)) if m else 999999


def find_input_files():
    pattern = str(
        INPUT_ROOT
        / "*"
        / "*_confidence_by_difficulty_scores_nondiscrete.npz"
    )
    files = sorted(glob.glob(pattern))
    return sorted(
        [Path(f) for f in files],
        key=lambda path: subject_sort_key(path.parent.name),
    )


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
    status = str(npz_get_scalar(d, key, default="")).strip().lower()
    return status in ["done", "ok", "success"]


class NoValidSubjectCurvesError(RuntimeError):
    def __init__(self,condition,skipped,rejected=None):
        rejected=rejected or {}
        self.subject_audit=[dict(row,status='rejected' if row['subject'] in rejected else 'skipped')
                            for row in skipped]
        counts=Counter(row['reason'] for row in skipped)
        detail='; '.join(f'{n} x {reason}' for reason,n in counts.most_common(3))
        super().__init__(f'No valid subject curves for {condition}; {detail or "no candidate files"}')


def get_subject_from_path(path):
    return Path(path).name.split("_")[0]


def times_match(t1, t2, tol=1e-8):
    if t1 is None or t2 is None or len(t1) != len(t2):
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
    png_path = path_base.with_name(path_base.name + "_nondiscrete.png")
    png_path = sliding_figure_path(png_path)
    save_sliding_figure(fig, png_path, dpi=300)
    print(f"[OK] saved figure: {png_path}")
    if SAVE_SVG:
        svg_path = path_base.with_name(path_base.name + "_nondiscrete.svg")
        svg_path = sliding_figure_path(svg_path)
        save_sliding_figure(fig, svg_path)
        print(f"[OK] saved figure: {svg_path}")


def load_group_data(condition, time_key):
    files, rejected = utils.discover_specialized_results(INPUT_ROOT, "confidence_by_difficulty_scores")

    print("=" * 80)
    print(f"[LOAD] {condition}")
    print(f"input files: {len(files)}")
    print("=" * 80)

    subjects = []
    curves = []
    skipped = [{"subject": subject, "file": "", "reason": reason}
               for subject, reason in rejected.items()]
    reference_times = None
    reference_metadata = None
    score_key = f"{condition}_scores_mean"

    for f in files:
        sub = get_subject_from_path(f)
        d = None
        try:
            d = load_npz(f)
            meta = utils.specialized_metadata(d, ("metric", "chance_level", "logreg_c", "model_json", "difficulty_rule", "difficulty_threshold", "fit_par_model"))
            if reference_metadata is not None and not utils.matching_metadata(reference_metadata, meta):
                raise ValueError("analysis/preprocessing metadata differs from group reference")


            if not status_is_done(d, condition):
                status = npz_get_scalar(d, f"{condition}_status", default="missing")
                message = npz_get_scalar(d, f"{condition}_message", default="no saved message")
                raise RuntimeError(f"status not done: {status}; {message}")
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

            if not np.isfinite(times).all():
                raise ValueError("time vector contains NaN/inf")
            if reference_times is None:
                reference_times = times.copy()
            elif not times_match(reference_times, times):
                raise RuntimeError("time vector does not match group reference")

            if reference_metadata is None:
                reference_metadata = meta
            subjects.append(sub)
            curves.append(curve)
            print(f"[OK] {sub}")

        except Exception as e:
            skipped.append({
                "subject": sub,
                "file": str(f),
                "reason": repr(e),
            })
            print(f"[SKIP] {sub}: {repr(e)}")
        finally:
            if d is not None and hasattr(d,"close"):
                d.close()

    if len(subjects) == 0:
        raise NoValidSubjectCurvesError(condition,skipped,rejected)

    data = np.vstack(curves)
    print(f"[INFO] valid subjects: {len(subjects)}")
    print(f"[INFO] subjects: {subjects}")
    print(f"[INFO] data shape: {data.shape}")

    return {
        "subjects": subjects,
        "data": data,
        "times": reference_times,
        "skipped": skipped,
        "rejected": [{"subject": sub, "reason": reason} for sub, reason in rejected.items()],
    }


def run_cluster_permutation(data):
    X = np.asarray(data, dtype=float) - CHANCE_LEVEL
    if X.ndim != 2:
        raise RuntimeError(f"cluster input should be 2D, got shape={X.shape}")
    if X.shape[0] < MIN_SUBJECTS:
        raise RuntimeError(f"Too few subjects: {X.shape[0]}")
    if not np.all(np.isfinite(X)):
        raise RuntimeError("cluster input contains NaN or inf")

    return permutation_cluster_1samp_test(
        X,
        n_permutations=N_PERMUTATIONS,
        threshold=None,
        tail=TAIL,
        out_type="indices",
        seed=RANDOM_STATE,
        n_jobs=N_JOBS,
        verbose=True,
    )


def cluster_indices_to_1d_idx(cluster, n_times):
    """Convert MNE 1D cluster outputs to integer time indices.

    Supports ``(slice(...),)``, ``(integer_indices,)``, and boolean masks so
    results remain compatible across MNE versions and ``out_type`` settings.
    """
    component = cluster[0] if isinstance(cluster, tuple) else cluster

    if isinstance(component, slice):
        start, stop, step = component.indices(n_times)
        return np.arange(start, stop, step, dtype=int)

    arr = np.asarray(component)
    if arr.dtype == bool:
        arr = arr.squeeze()
        if arr.shape != (n_times,):
            return np.array([], dtype=int)
        return np.flatnonzero(arr)

    idx = np.asarray(arr, dtype=int).ravel()
    idx = idx[(idx >= 0) & (idx < n_times)]
    return np.unique(idx)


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


def plot_condition(condition, title, group, clusters, cluster_p_values, out_dir):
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
    ax.fill_between(times, mean_auc - sem_auc, mean_auc + sem_auc, alpha=0.25)
    ax.axhline(CHANCE_LEVEL, color="black", linestyle="--", linewidth=1, label=f"AUC = {CHANCE_LEVEL:g}")
    ax.axvline(0, color="black", linestyle="--", linewidth=1)

    ymin, ymax = AUC_YLIM
    ax.set_ylim(ymin, ymax)

    sig_y = ymax - 0.015
    first_sig = True
    for clu, pval in zip(clusters, cluster_p_values):
        if float(pval) >= ALPHA:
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
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("AUC")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=9)
    time_key = CONDITIONS.get(condition, {}).get("time_key")
    lock = {"times_t1_resp": "r1", "times_t2_stim": "s2"}.get(time_key)
    style_sliding_axis(
        ax, times, lock=lock, metric=ax.get_ylabel(), title=f"{condition} {title}",
        legend_kwargs={"fontsize": 9},
    )
    fig.tight_layout()
    save_figure(fig, Path(out_dir) / f"{condition}_group_cluster_perm")
    plt.close(fig)


def save_group_npz(condition, group, T_obs, cluster_p_values, H0, out_dir):
    out_path = Path(out_dir) / f"{condition}_group_cluster_perm_nondiscrete.npz"
    data = group["data"]
    np.savez_compressed(
        out_path,
        condition=np.array(condition),
        subjects=np.array(group["subjects"]),
        times=group["times"],
        data=data,
        mean_auc=np.nanmean(data, axis=0),
        sem_auc=sem_across_subjects(data),
        metric=np.array("roc_auc"),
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
    df = pd.DataFrame({
        "time": group["times"],
        "mean_auc": np.nanmean(data, axis=0),
        "sem_auc": sem_across_subjects(data),
        "T_obs": T_obs,
        "n_subjects": data.shape[0],
    })
    out_path = Path(out_dir) / f"{condition}_timepoint_T_obs_nondiscrete.csv"
    df.to_csv(out_path, index=False)
    print(f"[OK] saved timepoint csv: {out_path}")


def analyze_condition(condition, info):
    group = load_group_data(condition, info["time_key"])
    if len(group["subjects"]) < MIN_SUBJECTS:
        raise RuntimeError(
            f"Too few subjects for {condition}: {len(group['subjects'])}"
        )

    result_dir = RESULT_ROOT / condition
    figure_dir = FIGURE_ROOT / condition
    result_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({"subject": group["subjects"]}).to_csv(result_dir / "included_subjects_nondiscrete.csv", index=False)
    pd.DataFrame(group["skipped"], columns=["subject", "file", "reason"]).to_csv(
        result_dir / "skipped_subjects_nondiscrete.csv", index=False)
    pd.DataFrame(group["rejected"], columns=["subject", "reason"]).to_csv(
        result_dir / "rejected_subjects_nondiscrete.csv", index=False)
    skipped_path = result_dir / f"{condition}_skipped_subjects_nondiscrete.csv"
    pd.DataFrame(group["skipped"]).to_csv(skipped_path, index=False)
    print(f"[OK] saved skipped subjects: {skipped_path}")

    T_obs, clusters, cluster_p_values, H0 = run_cluster_permutation(group["data"])
    cluster_df = cluster_to_table(clusters, cluster_p_values, group["times"])

    cluster_path = result_dir / f"{condition}_clusters_nondiscrete.csv"
    cluster_df.to_csv(cluster_path, index=False)
    print(f"[OK] saved clusters csv: {cluster_path}")

    save_timepoint_csv(condition, group, T_obs, result_dir)
    save_group_npz(condition, group, T_obs, cluster_p_values, H0, result_dir)
    plot_condition(
        condition,
        info["title"],
        group,
        clusters,
        cluster_p_values,
        figure_dir,
    )

    n_sig = int((cluster_df["cluster_p"] < ALPHA).sum()) if len(cluster_df) else 0
    min_p = float(cluster_df["cluster_p"].min()) if len(cluster_df) else np.nan
    return {
        "condition": condition,
        "title": info["title"],
        "n_subjects": len(group["subjects"]),
        "subjects": ",".join(group["subjects"]),
        "n_skipped": len(group["skipped"]),
        "n_clusters": len(cluster_df),
        "n_sig_clusters_p05": n_sig,
        "min_cluster_p": min_p,
    }


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    print("=" * 80)
    print("[START] group sliding confidence-by-difficulty AUC cluster permutation")
    print(f"INPUT_ROOT:  {INPUT_ROOT}")
    print(f"RESULT_ROOT: {RESULT_ROOT}")
    print(f"FIGURE_ROOT: {FIGURE_ROOT}")
    print(f"N_PERMUTATIONS: {N_PERMUTATIONS}")
    print(f"CHANCE_LEVEL: {CHANCE_LEVEL}")
    print("=" * 80)

    summaries = []
    failed = 0
    for condition, info in CONDITIONS.items():
        print("\n" + "#" * 80)
        print(f"[CONDITION] {condition}: {info['title']}")
        print("#" * 80)
        try:
            summary = analyze_condition(condition, info)
            summaries.append(summary)
            print(f"[DONE] condition: {condition}")
        except Exception as e:
            failed += 1
            if hasattr(e,'subject_audit'):
                result_dir=RESULT_ROOT/condition
                result_dir.mkdir(parents=True,exist_ok=True)
                audit=pd.DataFrame(e.subject_audit,columns=['status','subject','file','reason'])
                for status in ('skipped','rejected'):
                    audit.loc[audit['status']==status].to_csv(
                        result_dir/f'{status}_subjects_nondiscrete.csv',index=False)
                pd.DataFrame(columns=['subject']).to_csv(result_dir/'included_subjects_nondiscrete.csv',index=False)
            print(f"[ERROR] condition failed: {condition}")
            print(f"  error: {repr(e)}")
            summaries.append({
                "condition": condition,
                "title": info["title"],
                "error": repr(e),
            })

    summary_df = pd.DataFrame(summaries)
    summary_path = RESULT_ROOT / "group_sliding_confidence_by_difficulty_cluster_summary_nondiscrete.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"[OK] saved summary: {summary_path}")
    print("\n" + "=" * 80)
    print("[SUMMARY]")
    print(summary_df.to_string(index=False))
    print("=" * 80)
    print("[DONE] group sliding confidence-by-difficulty AUC cluster permutation")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
