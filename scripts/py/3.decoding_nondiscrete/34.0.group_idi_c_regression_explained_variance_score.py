#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pooled joint-difficulty ERP -> c regression across held-out subjects.
Each nonempty subject/bin contributes one resampled-mean ERP/c pair.
All bins are pooled in one model per time point. Outer LeaveOneGroupOut and
inner GroupKFold both split by SUBJECT, never by bin or resample. R2 and EV
entries share identical predictions and differ only in their final metric.
Use *_idi_c_bins_nondiscrete.npz from the updated 32.0; old overall archives are
not discovered. Missing/skipped subjects are recorded and excluded. Per-bin
scores rescore the single model's held-out predictions. No significance test.
"""
import argparse
import json
import os
import re
from pathlib import Path

from group_plot_style import style_sliding_axis, save_sliding_figure, sliding_figure_path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, explained_variance_score
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

METRIC_NAME = 'explained_variance_score'
CATEGORY = 'nondiscrete'
SCHEMA = 'idi-c-joint-bins-v1'
GROUP_SCHEMA = 'idi-c-joint-bins-group-v1'
SCRIPT_DIR = Path(__file__).resolve().parent


def _infer_project_root(script_dir):
    override = os.environ.get("XIANGMU_PROJECT_ROOT", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    if len(script_dir.parents) >= 3:
        return script_dir.parents[2]
    return script_dir


PROJECT_ROOT = _infer_project_root(SCRIPT_DIR)
RESULT_ROOT = PROJECT_ROOT / "results" / "idi_c_nondiscrete"
FIGURE_ROOT = PROJECT_ROOT / "figures" / "idi_c_nondiscrete"
GROUP_RESULT_DIR = RESULT_ROOT / "group"
GROUP_FIGURE_DIR = FIGURE_ROOT / "group"

DEFAULT_ALPHAS = np.array([0.01, 0.1, 1.0, 10.0, 100.0, 1000.0], dtype=float)
DEFAULT_INNER_SPLITS = 5
DEFAULT_RANDOM_STATE = 12345


def subject_sort_key(name):
    match = re.search(r"(\d+)", str(name))
    return int(match.group(1)) if match else str(name)


def parse_subject_set(values):
    out = set()
    for value in values or []:
        for token in str(value).split(","):
            token = token.strip()
            if not token:
                continue
            match = re.search(r"(\d+)", token)
            out.add(f"sub{int(match.group(1))}" if match else token)
    return out


def discover_subject_result_files(result_root=RESULT_ROOT, exclude_subjects=None):
    excluded = parse_subject_set(exclude_subjects)
    return sorted([path for path in Path(result_root).glob("sub*/sub*_idi_c_bins_nondiscrete.npz")
                   if path.parent.name not in excluded], key=lambda p: subject_sort_key(p.parent.name))



def _npz_scalar(data, key):
    if key not in data:
        raise RuntimeError(f"Missing required NPZ field: {key}")
    value = np.asarray(data[key])
    if value.size != 1:
        raise RuntimeError(f"Expected scalar NPZ field {key}; got shape {value.shape}")
    return float(value.reshape(-1)[0])


def _npz_string(data, key, fallback):
    if key not in data:
        return fallback
    value = np.asarray(data[key])
    if value.size < 1:
        return fallback
    item = value.reshape(-1)[0]
    if isinstance(item, bytes):
        item = item.decode("utf-8")
    return str(item)


def load_subject_record(path):
    path = Path(path)
    status_path = path.parent / (path.parent.name + "_idi_c_run_status_nondiscrete.csv")
    if status_path.exists():
        status = pd.read_csv(status_path)
        if len(status) != 1 or str(status.iloc[0]["status"]) != "done":
            raise RuntimeError("Subject is not complete according to " + str(status_path))
    with np.load(path, allow_pickle=False) as data:
        if str(data["schema"].item()) != SCHEMA or str(data["category"].item()) != CATEGORY:
            raise RuntimeError("Input schema/category does not match joint difficulty bins")
        if str(data["status"].item()) != "done":
            raise RuntimeError("Subject skipped/incomplete: " + str(data.get("reason", "")))
        subject = str(data["subject"].item())
        if subject != path.parent.name:
            raise RuntimeError("Saved subject differs from parent folder")
        erp = np.asarray(data["resampled_mean_erp"], float)
        c = np.asarray(data["resampled_mean_c"], float)
        valid = np.asarray(data["valid_bins"], bool)
        pairs = np.asarray(data["bin_pairs"], int)
        trials = np.asarray(data["n_trials_per_bin"], int)
        times = np.asarray(data["times"], float)
        channels = np.asarray(data["ch_names"]).astype(str)
        required = ("bin_edges","max_difficulty","sample_size","n_resamples","draw_policy",
                    "random_state","baseline_applied","crop","sfreq")
        settings = {key: np.asarray(data[key]).tolist() for key in required}
        n_trials = int(data["n_eligible_trials"].item())
    if erp.ndim != 3 or erp.shape[0] != 25 or c.shape != (25,) or valid.shape != (25,) or trials.shape != (25,):
        raise RuntimeError("Expected 25 bin records per subject")
    expected = np.array([(i,j) for i in range(5) for j in range(5)])
    if not np.array_equal(pairs,expected) or not np.array_equal(valid,trials>0):
        raise RuntimeError("Joint-bin identities/validity disagree with actual trial counts")
    if (times.ndim != 1 or erp.shape[2] != len(times) or not np.isfinite(times).all()
            or np.any(np.diff(times)<=0) or erp.shape[1] != len(channels)
            or len(set(channels)) != len(channels)):
        raise RuntimeError("Invalid channel names or time axis")
    if not valid.any() or not np.isfinite(erp[valid]).all() or not np.isfinite(c[valid]).all():
        raise RuntimeError("No finite valid bins in subject record")
    return dict(subject=subject,resampled_mean_erp=erp[valid],resampled_mean_c=c[valid],
        bin_pairs=pairs[valid],n_trials_per_bin=trials[valid],times=times,ch_names=channels,
        n_eligible_trials=n_trials,settings=settings,path=str(path))



def stack_subject_records(records):
    if len(records) < 6:
        raise RuntimeError("At least 6 usable subjects are required; found %d" % len(records))
    names = [r["subject"] for r in records]
    if len(set(names)) != len(names):
        raise RuntimeError("Duplicate subjects in inputs")
    ref = records[0]
    for item in records[1:]:
        if (not np.array_equal(item["ch_names"],ref["ch_names"])
                or not np.array_equal(item["times"],ref["times"])
                or item.get("settings") != ref.get("settings")):
            raise RuntimeError("Subject preprocessing/sampling settings, channels or times differ: " + item["subject"])
    X = np.concatenate([r["resampled_mean_erp"] for r in records],axis=0)
    y = np.concatenate([r["resampled_mean_c"] for r in records])
    groups = np.concatenate([np.repeat(r["subject"],len(r["resampled_mean_c"])) for r in records])
    pairs = np.concatenate([r["bin_pairs"] for r in records])
    if not np.isfinite(X).all() or not np.isfinite(y).all() or np.ptp(y)<=1e-12:
        raise RuntimeError("Finite EEG and varying c are required")
    identities = [(str(g),int(a),int(b)) for g,(a,b) in zip(groups,pairs)]
    if len(set(identities)) != len(identities):
        raise RuntimeError("Duplicate subject/bin sample identities")
    return dict(X=X,y=y,subjects=groups,bin_pairs=pairs,times=ref["times"],
                ch_names=ref["ch_names"],n_trials_per_bin=np.concatenate([r["n_trials_per_bin"] for r in records]))



def compute_oof_metrics(y_true, y_pred_oof):
    """Score pooled held-out predictions, not single-subject test folds."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred_oof = np.asarray(y_pred_oof, dtype=float)
    if y_true.ndim != 1 or y_true.size < 2:
        raise ValueError("y_true must be 1D and contain at least two subjects")
    if y_pred_oof.ndim != 2 or y_pred_oof.shape[0] != y_true.size:
        raise ValueError("y_pred_oof must have shape (subjects, times)")
    if not np.all(np.isfinite(y_true)) or not np.all(np.isfinite(y_pred_oof)):
        raise ValueError("targets and predictions must be finite")
    if np.ptp(y_true) <= 1e-12:
        raise ValueError("Target has no variance; this score is undefined")
    scores, correlations, errors, biases = [], [], [], []
    for pred in y_pred_oof.T:
        scores.append(explained_variance_score(y_true, pred))
        errors.append(mean_absolute_error(y_true, pred))
        biases.append(np.mean(pred - y_true))
        correlations.append(
            np.nan if np.std(pred) <= 1e-15 else float(pearsonr(y_true, pred)[0])
        )
    return {"score": np.asarray(scores), "pearson_r": np.asarray(correlations),
            "mae": np.asarray(errors), "mean_prediction_bias": np.asarray(biases)}


def loso_ridge_timecourse(X,y,alphas=None,inner_splits=5,random_state=12345,groups=None):
    """Pool valid bins; hold whole subjects out at both CV levels."""
    X,y = np.asarray(X,float),np.asarray(y,float)
    alphas = DEFAULT_ALPHAS if alphas is None else np.asarray(alphas,float)
    if groups is None:
        raise ValueError("Subject groups are required for joint-bin regression")
    groups = np.asarray(groups).astype(str)
    if X.ndim != 3 or y.shape != (len(X),) or groups.shape != y.shape:
        raise ValueError("Expected sample x channel x time EEG with one target and subject per row")
    if len(np.unique(groups)) < 6:
        raise RuntimeError("At least 6 distinct subjects are required")
    if not np.isfinite(X).all() or not np.isfinite(y).all() or np.ptp(y)<=1e-12:
        raise ValueError("Finite EEG and nonconstant c are required")
    if alphas.ndim != 1 or not len(alphas) or not np.isfinite(alphas).all() or np.any(alphas<=0):
        raise ValueError("Ridge alphas must be finite and positive")
    if inner_splits < 2:
        raise ValueError("inner_splits must be at least 2")
    prediction=np.full((len(y),X.shape[2]),np.nan)
    selected=np.full_like(prediction,np.nan)
    audits=[]
    for train,test in LeaveOneGroupOut().split(X,y,groups):
        training_groups=groups[train]
        inner = list(GroupKFold(n_splits=min(int(inner_splits),len(np.unique(training_groups)))).split(
            X[train],y[train],training_groups))
        audits.append(dict(train_subjects=np.unique(training_groups).tolist(),test_subjects=np.unique(groups[test]).tolist(),
            inner=[dict(train_subjects=np.unique(training_groups[a]).tolist(),
                        validation_subjects=np.unique(training_groups[b]).tolist()) for a,b in inner]))
        for t in range(X.shape[2]):
            model=make_pipeline(StandardScaler(),Ridge())
            search=GridSearchCV(model,{"ridge__alpha":alphas.tolist()},cv=inner,
                scoring="neg_mean_squared_error",n_jobs=1,refit=True,error_score="raise")
            search.fit(X[train,:,t],y[train])
            prediction[test,t]=search.predict(X[test,:,t])
            selected[test,t]=search.best_params_["ridge__alpha"]
    if not np.isfinite(prediction).all():
        raise RuntimeError("Missing held-out predictions")
    return dict(y_pred_oof=prediction,selected_alpha=selected,cv_audit=audits,
                **compute_oof_metrics(y,prediction))



def make_timecourse_table(times, result):
    return pd.DataFrame({
        "time": np.asarray(times, dtype=float),
        METRIC_NAME: result["score"],
        "pearson_r_oof": result["pearson_r"],
        "mae_oof": result["mae"],
        "mean_prediction_bias": result["mean_prediction_bias"],
        "median_selected_alpha": np.median(result["selected_alpha"], axis=0),
    })


def load_prediction_record(path,exclude_subjects=None):
    with np.load(path,allow_pickle=False) as data:
        if str(data["schema"].item()) != GROUP_SCHEMA or str(data["category"].item()) != CATEGORY:
            raise RuntimeError("Expected matching-category joint-bin grouped-CV predictions")
        keys=("subjects","times","resampled_mean_c","y_pred_oof","bin_pairs","selected_alpha","ch_names",
              "n_trials_per_bin","alphas","inner_splits","random_state","cv_audit_json")
        result={key:np.array(data[key]) for key in keys}
    groups=result["subjects"].astype(str); pairs=result["bin_pairs"]
    if set(groups)&parse_subject_set(exclude_subjects):
        raise RuntimeError("Excluded subjects participated in cached training; refit without --predictions-npz")
    if pairs.shape != (len(groups),2) or len(set((g,int(a),int(b)) for g,(a,b) in zip(groups,pairs))) != len(groups):
        raise RuntimeError("Invalid/duplicate subject-bin identities in cached predictions")
    times=np.asarray(result["times"],float)
    if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise RuntimeError("Invalid cached time axis")
    result.update(compute_oof_metrics(result["resampled_mean_c"],result["y_pred_oof"]))
    if result["y_pred_oof"].shape != (len(groups),len(times)) or result["selected_alpha"].shape != result["y_pred_oof"].shape:
        raise RuntimeError("Invalid cached prediction shapes")
    return result



def plot_metric(times, scores, save_path, n_subjects):
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.plot(times, scores, linewidth=2)
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.axvline(0, linestyle="--", linewidth=1, alpha=.7)
    ax.set_xlabel("Time relative to Response1 (s)")
    ax.set_ylabel(METRIC_NAME)
    ax.set_title(f"R1 ERP -> c | pooled difficulty bins, subject-grouped LOSO | N={n_subjects}")
    ax.grid(True, alpha=.2)
    style_sliding_axis(ax, times, lock="r1", metric=ax.get_ylabel(), legend=False)
    fig.tight_layout()
    save_sliding_figure(fig, save_path, dpi=220)
    plt.close(fig)


def plot_peak_scatter(y, predictions, times, score, subjects, save_path):
    # The peak is chosen from this same curve: descriptive only, not an
    # independent validation set or a statistically significant time point.
    k = int(np.nanargmax(score))
    pred = predictions[:, k]
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    ax.scatter(y, pred, s=40)
    lo, hi = min(y.min(), pred.min()), max(y.max(), pred.max())
    ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1)
    if len(y) <= 30:
        for x, yy, subject in zip(y, pred, subjects):
            ax.annotate(str(subject), (x, yy), xytext=(3, 3), textcoords="offset points", fontsize=7)
    ax.set_xlabel("Observed resampled_mean_c")
    ax.set_ylabel("LOSO predicted c")
    ax.set_title(f"Descriptive peak: {times[k]:.3f} s; {METRIC_NAME}={score[k]:.3f}", fontsize=10)
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    save_sliding_figure(fig, save_path, dpi=220)
    plt.close(fig)


def build_arg_parser():
    parser = argparse.ArgumentParser(description=f"Independent LOSO Ridge script: {METRIC_NAME}")
    parser.add_argument("--result-root", default=str(RESULT_ROOT),
                        help="Root containing subXX/subXX_idi_c_bins_nondiscrete.npz")
    parser.add_argument("--output-dir", default=None,
                        help="Default: <result-root>/group_joint_bins_<metric>")
    parser.add_argument("--figure-dir", default=None,
                        help="Default: <project>/figures/idi_c_nondiscrete/group_joint_bins_<metric>")
    parser.add_argument("--exclude-subjects", nargs="*", default=[])
    parser.add_argument("--alphas", nargs="+", type=float, default=DEFAULT_ALPHAS.tolist())
    parser.add_argument("--inner-splits", type=int, default=DEFAULT_INNER_SPLITS)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--predictions-npz", default=None,
                        help="Optional existing group OOF archive: rescore/replot with no refit")
    return parser


def main(argv=None):
    args=build_arg_parser().parse_args(argv)
    output=Path(args.output_dir) if args.output_dir else Path(args.result_root)/("group_joint_bins_"+METRIC_NAME)
    figures=Path(args.figure_dir) if args.figure_dir else FIGURE_ROOT/("group_joint_bins_"+METRIC_NAME)
    output.mkdir(parents=True,exist_ok=True); figures.mkdir(parents=True,exist_ok=True)
    excluded=[]
    if args.predictions_npz:
        result=load_prediction_record(args.predictions_npz,args.exclude_subjects)
        y=result["resampled_mean_c"]; groups=result["subjects"]; pairs=result["bin_pairs"]
        times=result["times"]; channels=result["ch_names"]; trials=result["n_trials_per_bin"]
        settings={k:result[k] for k in ("alphas","inner_splits","random_state","cv_audit_json")}
        mode="rescore_saved_grouped_oof"
    else:
        records=[]
        for path in discover_subject_result_files(args.result_root,args.exclude_subjects):
            try:
                records.append(load_subject_record(path))
            except Exception as error:
                excluded.append(dict(subject=path.parent.name,file=str(path),reason=str(error)))
                print("[EXCLUDE] %s: %s" % (path.parent.name,error),flush=True)
        pd.DataFrame(excluded,columns=["subject","file","reason"]).to_csv(output/"excluded_subjects_nondiscrete.csv",index=False)
        stacked=stack_subject_records(records)
        X,y=stacked["X"],stacked["y"]; groups=stacked["subjects"]; pairs=stacked["bin_pairs"]
        times,channels,trials=stacked["times"],stacked["ch_names"],stacked["n_trials_per_bin"]
        print("[START] %d independent subjects; %d subject/bin samples" % (len(np.unique(groups)),len(groups)),flush=True)
        result=loso_ridge_timecourse(X,y,args.alphas,args.inner_splits,args.random_state,groups=groups)
        settings=dict(alphas=np.asarray(args.alphas),inner_splits=args.inner_splits,random_state=args.random_state,
                      cv_audit_json=json.dumps(result["cv_audit"],sort_keys=True))
        mode="nested_subject_grouped_loso"
    stem="group_idi_c_joint_bins_"+METRIC_NAME
    make_timecourse_table(times,result).to_csv(output/(stem+"_timecourse_nondiscrete.csv"),index=False)
    pd.DataFrame(dict(subject=groups,bin1=pairs[:,0],bin2=pairs[:,1],c=y,n_trials=trials)).to_csv(
        output/(stem+"_samples_nondiscrete.csv"),index=False)
    rows=[]
    for a in range(5):
        for b in range(5):
            keep=(pairs[:,0]==a)&(pairs[:,1]==b)
            if keep.sum()>=2 and np.ptp(y[keep])>1e-12:
                scores=compute_oof_metrics(y[keep],result["y_pred_oof"][keep])["score"]
            else:
                scores=np.full(len(times),np.nan)
            for t,value in zip(times,scores):
                rows.append(dict(bin1=a,bin2=b,time=t,score=value,n_subjects=int(keep.sum()),
                                 status="scored" if np.isfinite(value) else "insufficient_target_variance_or_samples"))
    pd.DataFrame(rows).to_csv(output/(stem+"_by_bin_nondiscrete.csv"),index=False)
    payload=dict(schema=GROUP_SCHEMA,category=CATEGORY,subjects=groups,unique_subjects=np.unique(groups),
        bin_pairs=pairs,times=times,ch_names=channels,n_trials_per_bin=trials,resampled_mean_c=y,
        y_pred_oof=result["y_pred_oof"],selected_alpha=result["selected_alpha"],
        pearson_r_oof=result["pearson_r"],mae_oof=result["mae"],mean_prediction_bias=result["mean_prediction_bias"],
        metric_name=METRIC_NAME,source_mode=mode,c_definition="mean_acc2_minus_mean_acc1",**settings)
    payload[METRIC_NAME]=result["score"]
    np.savez_compressed(output/(stem+"_results_nondiscrete.npz"),**payload)
    plot_metric(times,result["score"],figures/(stem+"_nondiscrete.png"),len(np.unique(groups)))
    plot_peak_scatter(y,result["y_pred_oof"],times,result["score"],groups,figures/(stem+"_peak_scatter_nondiscrete.png"))
    report=("Metric: %s\nIndependent subjects: %d\nSubject/bin samples: %d\n" % (METRIC_NAME,len(np.unique(groups)),len(y))
        +"One pooled Ridge model per time; outer LOSO and inner GroupKFold both use subject groups.\n"
        +"Every nonempty bin contributes one observation; missing bins do not remove other bins of a subject.\n"
        +"Global metric pools held-out subject/bin predictions with equal sample weights.\n"
        +"Per-bin metrics use these same predictions; they are not 25 independently fitted models.\n"
        +"R2/EV zero is an algebraic reference. No permutation significance test is run.\n"
        +"Peak scatter is descriptive. Exclusion reasons are saved.\n")
    (output/(stem+"_summary_nondiscrete.txt")).write_text(report,encoding="utf-8")
    print(report,flush=True)
    return 0



if __name__ == "__main__":
    main()
