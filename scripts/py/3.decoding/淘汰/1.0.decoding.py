# -*- coding: utf-8 -*-
"""
分析包含三层：

1. Task1 response EEG 本身的 decoding
   - Task1 response side decoding
   - Task1 accuracy decoding
   - Task1 confidence / evidence decoding

2. Task2 stimulus EEG 本身的 control decoding
   - 当前 Task2 side decoding
   - 如果行为表存在 acc2，则做 Task2 accuracy decodin           g
   - 如果行为表存在 abs2，则做 Task2 confidence / evidence decoding

3. Task1 response -> Task2 stimulus cross-stage generalization
   - train Task1 response EEG, label = Task1 response side
     test  Task2 stimulus EEG, label = previous Task1 response side

   - train Task1 response EEG, label = Task1 accuracy
     test  Task2 stimulus EEG, label = previous Task1 accuracy

   - train Task1 response EEG, label = Task1 confidence / evidence
     test  Task2 stimulus EEG, label = previous Task1 confidence / evidence

核心解释
--------
如果测试 Task2 EEG 时使用的是 Task1 标签，那么结果不能叫“Task2 accuracy decoding”。
应该叫：
    previous Task1 accuracy information during Task2 stimulus processing

如果测试 Task2 EEG 时使用的是 Task2 自己的标签，才叫：
    current Task2 accuracy / confidence / side decoding

运行位置
--------
请从 scripts/py/3.decoding/ 目录运行：

    python 1.0.modified_full_task1_and_carryover_decoding.py

默认输入
--------
../../../data/clean_EEG/<subject>/
../../../data/behavior_for_behavior/data_wide_wmPred.txt

默认 EEG 文件
-------------
clean_epochs_task1_ICA_*.fif
clean_epochs_response1_ICA_*.fif
clean_epochs_task2_ICA_*.fif

如果 USE_AR_EPOCHS = True，则读取：
AR_epochs_task1_ICA_*.fif
AR_epochs_response1_ICA_*.fif
AR_epochs_task2_ICA_*.fif
"""

import os
import re
import argparse
from glob import glob

import numpy as np
import pandas as pd
import mne
import matplotlib.pyplot as plt

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedShuffleSplit
from mne.decoding import SlidingEstimator, GeneralizingEstimator, cross_val_multiscore


# ============================================================
# User settings
# ============================================================

sub = "sub18"
load_data = "r1"          # s1 / r1 / s2
decode_type = "acc1"  # acc1 / acc2 / w1; acc is a legacy alias
decode_method = "sliding"
n_jobs = 4

SUBJECT = sub

# 如果你确定要使用 AutoReject 后的 epochs，再改成 True。
USE_AR_EPOCHS = False

BEHAVIOR_PATH = os.path.join(
    "..", "..", "..",
    "data",
    "behavior_for_behavior",
    "data_wide_wmPred.txt",
)

# 如果要用个体 w 阈值，可以填 fit_par 路径。
# 如果文件不存在或读取失败，就退回 FIXED_ABS_THRESHOLD。
FIT_PAR_PATH = os.path.join(
    "..", "..", "..",
    "data",
    "behavior_for_behavior",
    "fit_par.txt",
)

USE_SUBJECT_W_IF_AVAILABLE = True
FIXED_ABS_THRESHOLD = 1.0

# EEG 时间窗。
TASK1_RESPONSE_CROP = (-0.5, 0.3)
TASK2_STIM_CROP = (-0.42, 0.3)

# 重采样。
RESAMPLE_HZ = 100

# Task1 within-domain decoding 的 CV。
N_SPLITS = 100
TEST_SIZE = 0.2
RANDOM_STATE = 12345

# 画图范围。
AUC_VMIN = 0.4
AUC_VMAX = 0.6
CHANCE_LEVEL = 0.5


# ============================================================
# Import common_settings / utils
# ============================================================

import common_settings as CS  # noqa: E402
import utils  # noqa: E402


# ============================================================
# Basic helpers
# ============================================================

def subject_to_int(subject):
    m = re.search(r"\d+", subject)
    if m is None:
        raise ValueError(f"Cannot extract number from subject={subject}")
    return int(m.group())


def file_prefix():
    return "AR_epochs" if USE_AR_EPOCHS else "clean_epochs"


def id_sess_to_eeg_sess(id_sess):
    """
    54fl03 -> sess3
    54fl04 -> sess4
    18cl03 -> sess3
    """
    sid = str(id_sess)
    m = re.search(r"(\d+)$", sid)
    if m is None:
        raise RuntimeError(f"Cannot extract session number from id_sess={sid}")
    return f"sess{int(m.group(1))}"


def behavior_sessions_to_eeg_sessions(behavior_sessions):
    return [id_sess_to_eeg_sess(s) for s in behavior_sessions]


def file_has_exact_session(fname, sess):
    """
    避免 sess1 错配 sess10。
    """
    base = os.path.basename(fname)
    pattern = rf"(?<!\d){re.escape(sess)}(?!\d)"
    return re.search(pattern, base) is not None


def select_files_by_sessions(files, keep_sessions, name):
    selected = []

    print(f"\n{name}:")
    print(f"  all files found: {len(files)}")
    for f in sorted(files):
        print(f"    ALL: {os.path.basename(f)}")

    for sess in keep_sessions:
        matches = [f for f in files if file_has_exact_session(f, sess)]

        if len(matches) == 0:
            raise RuntimeError(f"{name}: cannot find file for {sess}")

        if len(matches) > 1:
            print(f"\n{name}: {sess} matched multiple files:")
            for f in matches:
                print(f"  {os.path.basename(f)}")
            raise RuntimeError(f"{name}: {sess} matched multiple files")

        selected.append(matches[0])

    print(f"  selected files: {len(selected)}")
    for f in selected:
        print(f"    USE: {os.path.basename(f)}")

    return selected


def require_columns(df, columns, context="dataframe"):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise RuntimeError(f"{context} missing columns: {missing}")


# ============================================================
# Behavior loading
# ============================================================

def read_behavior_for_subject(behavior_path, sub_id_int):
    """
    读取当前被试行为数据，并按 id_sess 原始顺序拼接。

    兼容两种情况：
    1. wide 表：一行一个 trial，含 abs1 / abs2 / acc2 等列
    2. long 表：如果存在 decision 列，则保留 decision == 1 作为 trial-level 行
    """
    if not os.path.exists(behavior_path):
        raise FileNotFoundError(f"Behavior file not found: {behavior_path}")

    df = pd.read_csv(behavior_path, sep=";")

    require_columns(df, ["id"], "behavior")

    id_str = (
        df["id"].astype(str)
        .str.split("_").str[0]
        .str.replace(".0", "", regex=False)
        .str.strip()
    )

    df_sub = df[id_str == str(int(sub_id_int))].copy()

    if df_sub.empty:
        raise RuntimeError(f"No behavior rows found for subject id={sub_id_int}")

    sess_col = None
    if "id_sess" in df_sub.columns:
        sess_col = "id_sess"
    elif "id_session" in df_sub.columns:
        sess_col = "id_session"
    else:
        raise RuntimeError("Behavior file lacks id_sess / id_session column")

    df_sub[sess_col] = df_sub[sess_col].astype(str)

    # 如果是 long format，例如 data_nu.txt，同一个 trial 有多行，
    # 则保留 decision == 1 作为 trial-level 行。
    if "decision" in df_sub.columns:
        df_sub["decision"] = pd.to_numeric(df_sub["decision"], errors="coerce")
        if (df_sub["decision"] == 1).any():
            sort_cols = []
            if "block" in df_sub.columns:
                df_sub["block"] = pd.to_numeric(df_sub["block"], errors="coerce")
                sort_cols.append("block")
            if "trial" in df_sub.columns:
                df_sub["trial"] = pd.to_numeric(df_sub["trial"], errors="coerce")
                sort_cols.append("trial")

            if sort_cols:
                df_sub = (
                    df_sub[df_sub["decision"] == 1]
                    .sort_values([sess_col] + sort_cols)
                    .reset_index(drop=True)
                )
            else:
                df_sub = df_sub[df_sub["decision"] == 1].reset_index(drop=True)

    behavior_sessions = df_sub[sess_col].drop_duplicates().tolist()

    print("\nAvailable behavior sessions:")
    for sid in behavior_sessions:
        n = (df_sub[sess_col] == str(sid)).sum()
        print(f"  {sid}: {n} rows")

    blocks = []
    for sid in behavior_sessions:
        block = df_sub[df_sub[sess_col] == str(sid)].copy()
        blocks.append(block)

    beh_aligned = pd.concat(blocks, axis=0, ignore_index=True)

    # 统一列名，后面都用 id_sess。
    if sess_col != "id_sess":
        beh_aligned["id_sess"] = beh_aligned[sess_col].astype(str)

    return beh_aligned, behavior_sessions


def get_subject_w_threshold(fit_par_path, sub_id_int):
    """
    尝试从 fit_par.txt 读取被试阈值 w。
    如果失败，返回 None。
    """
    if not USE_SUBJECT_W_IF_AVAILABLE:
        return None

    if not os.path.exists(fit_par_path):
        print(f"[WARN] fit_par file not found: {fit_par_path}")
        return None

    # 优先使用你已有 utils 里的函数。
    for fn_name in ["get_idsess_w_threshold", "get_id_w_threshold"]:
        if hasattr(utils, fn_name):
            try:
                fn = getattr(utils, fn_name)
                w = fn(fit_par_path, sub_id_int)
                if w is not None and np.isfinite(float(w)):
                    return float(w)
            except Exception as e:
                print(f"[WARN] utils.{fn_name} failed: {e}")

    # 兜底读取。
    try:
        df = pd.read_table(
            fit_par_path,
            sep=r"\s+",
            engine="python",
            dtype=str,
            keep_default_na=False,
        )
        df = df.applymap(lambda x: x.strip() if isinstance(x, str) else x)
        df.columns = df.columns.str.strip().str.replace('"', "")

        if "id" not in df.columns:
            return None

        id_prefix = (
            df["id"].astype(str)
            .str.replace('"', "")
            .str.split("_").str[0]
            .str.replace(".0", "", regex=False)
            .str.strip()
        )

        row = df[id_prefix == str(int(sub_id_int))].copy()

        if "model" in row.columns:
            row_sub2 = row[row["model"].astype(str).str.replace('"', "") == "sub2"]
            if not row_sub2.empty:
                row = row_sub2

        if row.empty:
            return None

        if "w1" in row.columns:
            w_col = "w1"
        elif "w" in row.columns:
            w_col = "w"
        else:
            return None

        w = pd.to_numeric(row[w_col].iloc[0], errors="coerce")
        if pd.isna(w):
            return None

        return float(w)

    except Exception as e:
        print(f"[WARN] fallback fit_par reader failed: {e}")
        return None


# ============================================================
# EEG loading
# ============================================================

def read_concat_epochs(files, baseline=None, crop=None, resample_hz=None):
    epochs_list = [utils.read_epochs_checked(f, verbose=False) for f in files]

    for ep in epochs_list:
        utils.apply_analysis_baseline(ep, baseline)

    epochs = mne.concatenate_epochs(epochs_list)

    if crop is not None:
        epochs.crop(crop[0], crop[1])

    if resample_hz is not None:
        epochs.resample(resample_hz)

    return epochs


def get_selection_array(epochs):
    if hasattr(epochs, "selection") and epochs.selection is not None:
        return np.asarray(epochs.selection)
    return None


def strict_length_check(ep_t1_stim, ep_t1_resp, ep_t2_stim, beh_aligned):
    lengths = {
        "Task1 Stim epochs": len(ep_t1_stim),
        "Task1 Response epochs": len(ep_t1_resp),
        "Task2 Stim epochs": len(ep_t2_stim),
        "Behavior rows": len(beh_aligned),
    }

    print("\n===== LENGTH CHECK =====")
    for k, v in lengths.items():
        print(f"  {k}: {v}")

    if len(set(lengths.values())) != 1:
        raise RuntimeError(
            "EEG and behavior lengths are not equal. "
            "Stop instead of silently truncating. "
            "Check id_sess mapping, dropped epochs, and behavior rows."
        )


def save_alignment_report(
    save_path,
    subject,
    behavior_sessions,
    eeg_sessions,
    task1_stim_files,
    task1_resp_files,
    task2_stim_files,
    ep_t1_stim,
    ep_t1_resp,
    ep_t2_stim,
    beh_aligned,
):
    lines = []

    def log(x=""):
        x = str(x)
        print(x)
        lines.append(x)

    log("\n================ ALIGNMENT REPORT ================")
    log(f"subject = {subject}")
    log(f"USE_AR_EPOCHS = {USE_AR_EPOCHS}")
    log(f"behavior sessions = {behavior_sessions}")
    log(f"eeg sessions = {eeg_sessions}")

    log("\n[Task1 Stim files]")
    for f in task1_stim_files:
        log(f"  {os.path.basename(f)}")

    log("\n[Task1 Response files]")
    for f in task1_resp_files:
        log(f"  {os.path.basename(f)}")

    log("\n[Task2 Stim files]")
    for f in task2_stim_files:
        log(f"  {os.path.basename(f)}")

    log("\n[Counts]")
    log(f"  Task1 Stim epochs:     {len(ep_t1_stim)}")
    log(f"  Task1 Response epochs: {len(ep_t1_resp)}")
    log(f"  Task2 Stim epochs:     {len(ep_t2_stim)}")
    log(f"  Behavior rows:         {len(beh_aligned)}")

    log("\n[Selection arrays, for checking only]")
    for name, ep in [
        ("Task1 Stim", ep_t1_stim),
        ("Task1 Response", ep_t1_resp),
        ("Task2 Stim", ep_t2_stim),
    ]:
        s = get_selection_array(ep)
        if s is None:
            log(f"  {name}: selection unavailable")
        else:
            log(f"  {name}: first 20 = {s[:20]}")
            log(f"  {name}: last  20 = {s[-20:]}")

    if len({len(ep_t1_stim), len(ep_t1_resp), len(ep_t2_stim), len(beh_aligned)}) == 1:
        log("\nFINAL CHECK: OK. Lengths are equal.")
    else:
        log("\nFINAL CHECK: ERROR. Lengths are not equal.")

    log("================ END ALIGNMENT REPORT ================\n")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ============================================================
# Labels
# ============================================================

def response_side_from_response_epochs(ep_resp):
    """
    response_left=1, response_right=2.
    Return:
        0 = left
        1 = right
    """
    events = ep_resp.events[:, 2]
    return np.array([0 if int(e) % 10 == 1 else 1 for e in events])


def side_from_stim_epochs(ep_stim):
    """
    Stim code:
        11 / 21 = left
        12 / 22 = right
    Return:
        0 = left
        1 = right
    """
    events = ep_stim.events[:, 2]
    return np.array([0 if int(e) % 10 == 1 else 1 for e in events])


def compute_task1_accuracy_from_epochs(ep_t1_stim, ep_t1_resp):
    """
    用 Task1 stimulus event 和 Task1 response event 的个位数是否一致计算正确性。
    """
    stim_events = ep_t1_stim.events[:, 2]
    resp_events = ep_t1_resp.events[:, 2]

    if len(stim_events) != len(resp_events):
        raise RuntimeError(
            f"Task1 stim and response length mismatch: "
            f"{len(stim_events)} vs {len(resp_events)}"
        )

    y_acc = np.array([
        1 if int(s) % 10 == int(r) % 10 else 0
        for s, r in zip(stim_events, resp_events)
    ])

    return y_acc


def confidence_from_behavior(beh, column, threshold):
    require_columns(beh, [column], "behavior")
    x = pd.to_numeric(beh[column], errors="coerce")

    if x.isna().any():
        n_bad = int(x.isna().sum())
        raise RuntimeError(f"{column} has {n_bad} NaN values after numeric conversion")

    return (x.values > threshold).astype(int)


def optional_numeric_label_from_behavior(beh, column):
    if column not in beh.columns:
        return None

    x = pd.to_numeric(beh[column], errors="coerce")
    if x.isna().any():
        print(f"[WARN] {column} contains NaN after numeric conversion; skip this label.")
        return None

    return x.astype(int).values


def print_label_counts(name, y, require_binary=True):
    y = np.asarray(y)
    vals, counts = np.unique(y, return_counts=True)

    print(f"\n{name}")
    for v, c in zip(vals, counts):
        print(f"  {v}: {c}")

    if require_binary and len(vals) < 2:
        raise RuntimeError(f"{name} has only one class; cannot compute ROC-AUC.")


def save_crosstab(path, title, a, b, a_name, b_name):
    df = pd.crosstab(
        pd.Series(a, name=a_name),
        pd.Series(b, name=b_name),
    )
    print(f"\n{title}")
    print(df)
    df.to_csv(path, encoding="utf-8-sig")


def save_session_crosstab(path, beh, label, label_name):
    df = pd.crosstab(
        beh["id_sess"],
        pd.Series(label, name=label_name),
        rownames=["id_sess"],
        colnames=[label_name],
    )
    print(f"\nSession distribution: {label_name}")
    print(df)
    df.to_csv(path, encoding="utf-8-sig")


# ============================================================
# Decoding models
# ============================================================

def min_class_count(y):
    vals, counts = np.unique(np.asarray(y), return_counts=True)
    if len(vals) < 2:
        return 0
    return int(counts.min())


def make_lr_classifier(y=None, use_cv=False):
    """
    use_cv=False:
        普通 LogisticRegression，用于 generalization 更稳定。

    use_cv=True:
        LogisticRegressionCV，用于 within-domain sliding decoding。
        会根据少数类数量动态调 inner cv。
    """
    if not use_cv:
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                solver="liblinear",
                class_weight="balanced",
                random_state=RANDOM_STATE,
                max_iter=3000,
            ),
        )
        return clf

    if y is None:
        inner_cv = 5
    else:
        m = min_class_count(y)
        if m < 3:
            raise RuntimeError(f"Minority class has only {m} samples; too few for LogisticRegressionCV.")
        inner_cv = min(5, max(2, int(np.floor(m * (1.0 - TEST_SIZE)))))

    print(f"  LogisticRegressionCV inner cv = {inner_cv}")

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegressionCV(
            solver="liblinear",
            class_weight="balanced",
            random_state=RANDOM_STATE,
            penalty="l1",
            Cs=np.logspace(-3, 3, 7),
            cv=inner_cv,
            scoring="roc_auc",
            max_iter=3000,
            n_jobs=1,
            verbose=0,
        ),
    )
    return clf


def run_sliding_decoding(X, y, times, title, fig_path, use_cv=True, n_jobs=1):
    """
    Task1 本身 decoding / Task2 本身 control decoding。
    """
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    print(f"X shape = {X.shape}")
    print(f"y length = {len(y)}")

    print_label_counts("Label counts", y)

    clf = make_lr_classifier(y=y, use_cv=use_cv)

    slider = SlidingEstimator(
        clf,
        scoring="roc_auc",
        n_jobs=1,
        verbose=False,
    )

    cv = StratifiedShuffleSplit(
        n_splits=N_SPLITS,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    scores = cross_val_multiscore(
        slider,
        X,
        y,
        cv=cv,
        n_jobs=n_jobs,
        verbose=1,
    )

    mean = scores.mean(axis=0)
    sem = scores.std(axis=0, ddof=1) / np.sqrt(scores.shape[0])

    plot_timecourse(
        times=times,
        mean=mean,
        sem=sem,
        title=title,
        save_path=fig_path,
    )

    return scores


def run_cross_generalization(X_train, y_train, X_test, y_test, times_train, times_test, title, fig_path):
    """
    Task1 response -> Task2 stimulus generalization。
    注意：这里 test label 如果是 Task1 标签，那么结果就是 previous-Task1 information in Task2。
    """
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

    print(f"X_train = {X_train.shape}")
    print(f"X_test  = {X_test.shape}")

    print_label_counts("Train label counts", y_train)
    print_label_counts("Test label counts", y_test)

    gen = GeneralizingEstimator(
        make_lr_classifier(use_cv=False),
        scoring="roc_auc",
        n_jobs=-1,
        verbose=True,
    )

    gen.fit(X_train, y_train)
    scores = gen.score(X_test, y_test)

    plot_temporal_generalization(
        scores=scores,
        times_train=times_train,
        times_test=times_test,
        title=title,
        save_path=fig_path,
    )

    return scores


# ============================================================
# Plotting
# ============================================================

def plot_timecourse(times, mean, sem, title, save_path):
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(times, mean, lw=2, label="AUC")
    ax.fill_between(times, mean - sem, mean + sem, alpha=0.25, linewidth=0)

    ax.axhline(CHANCE_LEVEL, color="k", linestyle="--", lw=1, label="Chance")
    ax.axvline(0, color="k", linestyle="-", lw=1, alpha=0.7)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("AUC")
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"[SAVE] {save_path}")


def plot_temporal_generalization(scores, times_train, times_test, title, save_path):
    fig, ax = plt.subplots(figsize=(8, 7))

    im = ax.imshow(
        scores,
        interpolation="lanczos",
        origin="lower",
        cmap="RdBu_r",
        extent=[times_test[0], times_test[-1], times_train[0], times_train[-1]],
        vmin=AUC_VMIN,
        vmax=AUC_VMAX,
        aspect="auto",
    )

    ax.axhline(0, color="k", linestyle="-", linewidth=1)
    ax.axvline(0, color="k", linestyle="-", linewidth=1)

    ax.set_xlabel("Testing time: Task2 stimulus-locked EEG (s)")
    ax.set_ylabel("Training time: Task1 response-locked EEG (s)")
    ax.set_title(title)

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("AUC")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"[SAVE] {save_path}")


# ============================================================
# Main
# ============================================================

def run_selected_sliding(
    subject,
    request,
    n_jobs,
    epochs_by_lock,
    beh_aligned,
    w1,
    behavior_sessions,
    eeg_sessions,
    results_dir,
    figures_dir,
):
    """Run the selected legacy-pipeline sliding condition and save standard output."""
    epochs = epochs_by_lock[request["load_data"]]
    X = epochs.get_data(copy=False)
    y, label_definition = utils.select_sliding_label(beh_aligned, request, w1)
    request = {**request, "label_definition": label_definition}
    core_name = utils.build_decoding_core_name(
        subject,
        request["load_data"],
        request["decode_type"],
        request["decode_method"],
    )
    scores = run_sliding_decoding(
        X=X,
        y=y,
        times=epochs.times,
        title=f"{core_name} AUC",
        fig_path=os.path.join(figures_dir, f"{core_name}_basic.png"),
        use_cv=True,
        n_jobs=n_jobs,
    )
    scores_mean = scores.mean(axis=0)
    scores_sem = scores.std(axis=0, ddof=1) / np.sqrt(scores.shape[0])
    score_path = os.path.join(results_dir, f"{core_name}_scores.npz")
    utils.save_standard_sliding_npz(
        score_path,
        {
            "scores_raw": scores,
            "scores_mean": scores_mean,
            "scores_sem": scores_sem,
            "times": epochs.times,
        },
        request,
        {
            "cv_description": (
                f"StratifiedShuffleSplit(n_splits={N_SPLITS}, test_size={TEST_SIZE}, "
                f"random_state={RANDOM_STATE}); LogisticRegressionCV"
            ),
            "behavior_sessions": np.asarray(behavior_sessions, dtype=str),
            "eeg_sessions": np.asarray(eeg_sessions, dtype=str),
            "n_trials": np.array(len(y)),
            "n_jobs": np.array(n_jobs),
        },
    )
    behavior_used = beh_aligned.copy()
    behavior_used["decoding_label"] = y
    behavior_used.to_csv(
        os.path.join(results_dir, f"{core_name}_behavior.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    print(f"[SAVE] selected sliding: {os.path.abspath(score_path)}")
    return scores


def build_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", default=sub)
    parser.add_argument("--analysis", choices=("sliding", "legacy_all"), default="sliding")
    parser.add_argument("--load-data", choices=("s1", "r1", "s2"), default=load_data)
    parser.add_argument("--decode-type", choices=CS.VALID_DECODE_TYPES, default=decode_type)
    parser.add_argument(
        "--decode-method", choices=("sliding", "generalization"), default=decode_method
    )
    parser.add_argument("--n-jobs", type=int, default=n_jobs)
    return parser


def main():
    args = build_arg_parser().parse_args()
    if args.n_jobs < 1:
        raise ValueError("--n-jobs must be at least 1")
    request = None
    if args.analysis == "sliding":
        request = utils.resolve_decoding_request(
            args.subject, args.load_data, args.decode_type, args.decode_method
        )
        if request["decode_method"] != "sliding":
            raise ValueError(
                "1.0 的旧 generalization 目标保持冻结；请用 --analysis legacy_all 运行旧流程"
            )

    if request is not None:
        data = utils.load_selected_subject(
            args.subject, request, behavior_path=BEHAVIOR_PATH, fit_par_path=FIT_PAR_PATH
        )
        core_name = utils.build_decoding_core_name(
            args.subject, args.load_data, args.decode_type, args.decode_method
        )
        result_dir = os.path.join(CS.RESULTS_ROOT, "full_task1_and_carryover_decoding", args.subject)
        figure_dir = os.path.join(CS.FIGURES_ROOT, "full_task1_and_carryover_decoding", args.subject)
        os.makedirs(result_dir, exist_ok=True)
        os.makedirs(figure_dir, exist_ok=True)
        with open(os.path.join(result_dir, core_name + "_alignment.txt"), "w", encoding="utf-8") as report:
            report.write(data["beh_aligned"][["_eeg_session", "_epoch_trial_id", "_epoch_trial_key"]].to_csv(index=False))
        return run_selected_sliding(
            subject=args.subject, request=request, n_jobs=args.n_jobs,
            epochs_by_lock={args.load_data: data["epochs"]}, beh_aligned=data["beh_aligned"],
            w1=data["w1"], behavior_sessions=data["behavior_sessions"],
            eeg_sessions=data["keep_sessions"], results_dir=result_dir, figures_dir=figure_dir,
        )

    subject = args.subject
    sub_id_int = subject_to_int(subject)

    working_dir = os.path.join(
        "..", "..", "..",
        "data",
        "clean_EEG",
        subject,
    )

    results_dir = os.path.join(
        "..", "..", "..",
        "results",
        "full_task1_and_carryover_decoding",
        subject,
    )

    figures_dir = os.path.join(
        "..", "..", "..",
        "figures",
        "full_task1_and_carryover_decoding",
        subject,
    )

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    print("\n" + "=" * 80)
    print("FULL TASK1 RESPONSE DECODING + TASK1->TASK2 CARRYOVER DECODING")
    print("=" * 80)
    print(f"subject = {subject}")
    print(f"sub_id_int = {sub_id_int}")
    print(f"USE_AR_EPOCHS = {USE_AR_EPOCHS}")
    print(f"working_dir = {os.path.abspath(working_dir)}")
    print(f"behavior_path = {os.path.abspath(BEHAVIOR_PATH)}")

    # ------------------------------------------------------------
    # Behavior
    # ------------------------------------------------------------
    beh_aligned, behavior_sessions = read_behavior_for_subject(
        behavior_path=BEHAVIOR_PATH,
        sub_id_int=sub_id_int,
    )

    eeg_sessions = behavior_sessions_to_eeg_sessions(behavior_sessions)

    print(f"\nBehavior sessions = {behavior_sessions}")
    print(f"EEG sessions = {eeg_sessions}")
    print(f"Behavior rows = {len(beh_aligned)}")

    # ------------------------------------------------------------
    # Threshold
    # ------------------------------------------------------------
    w_val = get_subject_w_threshold(FIT_PAR_PATH, sub_id_int)
    if w_val is None:
        conf_threshold = FIXED_ABS_THRESHOLD
        threshold_source = "fixed_abs_threshold"
    else:
        conf_threshold = w_val
        threshold_source = "subject_w_from_fit_par"

    print(f"\nConfidence threshold = {conf_threshold}")
    print(f"Threshold source = {threshold_source}")

    # ------------------------------------------------------------
    # EEG files
    # ------------------------------------------------------------
    prefix = file_prefix()

    task1_stim_files_all = sorted(glob(os.path.join(
        working_dir,
        f"{prefix}_task1_ICA_*.fif",
    )))

    task1_resp_files_all = sorted(glob(os.path.join(
        working_dir,
        f"{prefix}_response1_ICA_*.fif",
    )))

    task2_stim_files_all = sorted(glob(os.path.join(
        working_dir,
        f"{prefix}_task2_ICA_*.fif",
    )))

    if len(task1_stim_files_all) == 0:
        raise FileNotFoundError(f"No Task1 stim files found: prefix={prefix}")
    if len(task1_resp_files_all) == 0:
        raise FileNotFoundError(f"No Task1 response files found: prefix={prefix}")
    if len(task2_stim_files_all) == 0:
        raise FileNotFoundError(f"No Task2 stim files found: prefix={prefix}")

    task1_stim_files = select_files_by_sessions(
        task1_stim_files_all,
        eeg_sessions,
        "Task1 Stim files",
    )

    task1_resp_files = select_files_by_sessions(
        task1_resp_files_all,
        eeg_sessions,
        "Task1 Response files",
    )

    task2_stim_files = select_files_by_sessions(
        task2_stim_files_all,
        eeg_sessions,
        "Task2 Stim files",
    )

    # ------------------------------------------------------------
    # Load EEG
    # ------------------------------------------------------------
    print("\nLoading EEG...")

    ep_t1_stim = read_concat_epochs(
        task1_stim_files,
        baseline=CS.LOCK_CONFIGS["s1"]["baseline"],
        crop=CS.LOCK_CONFIGS["s1"]["crop"],
        resample_hz=CS.LOCK_CONFIGS["s1"]["resample_hz"],
    )

    ep_t1_resp = read_concat_epochs(
        task1_resp_files,
        baseline=CS.LOCK_CONFIGS["r1"]["baseline"],
        crop=CS.LOCK_CONFIGS["r1"]["crop"],
        resample_hz=CS.LOCK_CONFIGS["r1"]["resample_hz"],
    )

    ep_t2_stim = read_concat_epochs(
        task2_stim_files,
        baseline=CS.LOCK_CONFIGS["s2"]["baseline"],
        crop=CS.LOCK_CONFIGS["s2"]["crop"],
        resample_hz=CS.LOCK_CONFIGS["s2"]["resample_hz"],
    )

    # ------------------------------------------------------------
    # Alignment
    # ------------------------------------------------------------
    if request is None:
        alignment_name = f"{subject}_alignment_report_full_task1_and_carryover.txt"
    else:
        alignment_name = (
            utils.build_decoding_core_name(
                subject,
                request["load_data"],
                request["decode_type"],
                request["decode_method"],
            )
            + "_alignment.txt"
        )
    alignment_report_path = os.path.join(results_dir, alignment_name)

    save_alignment_report(
        save_path=alignment_report_path,
        subject=subject,
        behavior_sessions=behavior_sessions,
        eeg_sessions=eeg_sessions,
        task1_stim_files=task1_stim_files,
        task1_resp_files=task1_resp_files,
        task2_stim_files=task2_stim_files,
        ep_t1_stim=ep_t1_stim,
        ep_t1_resp=ep_t1_resp,
        ep_t2_stim=ep_t2_stim,
        beh_aligned=beh_aligned,
    )

    strict_length_check(
        ep_t1_stim=ep_t1_stim,
        ep_t1_resp=ep_t1_resp,
        ep_t2_stim=ep_t2_stim,
        beh_aligned=beh_aligned,
    )

    beh_used_path = os.path.join(
        results_dir,
        f"{subject}_behavior_used_full_task1_and_carryover.csv",
    )
    beh_aligned.to_csv(beh_used_path, index=False, encoding="utf-8-sig")
    print(f"\nBehavior used saved to: {os.path.abspath(beh_used_path)}")

    # ------------------------------------------------------------
    # Labels
    # ------------------------------------------------------------
    print("\nBuilding labels...")

    # Task1 labels.
    y_t1_resp_side = response_side_from_response_epochs(ep_t1_resp)
    y_t1_acc = compute_task1_accuracy_from_epochs(ep_t1_stim, ep_t1_resp)
    y_t1_conf = confidence_from_behavior(
        beh_aligned,
        column="abs1",
        threshold=conf_threshold,
    )

    # Task2 current labels.
    y_t2_side = side_from_stim_epochs(ep_t2_stim)

    y_t2_acc = optional_numeric_label_from_behavior(beh_aligned, "acc2")

    y_t2_conf = None
    if "abs2" in beh_aligned.columns:
        y_t2_conf = confidence_from_behavior(
            beh_aligned,
            column="abs2",
            threshold=conf_threshold,
        )

    print_label_counts("Task1 response side, 0=left, 1=right", y_t1_resp_side)
    print_label_counts("Task1 accuracy, 0=incorrect, 1=correct", y_t1_acc)
    print_label_counts(f"Task1 confidence/evidence, abs1>{conf_threshold}", y_t1_conf)
    print_label_counts("Task2 current side, 0=left, 1=right", y_t2_side)

    if y_t2_acc is not None:
        print_label_counts("Task2 current accuracy acc2", y_t2_acc)

    if y_t2_conf is not None:
        print_label_counts(f"Task2 current confidence/evidence, abs2>{conf_threshold}", y_t2_conf)

    # ------------------------------------------------------------
    # Confound checks
    # ------------------------------------------------------------
    print("\nSaving crosstab checks...")

    save_crosstab(
        os.path.join(results_dir, f"{subject}_crosstab_t1_resp_side_by_t2_side.csv"),
        "Task1 response side x Task2 current side",
        y_t1_resp_side,
        y_t2_side,
        "t1_resp_side",
        "t2_side",
    )

    save_crosstab(
        os.path.join(results_dir, f"{subject}_crosstab_t1_acc_by_t2_side.csv"),
        "Task1 accuracy x Task2 current side",
        y_t1_acc,
        y_t2_side,
        "t1_acc",
        "t2_side",
    )

    save_crosstab(
        os.path.join(results_dir, f"{subject}_crosstab_t1_conf_by_t2_side.csv"),
        "Task1 confidence x Task2 current side",
        y_t1_conf,
        y_t2_side,
        "t1_conf",
        "t2_side",
    )

    save_session_crosstab(
        os.path.join(results_dir, f"{subject}_session_dist_t1_resp_side.csv"),
        beh_aligned,
        y_t1_resp_side,
        "t1_resp_side",
    )

    save_session_crosstab(
        os.path.join(results_dir, f"{subject}_session_dist_t1_acc.csv"),
        beh_aligned,
        y_t1_acc,
        "t1_acc",
    )

    save_session_crosstab(
        os.path.join(results_dir, f"{subject}_session_dist_t1_conf.csv"),
        beh_aligned,
        y_t1_conf,
        "t1_conf",
    )

    save_session_crosstab(
        os.path.join(results_dir, f"{subject}_session_dist_t2_side.csv"),
        beh_aligned,
        y_t2_side,
        "t2_side",
    )

    # ------------------------------------------------------------
    # Data arrays
    # ------------------------------------------------------------
    X_t1_resp = ep_t1_resp.get_data(copy=False)
    X_t2_stim = ep_t2_stim.get_data(copy=False)

    times_t1_resp = ep_t1_resp.times
    times_t2_stim = ep_t2_stim.times

    print("\nData shapes:")
    print(f"  X_t1_resp = {X_t1_resp.shape}")
    print(f"  X_t2_stim = {X_t2_stim.shape}")
    print(f"  times_t1_resp = {times_t1_resp[0]:.3f} ~ {times_t1_resp[-1]:.3f}, n={len(times_t1_resp)}")
    print(f"  times_t2_stim = {times_t2_stim[0]:.3f} ~ {times_t2_stim[-1]:.3f}, n={len(times_t2_stim)}")

    # ============================================================
    # Part 1: Task1 response EEG 本身的 decoding
    # ============================================================

    scores_t1_resp_side = run_sliding_decoding(
        X=X_t1_resp,
        y=y_t1_resp_side,
        times=times_t1_resp,
        title=f"Task1 response-side decoding from Task1 response EEG ({subject})",
        fig_path=os.path.join(figures_dir, f"{subject}_task1_response_side_sliding.png"),
        use_cv=True,
    )

    scores_t1_acc = run_sliding_decoding(
        X=X_t1_resp,
        y=y_t1_acc,
        times=times_t1_resp,
        title=f"Task1 accuracy decoding from Task1 response EEG ({subject})",
        fig_path=os.path.join(figures_dir, f"{subject}_task1_accuracy_sliding.png"),
        use_cv=True,
    )

    scores_t1_conf = run_sliding_decoding(
        X=X_t1_resp,
        y=y_t1_conf,
        times=times_t1_resp,
        title=f"Task1 confidence/evidence decoding from Task1 response EEG ({subject})",
        fig_path=os.path.join(figures_dir, f"{subject}_task1_confidence_sliding.png"),
        use_cv=True,
    )

    # ============================================================
    # Part 2: Task2 stimulus EEG 本身的 control decoding
    # ============================================================

    scores_t2_current_side = run_sliding_decoding(
        X=X_t2_stim,
        y=y_t2_side,
        times=times_t2_stim,
        title=f"Control: current Task2 side decoding from Task2 stimulus EEG ({subject})",
        fig_path=os.path.join(figures_dir, f"{subject}_task2_current_side_sliding.png"),
        use_cv=True,
    )

    scores_t2_current_acc = None
    if y_t2_acc is not None and len(np.unique(y_t2_acc)) > 1:
        scores_t2_current_acc = run_sliding_decoding(
            X=X_t2_stim,
            y=y_t2_acc,
            times=times_t2_stim,
            title=f"Control: current Task2 accuracy decoding from Task2 stimulus EEG ({subject})",
            fig_path=os.path.join(figures_dir, f"{subject}_task2_current_accuracy_sliding.png"),
            use_cv=True,
        )

    scores_t2_current_conf = None
    if y_t2_conf is not None and len(np.unique(y_t2_conf)) > 1:
        scores_t2_current_conf = run_sliding_decoding(
            X=X_t2_stim,
            y=y_t2_conf,
            times=times_t2_stim,
            title=f"Control: current Task2 confidence/evidence decoding from Task2 stimulus EEG ({subject})",
            fig_path=os.path.join(figures_dir, f"{subject}_task2_current_confidence_sliding.png"),
            use_cv=True,
        )

    # ============================================================
    # Part 3: Task1 response -> Task2 stimulus cross-stage decoding
    # ============================================================

    scores_t2_prev_t1_resp_side = run_cross_generalization(
        X_train=X_t1_resp,
        y_train=y_t1_resp_side,
        X_test=X_t2_stim,
        y_test=y_t1_resp_side,
        times_train=times_t1_resp,
        times_test=times_t2_stim,
        title=f"Previous Task1 response-side information in Task2 stimulus EEG ({subject})",
        fig_path=os.path.join(figures_dir, f"{subject}_t1resp_to_t2stim_prev_t1_response_side.png"),
    )

    scores_t2_prev_t1_acc = run_cross_generalization(
        X_train=X_t1_resp,
        y_train=y_t1_acc,
        X_test=X_t2_stim,
        y_test=y_t1_acc,
        times_train=times_t1_resp,
        times_test=times_t2_stim,
        title=f"Previous Task1 accuracy information in Task2 stimulus EEG ({subject})",
        fig_path=os.path.join(figures_dir, f"{subject}_t1resp_to_t2stim_prev_t1_accuracy.png"),
    )

    scores_t2_prev_t1_conf = run_cross_generalization(
        X_train=X_t1_resp,
        y_train=y_t1_conf,
        X_test=X_t2_stim,
        y_test=y_t1_conf,
        times_train=times_t1_resp,
        times_test=times_t2_stim,
        title=f"Previous Task1 confidence/evidence information in Task2 stimulus EEG ({subject})",
        fig_path=os.path.join(figures_dir, f"{subject}_t1resp_to_t2stim_prev_t1_confidence.png"),
    )

    # ------------------------------------------------------------
    # Save all results
    # ------------------------------------------------------------

    save_dict = {
        # Part 1: Task1 self decoding
        "scores_t1_resp_side": scores_t1_resp_side,
        "scores_t1_acc": scores_t1_acc,
        "scores_t1_conf": scores_t1_conf,

        # Part 2: Task2 current control
        "scores_t2_current_side": scores_t2_current_side,

        # Part 3: carryover / previous Task1 info in Task2
        "scores_t2_prev_t1_resp_side": scores_t2_prev_t1_resp_side,
        "scores_t2_prev_t1_acc": scores_t2_prev_t1_acc,
        "scores_t2_prev_t1_conf": scores_t2_prev_t1_conf,

        # Times
        "times_t1_resp": times_t1_resp,
        "times_t2_stim": times_t2_stim,

        # Labels
        "y_t1_resp_side": y_t1_resp_side,
        "y_t1_acc": y_t1_acc,
        "y_t1_conf": y_t1_conf,
        "y_t2_side": y_t2_side,

        # Meta
        "subject": subject,
        "sub_id_int": sub_id_int,
        "use_ar_epochs": USE_AR_EPOCHS,
        "conf_threshold": conf_threshold,
        "threshold_source": threshold_source,
        "behavior_sessions": np.array(behavior_sessions, dtype=str),
        "eeg_sessions": np.array(eeg_sessions, dtype=str),
    }

    if scores_t2_current_acc is not None:
        save_dict["scores_t2_current_acc"] = scores_t2_current_acc
    if scores_t2_current_conf is not None:
        save_dict["scores_t2_current_conf"] = scores_t2_current_conf
    if y_t2_acc is not None:
        save_dict["y_t2_acc"] = y_t2_acc
    if y_t2_conf is not None:
        save_dict["y_t2_conf"] = y_t2_conf

    npz_path = os.path.join(
        results_dir,
        f"{subject}_full_task1_and_carryover_decoding_results.npz",
    )

    np.savez(npz_path, **save_dict)

    print("\n" + "=" * 80)
    print("DONE")
    print("=" * 80)
    print(f"Results saved to: {os.path.abspath(npz_path)}")
    print(f"Figures saved to: {os.path.abspath(figures_dir)}")
    print(f"Alignment report: {os.path.abspath(alignment_report_path)}")


if __name__ == "__main__":
    main()
