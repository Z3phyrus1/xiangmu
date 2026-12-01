# -*- coding: utf-8 -*-
"""
Single-subject abs2-gated sliding decoding with EEG-behavior session alignment.

Each invocation runs exactly one ``sub × load_data × decode_type`` job.
``load_data`` can be s1, r1, or s2; ``decode_type`` can explicitly select
acc1, acc2, or the confidence label named w1.  The generator in 19.1 creates
the complete job matrix for the server.

Confidence label definition:

For each subject:
    Use fit_par.txt where model == "sub2"
    Take that subject's w1
    Compare every trial's abs1 in data_wide_wmPred with this w1

    high confidence = 1 if abs1 >= sub2.w1
    low confidence  = 0 if abs1 < sub2.w1

Accuracy decoding:

    acc1 and acc2 are explicit behavioral targets and are independent of the
    selected EEG lock.  This permits, for example, r1 EEG to predict acc2.
    The legacy alias ``acc`` is retained and maps s1/r1 to acc1 and s2 to acc2.

注意：
    abs1 == w1 默认归为低信心 label = 0。
"""

import os
import argparse
import re
import traceback
from glob import glob

import numpy as np
import pandas as pd
import mne

from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit

from mne.decoding import SlidingEstimator, cross_val_multiscore


# ============================================================
# External settings
# ============================================================
import common_settings as CS
import utils


# ============================================================
# Global settings
# ============================================================
CHANCE_LEVEL = 0.5

FIT_PAR_FILENAME = 'fit_par.txt'
FIT_PAR_MODEL = 'sub2'
CONFIDENCE_RULE = 'high confidence = abs1 >= fit_par[model=="sub2"].w1'
ABS2_FILTER_THRESHOLD = 1.0
ABS2_FILTER_RULE = 'keep trials with abs2 > 1'

sub = 'sub18'
load_data = 'r1'
decode_type = 'acc1'
decode_method = 'sliding'
n_jobs = 4

# ============================================================
# Table readers
# ============================================================
def clean_column_names(df):
    """
    清理列名中的 BOM、空格、单双引号。
    """
    df = df.copy()
    df.columns = (
        df.columns
        .astype(str)
        .str.replace('\ufeff', '', regex=False)
        .str.strip()
        .str.strip('"')
        .str.strip("'")
        .str.strip()
    )
    return df


def read_table_auto(path):
    """
    自动读取 behavior 表。

    支持:
        ; 分隔
        tab 分隔
        comma 分隔
        空白符分隔

    data_wide_wmPred.txt 通常是 ; 分隔。
    """
    if not os.path.exists(path):
        raise RuntimeError(f'文件不存在: {os.path.abspath(path)}')

    attempts = [
        {'sep': ';', 'engine': 'python'},
        {'sep': '\t', 'engine': 'python'},
        {'sep': ',', 'engine': 'python'},
        {'sep': r'\s+', 'engine': 'python'},
    ]

    errors = []

    for kwargs in attempts:
        try:
            df = pd.read_csv(path, quotechar='"', **kwargs)
            df = clean_column_names(df)

            if df.shape[1] > 1:
                print(f'\nSuccessfully read table: {os.path.abspath(path)}')
                print(f'  sep used: {kwargs["sep"]}')
                print(f'  shape: {df.shape}')
                print(f'  columns: {df.columns.tolist()}')
                return df

        except Exception as e:
            errors.append((kwargs, repr(e)))

    raise RuntimeError(
        f'无法读取表格文件: {os.path.abspath(path)}\n'
        f'errors = {errors}'
    )


def read_fit_par(path):
    """
    专门读取 R 风格导出的 fit_par.txt。

    文件格式类似：
        "model" "logLik" "n_par" "AIC" ... "w1" ... "id" ...

    也就是：
        空白符分隔
        列名带双引号
    """
    if not os.path.exists(path):
        raise RuntimeError(f'fit_par 文件不存在: {os.path.abspath(path)}')

    try:
        df = pd.read_csv(
            path,
            sep=r'\s+',
            engine='python',
            quotechar='"',
        )
    except Exception as e:
        raise RuntimeError(
            f'无法读取 fit_par 文件: {os.path.abspath(path)}\n'
            f'error = {repr(e)}'
        )

    df = clean_column_names(df)

    print('\nfit_par loaded:')
    print(f'  path: {os.path.abspath(path)}')
    print(f'  shape: {df.shape}')
    print(f'  columns: {df.columns.tolist()}')

    required_cols = ['model', 'id', 'w1']
    missing = [c for c in required_cols if c not in df.columns]
    if len(missing) > 0:
        raise RuntimeError(
            f'fit_par 文件缺少必要列: {missing}\n'
            f'当前读取到的列名是: {df.columns.tolist()}\n'
            f'请检查 fit_par 是否是空白符分隔的 R 导出 txt。'
        )

    return df


# ============================================================
# Helper functions
# ============================================================
def attach_w1_to_behavior(beh_aligned, df_fit_par, sub_id_int):
    """
    将 fit_par 中当前被试 model == "sub2" 的 w1 合并到 beh_aligned。

    fit_par 文件结构：
        每个 id 有多行 model：
            bayes
            sub1
            sub2
            metanoise

    本分析只使用：
        model == "sub2" 的 w1

    后续信心标签定义：
        high confidence = 1 if abs1 >= w1
        low confidence  = 0 if abs1 < w1
    """
    df_fit_par = clean_column_names(df_fit_par)

    required_cols = ['model', 'id', 'w1']
    for col in required_cols:
        if col not in df_fit_par.columns:
            raise RuntimeError(
                f'fit_par 文件中没有找到 {col} 列。\n'
                f'当前读取到的列名是: {df_fit_par.columns.tolist()}'
            )

    df_fit_par['model'] = df_fit_par['model'].astype(str).str.strip().str.strip('"')
    df_fit_par['id'] = pd.to_numeric(df_fit_par['id'], errors='coerce')
    df_fit_par['w1'] = pd.to_numeric(df_fit_par['w1'], errors='coerce')

    fit_sub = df_fit_par[
        (df_fit_par['id'] == int(sub_id_int))
        & (df_fit_par['model'] == FIT_PAR_MODEL)
    ].copy()

    if fit_sub.empty:
        available = df_fit_par[df_fit_par['id'] == int(sub_id_int)][['model', 'id', 'w1']]
        raise RuntimeError(
            f'fit_par 文件中未找到 id={sub_id_int} 且 model=="{FIT_PAR_MODEL}" 的 w1。\n'
            f'该被试在 fit_par 中可用记录为:\n{available}'
        )

    if fit_sub['w1'].isna().any():
        raise RuntimeError(
            f'fit_par 中 id={sub_id_int}, model=="{FIT_PAR_MODEL}" 的 w1 是 NaN 或非数字值。\n'
            f'{fit_sub}'
        )

    unique_w1 = fit_sub['w1'].drop_duplicates().values

    if len(unique_w1) != 1:
        raise RuntimeError(
            f'fit_par 中 id={sub_id_int}, model=="{FIT_PAR_MODEL}" 对应多个不同 w1，无法唯一确定。\n'
            f'{fit_sub}'
        )

    beh_out = beh_aligned.copy()
    beh_out['w1'] = float(unique_w1[0])

    return beh_out


def get_subject_dirs(clean_eeg_root):
    """
    获取 clean_nondiscrete 目录下所有 sub* 被试文件夹。
    """
    subject_dirs = sorted(glob(os.path.join(clean_eeg_root, 'sub*')))
    subject_dirs = [d for d in subject_dirs if os.path.isdir(d)]

    def sub_number(path):
        name = os.path.basename(path)
        m = re.search(r'\d+', name)
        return int(m.group()) if m else 999999

    return sorted(subject_dirs, key=sub_number)


def get_behavior_sessions_for_subject(df_pred, sub_id_int):
    """
    获取当前被试在 behavior 表中的所有 id_sess。
    顺序按照 behavior 表中出现顺序保留。
    """
    df_sub = df_pred[df_pred['id'].astype(int) == int(sub_id_int)].copy()

    if df_sub.empty:
        raise RuntimeError(f'行为表中未找到 id={sub_id_int} 的数据。')

    behavior_sessions = df_sub['id_sess'].astype(str).drop_duplicates().tolist()

    print('\nAvailable behavior id_sess for this subject:')
    for sid in behavior_sessions:
        n = (df_sub['id_sess'].astype(str) == str(sid)).sum()
        print(f'  {sid}: {n} rows')

    return behavior_sessions


def get_behavior_blocks_by_sessions(df_pred, sub_id_int, behavior_sessions):
    """
    按指定 id_sess 顺序拼接 behavior。
    """
    df_sub = df_pred[df_pred['id'].astype(int) == int(sub_id_int)].copy()

    if df_sub.empty:
        raise RuntimeError(f'行为表中未找到 id={sub_id_int} 的数据。')

    available_sessions = df_sub['id_sess'].astype(str).unique().tolist()

    missing = [sid for sid in behavior_sessions if sid not in available_sessions]
    if len(missing) > 0:
        raise RuntimeError(f'行为表中缺少这些 id_sess: {missing}')

    blocks = []
    for sid in behavior_sessions:
        block = df_sub[df_sub['id_sess'].astype(str) == str(sid)].copy()
        blocks.append(block)

    beh_aligned = pd.concat(blocks, axis=0, ignore_index=True)
    return beh_aligned


def id_sess_to_eeg_sess(id_sess):
    """
    将 behavior 的 id_sess 映射到 EEG 文件名中的 sessX。

    示例：
        54fl03 -> sess3
        54fl04 -> sess4
        18cl03 -> sess3
        18cl04 -> sess4
    """
    sid = str(id_sess)

    m = re.search(r'(\d+)$', sid)
    if m is None:
        raise RuntimeError(f'无法从 id_sess={sid} 中提取 session 编号。')

    sess_num = int(m.group(1))
    return f'sess{sess_num}'


def behavior_sessions_to_eeg_sessions(behavior_sessions):
    return [id_sess_to_eeg_sess(sid) for sid in behavior_sessions]


def file_has_exact_session(fname, sess):
    """
    判断文件名是否包含精确 sess 编号。
    避免 sess1 误匹配 sess10。
    """
    base = os.path.basename(fname)
    pattern = rf'(?<!\d){re.escape(sess)}(?!\d)'
    return re.search(pattern, base) is not None


def select_files_by_sessions(files, keep_sessions, name):
    """
    按 keep_sessions 顺序选择 EEG 文件。

    每个 sess 必须正好对应一个文件。
    没有文件或匹配多个文件都会报错。
    """
    selected = []

    print(f'\n{name}:')
    print(f'  all files found: {len(files)}')
    for f in sorted(files):
        print(f'    ALL: {os.path.basename(f)}')

    for sess in keep_sessions:
        matches = [
            f for f in files
            if file_has_exact_session(f, sess)
        ]

        if len(matches) == 0:
            raise RuntimeError(f'{name}: 未找到 {sess} 对应的 EEG 文件。')

        if len(matches) > 1:
            print(f'\n{name}: {sess} matched multiple files:')
            for f in matches:
                print(f'  {os.path.basename(f)}')
            raise RuntimeError(f'{name}: {sess} 匹配到多个文件，请检查文件名。')

        selected.append(matches[0])

    print(f'  selected files: {len(selected)}')
    for f in selected:
        print(f'    USE: {os.path.basename(f)}')

    return selected


def read_concat_epochs(files, baseline=None, crop_tmin=None, crop_tmax=None, resample_hz=None):
    """
    读取、拼接 epochs，并可选 baseline / crop / resample。
    """
    epochs_list = [utils.read_epochs_checked(f, verbose=False) for f in files]

    for ep in epochs_list:
        utils.apply_analysis_baseline(ep, baseline)

    epochs = mne.concatenate_epochs(epochs_list)

    if crop_tmin is not None or crop_tmax is not None:
        epochs.crop(crop_tmin, crop_tmax)

    if resample_hz is not None:
        epochs.resample(resample_hz)

    return epochs


def discover_selected_epoch_files(subject_dir, request, keep_sessions):
    """Find only the epoch files required by one selected decoding job."""
    files_all = sorted(
        glob(os.path.join(os.fspath(subject_dir), request['epoch_pattern']))
    )
    lock = request['load_data']
    print(f'\n{lock} epoch files found: {len(files_all)}')
    if not files_all:
        raise RuntimeError(
            f'{lock} 没有找到匹配 {request["epoch_pattern"]!r} 的 epoch 文件。'
        )
    return select_files_by_sessions(
        files_all,
        keep_sessions,
        name=f'{lock} files',
    )


def validate_selected_session_lengths(
    beh_aligned,
    behavior_sessions,
    epochs_by_session,
):
    """Require each behavior session to match its corresponding epoch file."""
    if 'id_sess' not in beh_aligned.columns:
        raise RuntimeError('behavior 表中没有 id_sess，无法逐 session 对齐。')
    if len(behavior_sessions) != len(epochs_by_session):
        raise RuntimeError(
            'behavior session 数和 epoch 文件数不一致: '
            f'{len(behavior_sessions)} != {len(epochs_by_session)}'
        )

    session_values = beh_aligned['id_sess'].astype(str)
    expected = [str(session) for session in behavior_sessions]
    actual = session_values.drop_duplicates().tolist()
    if actual != expected:
        raise RuntimeError(
            f'behavior session 顺序不一致: expected={expected}, actual={actual}'
        )

    for session, epochs in zip(expected, epochs_by_session):
        behavior_count = int((session_values == session).sum())
        epoch_count = len(epochs)
        if behavior_count != epoch_count:
            raise RuntimeError(
                f'{session} trial 数不一致: '
                f'behavior={behavior_count}, epochs={epoch_count}'
            )


def read_selected_epochs_by_session(
    files,
    beh_aligned,
    behavior_sessions,
    baseline=None,
    crop_tmin=None,
    crop_tmax=None,
    resample_hz=None,
):
    """Read one lock and validate trial counts before concatenating sessions."""
    epochs_list = [utils.read_epochs_checked(path, verbose=False) for path in files]
    validate_selected_session_lengths(
        beh_aligned,
        behavior_sessions,
        epochs_list,
    )

    for epochs in epochs_list:
        utils.apply_analysis_baseline(epochs, baseline)

    epochs = mne.concatenate_epochs(epochs_list)
    if crop_tmin is not None or crop_tmax is not None:
        epochs.crop(crop_tmin, crop_tmax)
    if resample_hz is not None:
        epochs.resample(resample_hz)
    return epochs


def filter_selected_trials_by_abs2(beh_aligned, epochs, threshold=1.0):
    """Apply the abs2 gate to one aligned behavior/epoch pair."""
    if len(beh_aligned) != len(epochs):
        raise RuntimeError(
            'Pre-filter length mismatch: '
            f'behavior={len(beh_aligned)}, epochs={len(epochs)}'
        )
    if 'abs2' not in beh_aligned.columns:
        raise RuntimeError('behavior 表中没有 abs2，无法执行 abs2 筛选。')

    abs2 = pd.to_numeric(beh_aligned['abs2'], errors='coerce')
    if abs2.isna().any():
        raise RuntimeError('behavior 表中 abs2 存在 NaN 或非数字值。')

    keep_indices = np.flatnonzero(abs2.to_numpy() > float(threshold))
    if len(keep_indices) == 0:
        raise RuntimeError(
            f'abs2 > {float(threshold):g} 筛选后没有可解码 trial。'
        )

    behavior_filtered = beh_aligned.iloc[keep_indices].copy().reset_index(drop=True)
    behavior_filtered['abs2'] = abs2.iloc[keep_indices].to_numpy()
    return behavior_filtered, epochs[keep_indices], keep_indices


def get_selection_array(epochs):
    if hasattr(epochs, 'selection') and epochs.selection is not None:
        return np.asarray(epochs.selection)
    return None


def strict_length_check(ep_t1_stim, ep_t1_resp, ep_t2_stim, beh_aligned):
    """
    严格检查 Task1 Stim / Task1 Response / Task2 Stim / behavior 长度。
    不再自动 n_min 截断。
    """
    lengths = {
        'Task1 Stim epochs': len(ep_t1_stim),
        'Task1 Response epochs': len(ep_t1_resp),
        'Task2 Stim epochs': len(ep_t2_stim),
        'Behavior rows': len(beh_aligned),
    }

    print('\n===== LENGTH CHECK =====')
    for k, v in lengths.items():
        print(f'  {k}: {v}')

    if len(set(lengths.values())) != 1:
        raise RuntimeError(
            'EEG 和 behavior 长度不一致，停止该被试分析。'
            '请检查 alignment report 和 EEG/behavior session 对应关系。'
        )


def filter_aligned_trials_by_abs2(
    beh_aligned,
    ep_t1_stim,
    ep_t1_resp,
    ep_t2_stim,
    threshold=1.0,
):
    """
    在 EEG/behavior 已严格对齐后，按 behavior 中 abs2 > threshold
    同时筛选 behavior、Task1 Stim、Task1 Response、Task2 Stim。

    返回：
        beh_filtered, ep_t1_stim_filtered, ep_t1_resp_filtered,
        ep_t2_stim_filtered, keep_idx
    """
    lengths = {
        'Task1 Stim epochs': len(ep_t1_stim),
        'Task1 Response epochs': len(ep_t1_resp),
        'Task2 Stim epochs': len(ep_t2_stim),
        'Behavior rows': len(beh_aligned),
    }

    if len(set(lengths.values())) != 1:
        raise RuntimeError(
            f'Pre-filter length mismatch: {lengths}. '
            '必须先保证 EEG 和 behavior 一一对应，再做 abs2 筛选。'
        )

    if 'abs2' not in beh_aligned.columns:
        raise RuntimeError(
            'data_wide_wmPred 中没有 abs2 列，无法执行 abs2 > 1 筛选。'
        )

    abs2 = pd.to_numeric(beh_aligned['abs2'], errors='coerce')
    if abs2.isna().any():
        raise RuntimeError(
            'data_wide_wmPred 中 abs2 存在 NaN 或非数字值，无法执行 abs2 > 1 筛选。'
        )

    keep_mask = abs2.to_numpy() > float(threshold)
    keep_idx = np.flatnonzero(keep_mask)

    if len(keep_idx) == 0:
        raise RuntimeError(
            f'abs2 > {float(threshold):g} 筛选后保留 trial 数为 0，无法继续解码。'
        )

    beh_filtered = beh_aligned.iloc[keep_idx].copy().reset_index(drop=True)
    beh_filtered['abs2'] = abs2.iloc[keep_idx].to_numpy()

    ep_t1_stim_filtered = ep_t1_stim[keep_idx]
    ep_t1_resp_filtered = ep_t1_resp[keep_idx]
    ep_t2_stim_filtered = ep_t2_stim[keep_idx]

    return (
        beh_filtered,
        ep_t1_stim_filtered,
        ep_t1_resp_filtered,
        ep_t2_stim_filtered,
        keep_idx,
    )


def print_label_counts(name, y, require_two_classes=True):
    """
    打印标签数量。
    """
    y = np.asarray(y)
    vals, counts = np.unique(y, return_counts=True)

    print(f'\n{name} label counts:')
    for v, c in zip(vals, counts):
        print(f'  {v}: {c}')

    if require_two_classes and len(vals) < 2:
        raise RuntimeError(f'{name} 只有一个类别，无法计算 ROC-AUC。')

    return dict(zip(vals, counts))


def min_class_count(y):
    vals, counts = np.unique(np.asarray(y), return_counts=True)
    if len(vals) < 2:
        return 0
    return int(counts.min())


def make_classifier(random_state, y_for_cv, test_size=0.2):
    """
    根据当前标签数量动态设置 LogisticRegressionCV 的 inner cv。
    避免正确试次太少时 cv=5 报错。
    """
    min_count = min_class_count(y_for_cv)

    if min_count < 3:
        raise RuntimeError(
            f'当前标签中较少类别只有 {min_count} 个样本，'
            f'不适合做 LogisticRegressionCV。'
        )

    approx_min_train_count = int(np.floor(min_count * (1.0 - test_size)))
    inner_cv = min(5, max(2, approx_min_train_count))

    print(f'Using LogisticRegressionCV inner cv = {inner_cv}')

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegressionCV(
            solver='liblinear',
            class_weight='balanced',
            random_state=random_state,
            penalty='l1',
            Cs=np.logspace(-3, 3, 7),
            cv=inner_cv,
            scoring='roc_auc',
            max_iter=3000,
            n_jobs=1,
            verbose=0,
        ),
    )

    return clf


def save_alignment_report(
    save_path,
    subject,
    behavior_sessions,
    keep_sessions,
    task1_stim_files,
    task1_resp_files,
    task2_stim_files,
    ep_t1_stim,
    ep_t1_resp,
    ep_t2_stim,
    beh_aligned,
):
    """
    保存本次实际使用的 EEG 文件和 behavior block。
    """
    lines = []

    def log(x=''):
        x = str(x)
        print(x)
        lines.append(x)

    log('\n================ ALIGNMENT REPORT ================')
    log(f'subject = {subject}')
    log(f'behavior id_sess = {behavior_sessions}')
    log(f'EEG sessions kept = {keep_sessions}')

    log('\n[EEG files used] Task1 Stim:')
    for f in task1_stim_files:
        log(f'  {os.path.basename(f)}')

    log('\n[EEG files used] Task1 Response:')
    for f in task1_resp_files:
        log(f'  {os.path.basename(f)}')

    log('\n[EEG files used] Task2 Stimulus:')
    for f in task2_stim_files:
        log(f'  {os.path.basename(f)}')

    log('\n[Counts after reading]')
    log(f'  Task1 Stim epochs:     {len(ep_t1_stim)}')
    log(f'  Task1 Response epochs: {len(ep_t1_resp)}')
    log(f'  Task2 Stim epochs:     {len(ep_t2_stim)}')
    log(f'  Behavior rows:         {len(beh_aligned)}')

    s_t1_stim = get_selection_array(ep_t1_stim)
    s_t1_resp = get_selection_array(ep_t1_resp)
    s_t2_stim = get_selection_array(ep_t2_stim)

    log('\n[Selection check]')
    if s_t1_stim is not None:
        log(f'  first 20 Task1 Stim selection = {s_t1_stim[:20]}')
        log(f'  last 20 Task1 Stim selection = {s_t1_stim[-20:]}')
        log('  注意：Task1 Stim selection 可能呈现 6 的间隔，这通常反映 marker 结构，不一定表示 trial 丢失。')

    if s_t1_resp is not None and s_t2_stim is not None:
        same = np.array_equal(s_t1_resp, s_t2_stim)
        log(f'  Task1 Response vs Task2 Stimulus selections identical? {same}')
        log(f'  first 20 Task1 Response selection = {s_t1_resp[:20]}')
        log(f'  first 20 Task2 Stimulus selection = {s_t2_stim[:20]}')
        log(f'  last 20 Task1 Response selection = {s_t1_resp[-20:]}')
        log(f'  last 20 Task2 Stimulus selection = {s_t2_stim[-20:]}')

    lengths = [
        len(ep_t1_stim),
        len(ep_t1_resp),
        len(ep_t2_stim),
        len(beh_aligned),
    ]

    if len(set(lengths)) == 1:
        log('\nFINAL CHECK: OK. EEG and behavior lengths are equal.')
    else:
        log('\nFINAL CHECK: ERROR. EEG and behavior lengths are NOT equal.')

    log('================ END ALIGNMENT REPORT ================\n')

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with open(save_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


def run_sliding_decoding(
    X,
    y,
    times,
    subject,
    analysis_name,
    figure_prefix,
    figures_dir,
    test_size,
    n_splits,
    random_state,
    n_jobs=1,
):
    """
    运行一套 SlidingEstimator decoding。
    """
    print('\n' + '=' * 70)
    print(f'Running decoding: {analysis_name}')
    print('=' * 70)

    print(f'X shape = {X.shape}')
    print(f'y length = {len(y)}')

    print_label_counts(f'{analysis_name} label', y)

    clf = make_classifier(
        random_state=random_state,
        y_for_cv=y,
        test_size=test_size,
    )

    slider = SlidingEstimator(
        clf,
        scoring='roc_auc',
        n_jobs=1,
        verbose=False,
    )

    cv = StratifiedShuffleSplit(
        n_splits=n_splits,
        test_size=test_size,
        random_state=random_state,
    )

    scores = cross_val_multiscore(
        slider,
        X,
        y,
        cv=cv,
        n_jobs=n_jobs,
        verbose=1,
    )

    scores_mean = scores.mean(axis=0)
    scores_sem = scores.std(axis=0) / np.sqrt(scores.shape[0])

    print(f'scores shape: {scores.shape}')

    basic_fig_path = os.path.join(
        figures_dir,
        f'{subject}_{figure_prefix}_sliding_basic_nondiscrete.png',
    )

    utils.plot_time_decoding(
        times=times,
        scores=scores_mean,
        title=f'{analysis_name} ({subject})',
        save_path=basic_fig_path,
        chance_level=CHANCE_LEVEL,
    )

    T_obs, clusters, cluster_p_vals, H0 = mne.stats.permutation_cluster_1samp_test(
        scores - CHANCE_LEVEL,
        n_permutations=2000,
        tail=1,
        threshold=None,
        out_type='mask',
        seed=random_state,
        n_jobs=1,
        verbose=False,
    )

    cluster_fig_path = os.path.join(
        figures_dir,
        f'{subject}_{figure_prefix}_sliding_cluster_nondiscrete.png',
    )

    utils.plot_with_cluster_highlight(
        times=times,
        scores_mean=scores_mean,
        scores_sem=scores_sem,
        permutation_result=(T_obs, clusters, cluster_p_vals, H0),
        title=f'{analysis_name} ({subject})',
        save_path=cluster_fig_path,
        chance_level=CHANCE_LEVEL,
        alpha=0.05,
    )

    print(f'Basic figure saved to: {os.path.abspath(basic_fig_path)}')
    print(f'Cluster figure saved to: {os.path.abspath(cluster_fig_path)}')

    return {
        'scores': scores,
        'scores_mean': scores_mean,
        'scores_sem': scores_sem,
        'T_obs': T_obs,
        'clusters': clusters,
        'cluster_p_vals': cluster_p_vals,
        'H0': H0,
        'basic_fig_path': basic_fig_path,
        'cluster_fig_path': cluster_fig_path,
    }


def try_run_sliding_decoding(
    X,
    y,
    times,
    subject,
    analysis_name,
    figure_prefix,
    figures_dir,
    test_size,
    n_splits,
    random_state,
    n_jobs=1,
):
    """
    单个分析失败时不让整个被试失败。
    """
    try:
        result = run_sliding_decoding(
            X=X,
            y=y,
            times=times,
            subject=subject,
            analysis_name=analysis_name,
            figure_prefix=figure_prefix,
            figures_dir=figures_dir,
            test_size=test_size,
            n_splits=n_splits,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        return result, 'done', 'success'

    except Exception as e:
        print('\n' + '-' * 70)
        print(f'[SKIP ANALYSIS] {analysis_name}: {repr(e)}')
        print(traceback.format_exc())
        print('-' * 70)
        return None, 'skipped', repr(e)


def add_result_to_save_dict(save_dict, prefix, result):
    """
    将某个 decoding result 加入 save_dict。
    如果 result=None，则不写入对应 scores。
    """
    if result is None:
        return

    save_dict[f'{prefix}_scores'] = result['scores']
    save_dict[f'{prefix}_scores_mean'] = result['scores_mean']
    save_dict[f'{prefix}_scores_sem'] = result['scores_sem']
    save_dict[f'{prefix}_T_obs'] = result['T_obs']
    save_dict[f'{prefix}_cluster_p_vals'] = result['cluster_p_vals']


# ============================================================
# Single-subject runner
# ============================================================
def run_selected_sliding(
    subject,
    request,
    n_jobs,
    result_suffix,
    beh_aligned,
    epochs_by_lock,
    results_dir,
    figures_dir,
    behavior_sessions,
    keep_sessions,
    n_trials_before_filter,
    n_trials_after_filter,
):
    epochs = epochs_by_lock[request['load_data']]
    requested_w1 = resolve_requested_w1(beh_aligned, request)
    y, label_definition = utils.select_sliding_label(
        beh_aligned, request, requested_w1
    )
    request = {**request, 'label_definition': label_definition}
    core_name = utils.build_decoding_core_name(
        subject, request['load_data'], request['decode_type'], request['decode_method']
    )
    result, status, message = try_run_sliding_decoding(
        X=epochs.get_data(copy=False),
        y=y,
        times=epochs.times,
        subject=subject,
        analysis_name=core_name,
        figure_prefix=core_name,
        figures_dir=figures_dir,
        test_size=0.2,
        n_splits=100,
        random_state=12345,
        n_jobs=n_jobs,
    )
    if result is None:
        raise RuntimeError(f'{core_name} {status}: {message}')

    score_path = os.path.join(results_dir, f'{core_name}_{result_suffix}_scores_nondiscrete.npz')
    utils.save_standard_sliding_npz(
        score_path,
        {
            'scores_raw': result['scores'],
            'scores_mean': result['scores_mean'],
            'scores_sem': result['scores_sem'],
            'times': epochs.times,
        },
        request,
        {
            'cv_description': (
                'StratifiedShuffleSplit(n_splits=100, test_size=0.2, '
                'random_state=12345); LogisticRegressionCV'
            ),
            'behavior_sessions': np.asarray(behavior_sessions, dtype=str),
            'eeg_sessions': np.asarray(keep_sessions, dtype=str),
            'gate_rule': ABS2_FILTER_RULE,
            'n_trials_before_gate': np.array(n_trials_before_filter),
            'n_trials_after_gate': np.array(n_trials_after_filter),
            'n_jobs': np.array(n_jobs),
        },
    )
    behavior_used = beh_aligned.copy()
    behavior_used['decoding_label'] = y
    behavior_used.to_csv(
        os.path.join(results_dir, f'{core_name}_{result_suffix}_behavior_nondiscrete.csv'),
        index=False,
        encoding='utf-8-sig',
    )
    with open(
        os.path.join(results_dir, f'{core_name}_{result_suffix}_alignment_nondiscrete.txt'),
        'w',
        encoding='utf-8',
    ) as handle:
        handle.write(f'behavior_sessions={behavior_sessions}\n')
        handle.write(f'eeg_sessions={keep_sessions}\n')
        handle.write(f'gate_rule={ABS2_FILTER_RULE}\n')
        handle.write(f'n_trials={len(y)}\n')
    return {
        'subject': subject,
        'status': 'done',
        'message': 'success',
        'n_trials': int(len(y)),
        'behavior_sessions': ','.join(behavior_sessions),
        'eeg_sessions': ','.join(keep_sessions),
    }


def build_preprocessing_output_paths(results_dir, subject, request, result_suffix):
    """Return collision-free diagnostics paths for one selected decoding job."""
    if request is None:
        alignment_name = f'{subject}_alignment_report_task1_task2_confidence_nondiscrete.txt'
        behavior_name = (
            f'{subject}_behavior_used_for_task1_task2_confidence_abs2_gt1_nondiscrete.csv'
        )
    else:
        core_name = utils.build_decoding_core_name(
            subject,
            request['load_data'],
            request['decode_type'],
            request['decode_method'],
        )
        prefix = f'{core_name}_{result_suffix}_preprocessing'
        alignment_name = f'{prefix}_alignment_report_nondiscrete.txt'
        behavior_name = f'{prefix}_behavior_nondiscrete.csv'
    return (
        os.path.join(results_dir, alignment_name),
        os.path.join(results_dir, behavior_name),
    )


def resolve_requested_w1(beh_aligned, request):
    """Return the fitted threshold only when confidence is the requested target."""
    if request['decode_type'] != 'w1':
        return None
    if 'w1' not in beh_aligned.columns:
        raise RuntimeError("decode_type='w1' 需要 behavior 中存在 w1。")
    values = pd.to_numeric(beh_aligned['w1'], errors='coerce')
    if values.isna().any():
        raise RuntimeError("decode_type='w1' 时 w1 不能包含 NaN 或非数字值。")
    unique = values.drop_duplicates().to_numpy()
    if len(unique) != 1:
        raise RuntimeError(f"当前被试存在多个 w1: {unique.tolist()}")
    return float(unique[0])


def save_selected_preprocessing_report(
    save_path,
    subject,
    request,
    behavior_sessions,
    keep_sessions,
    epoch_files,
    epochs,
    n_trials_before_filter,
    keep_indices,
):
    """Save the files and trial indices used by one selected job."""
    selection = get_selection_array(epochs)
    lines = [
        '================ SELECTED ALIGNMENT REPORT ================',
        f'subject={subject}',
        f'load_data={request["load_data"]}',
        f'decode_type={request["decode_type"]}',
        f'decode_method={request["decode_method"]}',
        f'behavior_sessions={behavior_sessions}',
        f'eeg_sessions={keep_sessions}',
        'epoch_files:',
        *[f'  {os.path.basename(path)}' for path in epoch_files],
        f'n_trials_before_abs2_filter={n_trials_before_filter}',
        f'n_trials_after_abs2_filter={len(epochs)}',
        f'abs2_keep_indices={np.asarray(keep_indices, dtype=int).tolist()}',
    ]
    if selection is not None:
        lines.append(f'epoch_selection_after_filter={selection.tolist()}')
    lines.append('================ END ALIGNMENT REPORT ================')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w', encoding='utf-8') as handle:
        handle.write('\n'.join(lines) + '\n')


def run_requested_subject(
    subject,
    subject_dir,
    df_pred,
    df_fit_par,
    request,
    n_jobs,
    result_suffix,
    results_dir,
    figures_dir,
    threshold=1.0,
):
    """Load, align, gate, and decode exactly one requested lock/target job."""
    sub_id_int = int(re.search(r'\d+', subject).group())
    behavior_sessions = get_behavior_sessions_for_subject(
        df_pred=df_pred,
        sub_id_int=sub_id_int,
    )
    keep_sessions = behavior_sessions_to_eeg_sessions(behavior_sessions)
    beh_aligned = get_behavior_blocks_by_sessions(
        df_pred=df_pred,
        sub_id_int=sub_id_int,
        behavior_sessions=behavior_sessions,
    )

    if request['decode_type'] == 'w1':
        if df_fit_par is None:
            raise RuntimeError("decode_type='w1' 需要 fit_par 数据。")
        beh_aligned = attach_w1_to_behavior(
            beh_aligned=beh_aligned,
            df_fit_par=df_fit_par,
            sub_id_int=sub_id_int,
        )

    epoch_files = discover_selected_epoch_files(
        subject_dir,
        request,
        keep_sessions,
    )
    epochs = read_selected_epochs_by_session(
        epoch_files,
        beh_aligned,
        behavior_sessions,
        baseline=request['baseline'],
        crop_tmin=request['crop'][0],
        crop_tmax=request['crop'][1],
        resample_hz=request['resample_hz'],
    )

    n_trials_before_filter = len(beh_aligned)
    beh_aligned, epochs, keep_indices = filter_selected_trials_by_abs2(
        beh_aligned,
        epochs,
        threshold=threshold,
    )
    n_trials_after_filter = len(beh_aligned)

    alignment_path, behavior_path = build_preprocessing_output_paths(
        results_dir,
        subject,
        request,
        result_suffix,
    )
    save_selected_preprocessing_report(
        save_path=alignment_path,
        subject=subject,
        request=request,
        behavior_sessions=behavior_sessions,
        keep_sessions=keep_sessions,
        epoch_files=epoch_files,
        epochs=epochs,
        n_trials_before_filter=n_trials_before_filter,
        keep_indices=keep_indices,
    )
    beh_aligned.to_csv(behavior_path, index=False, encoding='utf-8-sig')

    return run_selected_sliding(
        subject=subject,
        request=request,
        n_jobs=n_jobs,
        result_suffix=result_suffix,
        beh_aligned=beh_aligned,
        epochs_by_lock={request['load_data']: epochs},
        results_dir=results_dir,
        figures_dir=figures_dir,
        behavior_sessions=behavior_sessions,
        keep_sessions=keep_sessions,
        n_trials_before_filter=n_trials_before_filter,
        n_trials_after_filter=n_trials_after_filter,
    )


def run_one_subject(
    subject_dir,
    df_pred,
    df_fit_par,
    behavior_path,
    results_root,
    figures_root,
    test_size=0.2,
    n_splits=100,
    random_state=12345,
    resample_hz=100,
    skip_existing=False,
    request=None,
    n_jobs=1,
    result_suffix='gateabs2',
):
    subject = os.path.basename(subject_dir)
    sub_id_int = int(re.search(r'\d+', subject).group())

    results_dir = os.path.join(results_root, subject)
    figures_dir = os.path.join(figures_root, subject)

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    if request is None:
        npz_name = f'{subject}_Task1_Task2_Confidence_scores_abs2_gt1_nondiscrete.npz'
    else:
        core_name = utils.build_decoding_core_name(
            subject, request['load_data'], request['decode_type'], request['decode_method']
        )
        npz_name = f'{core_name}_{result_suffix}_scores_nondiscrete.npz'
    npz_path = os.path.join(results_dir, npz_name)

    if skip_existing and os.path.exists(npz_path):
        print(f'\n===== SKIP {subject}: existing result found =====')
        return {
            'subject': subject,
            'status': 'skipped_existing',
            'message': 'existing npz found',
            'n_trials': np.nan,
            'n_correct_task1': np.nan,
            'n_correct_task2': np.nan,
            't1_all_status': '',
            't1_correct_status': '',
            't2_all_status': '',
            't2_correct_status': '',
            't1_acc_all_status': '',
            't2_acc_all_status': '',
            'behavior_sessions': '',
            'eeg_sessions': '',
        }

    print('\n\n' + '=' * 80)
    print(f'===== START {subject} =====')
    print('=' * 80)
    print(f'EEG working_dir: {os.path.abspath(subject_dir)}')
    print(f'Behavior file: {os.path.abspath(behavior_path)}')
    print(f'CONFIDENCE_RULE = {CONFIDENCE_RULE}')
    print(f'ABS2_FILTER_RULE = {ABS2_FILTER_RULE}')
    print(f'n_splits = {n_splits}, test_size = {test_size}, resample_hz = {resample_hz}')

    if request is not None:
        return run_requested_subject(
            subject=subject,
            subject_dir=subject_dir,
            df_pred=df_pred,
            df_fit_par=df_fit_par,
            request=request,
            n_jobs=n_jobs,
            result_suffix=result_suffix,
            results_dir=results_dir,
            figures_dir=figures_dir,
            threshold=ABS2_FILTER_THRESHOLD,
        )

    # ============================================================
    # Legacy multi-analysis path (internal compatibility only)
    # ============================================================
    behavior_sessions = get_behavior_sessions_for_subject(
        df_pred=df_pred,
        sub_id_int=sub_id_int,
    )

    keep_sessions = behavior_sessions_to_eeg_sessions(behavior_sessions)

    beh_aligned = get_behavior_blocks_by_sessions(
        df_pred=df_pred,
        sub_id_int=sub_id_int,
        behavior_sessions=behavior_sessions,
    )

    beh_aligned = attach_w1_to_behavior(
        beh_aligned=beh_aligned,
        df_fit_par=df_fit_par,
        sub_id_int=sub_id_int,
    )

    print(f'\nBehavior sessions: {behavior_sessions}')
    print(f'EEG sessions to keep: {keep_sessions}')
    print(f'Behavior rows before EEG loading: {len(beh_aligned)}')

    print('\nW1 check after merging fit_par:')
    print(pd.DataFrame({
        'id_sess': beh_aligned['id_sess'],
        'w1': beh_aligned['w1'],
    }).drop_duplicates().to_string(index=False))

    # ============================================================
    # EEG files
    # ============================================================
    task1_stim_files_all = sorted(
        glob(os.path.join(
            subject_dir,
            'clean_epochs_task1_ICA_*.fif',
        ))
    )

    task1_resp_files_all = sorted(
        glob(os.path.join(
            subject_dir,
            'clean_epochs_response1_ICA_*.fif',
        ))
    )

    task2_stim_files_all = sorted(
        glob(os.path.join(
            subject_dir,
            'clean_epochs_task2_ICA_*.fif',
        ))
    )

    print(f'\ntask1_stim_files_all: {len(task1_stim_files_all)}')
    print(f'task1_resp_files_all: {len(task1_resp_files_all)}')
    print(f'task2_stim_files_all: {len(task2_stim_files_all)}')

    if len(task1_stim_files_all) == 0:
        raise RuntimeError('Task1 Stim 文件没找到，请检查 subject_dir 和文件名模式。')

    if len(task1_resp_files_all) == 0:
        raise RuntimeError('Task1 Response 文件没找到，请检查 subject_dir 和文件名模式。')

    if len(task2_stim_files_all) == 0:
        raise RuntimeError('Task2 Stim 文件没找到，请检查 subject_dir 和文件名模式。')

    task1_stim_files = select_files_by_sessions(
        task1_stim_files_all,
        keep_sessions,
        name='Task1 Stim files',
    )

    task1_resp_files = select_files_by_sessions(
        task1_resp_files_all,
        keep_sessions,
        name='Task1 Response files',
    )

    task2_stim_files = select_files_by_sessions(
        task2_stim_files_all,
        keep_sessions,
        name='Task2 Stimulus files',
    )

    if not (
        len(task1_stim_files)
        == len(task1_resp_files)
        == len(task2_stim_files)
        == len(behavior_sessions)
    ):
        raise RuntimeError(
            '过滤后的 EEG 文件数和 behavior session 数不一致。\n'
            f'  Task1 Stim files: {len(task1_stim_files)}\n'
            f'  Task1 Resp files: {len(task1_resp_files)}\n'
            f'  Task2 Stim files: {len(task2_stim_files)}\n'
            f'  Behavior sessions: {len(behavior_sessions)}'
        )

    # ============================================================
    # Load EEG
    # ============================================================
    print('\nLoading Task1 Stim EEG...')

    ep_t1_stim = read_concat_epochs(
        task1_stim_files,
        baseline=CS.LOCK_CONFIGS['s1']['baseline'],
        crop_tmin=CS.LOCK_CONFIGS['s1']['crop'][0],
        crop_tmax=CS.LOCK_CONFIGS['s1']['crop'][1],
        resample_hz=CS.LOCK_CONFIGS['s1']['resample_hz'],
    )

    print('\nLoading Task1 Response EEG...')

    ep_t1_resp = read_concat_epochs(
        task1_resp_files,
        baseline=CS.LOCK_CONFIGS['r1']['baseline'],
        crop_tmin=CS.LOCK_CONFIGS['r1']['crop'][0],
        crop_tmax=CS.LOCK_CONFIGS['r1']['crop'][1],
        resample_hz=CS.LOCK_CONFIGS['r1']['resample_hz'],
    )

    print('\nLoading Task2 Stimulus EEG...')

    ep_t2_stim = read_concat_epochs(
        task2_stim_files,
        baseline=CS.LOCK_CONFIGS['s2']['baseline'],
        crop_tmin=CS.LOCK_CONFIGS['s2']['crop'][0],
        crop_tmax=CS.LOCK_CONFIGS['s2']['crop'][1],
        resample_hz=CS.LOCK_CONFIGS['s2']['resample_hz'],
    )

    # ============================================================
    # Alignment report and strict check
    # ============================================================
    alignment_report_path, beh_used_path = build_preprocessing_output_paths(
        results_dir,
        subject,
        request,
        result_suffix,
    )

    save_alignment_report(
        save_path=alignment_report_path,
        subject=subject,
        behavior_sessions=behavior_sessions,
        keep_sessions=keep_sessions,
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

    # ============================================================
    # Difficulty filter: keep abs2 > 1 only
    # ============================================================
    n_trials_before_abs2_filter = len(beh_aligned)

    (
        beh_aligned,
        ep_t1_stim,
        ep_t1_resp,
        ep_t2_stim,
        abs2_filter_keep_indices,
    ) = filter_aligned_trials_by_abs2(
        beh_aligned=beh_aligned,
        ep_t1_stim=ep_t1_stim,
        ep_t1_resp=ep_t1_resp,
        ep_t2_stim=ep_t2_stim,
        threshold=ABS2_FILTER_THRESHOLD,
    )

    n_trials_after_abs2_filter = len(beh_aligned)
    n_trials_removed_abs2_filter = (
        n_trials_before_abs2_filter - n_trials_after_abs2_filter
    )

    print('\n===== ABS2 DIFFICULTY FILTER =====')
    print(f'  Rule: abs2 > {ABS2_FILTER_THRESHOLD:g}')
    print(f'  Trials before abs2 filter: {n_trials_before_abs2_filter}')
    print(f'  Trials with abs2 > {ABS2_FILTER_THRESHOLD:g}: {n_trials_after_abs2_filter}')
    print(f'  Trials removed: {n_trials_removed_abs2_filter}')

    strict_length_check(
        ep_t1_stim=ep_t1_stim,
        ep_t1_resp=ep_t1_resp,
        ep_t2_stim=ep_t2_stim,
        beh_aligned=beh_aligned,
    )

    print('\nAfter abs2 filter:')
    print(f'  Task1 Stim epochs:     {len(ep_t1_stim)}')
    print(f'  Task1 Response epochs: {len(ep_t1_resp)}')
    print(f'  Task2 Stimulus epochs: {len(ep_t2_stim)}')
    print(f'  Behavior rows:         {len(beh_aligned)}')

    # ============================================================
    # Save behavior used
    # ============================================================
    beh_aligned.to_csv(
        beh_used_path,
        index=False,
        encoding='utf-8-sig',
    )

    print(f'\nBehavior used saved to: {os.path.abspath(beh_used_path)}')

    # ============================================================
    # Labels
    # ============================================================
    y_acc1 = utils.compute_accuracy_from_epochs(
        ep_t1_stim,
        ep_t1_resp,
    )

    y_acc2 = beh_aligned['acc2'].astype(int).values

    abs1 = pd.to_numeric(beh_aligned['abs1'], errors='coerce')
    abs2 = pd.to_numeric(beh_aligned['abs2'], errors='coerce')
    w1 = pd.to_numeric(beh_aligned['w1'], errors='coerce')

    if abs1.isna().any():
        raise RuntimeError(
            'data_wide_wmPred 中 abs1 存在 NaN 或非数字值，'
            '无法定义 confidence label。'
        )

    if w1.isna().any():
        raise RuntimeError(
            f'fit_par 中 model=="{FIT_PAR_MODEL}" 的 w1 合并后存在 NaN 或非数字值，'
            '无法定义 confidence label。'
        )

    # ============================================================
    # Confidence label definition
    # ============================================================
    # 当前 trial 的 abs1 与该被试 fit_par 中 model=="sub2" 的 w1 比较：
    #
    # high confidence = 1 if abs1 >= w1
    # low confidence  = 0 if abs1 < w1
    #
    # 如果 abs1 == w1，默认归为 low confidence，即 label = 0。
    y_conf1 = (abs1 >= w1).astype(int).values

    # 保持原来的 y_conf2 命名和后续 Task2 decoding 结构不变；
    # Task2 也使用同一个 trial-level confidence label。
    y_conf2 = y_conf1.copy()

    correct_mask_t1 = np.asarray(y_acc1 == 1)
    correct_mask_t2 = np.asarray(y_acc2 == 1)

    print_label_counts('Task1 accuracy label', y_acc1)
    print_label_counts('Task2 accuracy label', y_acc2)
    print_label_counts('Task1 confidence / abs1 >= sub2.w1 label, all trials', y_conf1)
    print_label_counts('Task2 confidence / abs1 >= sub2.w1 label, all trials', y_conf2)

    print(f'\nCorrect-trial counts:')
    print(f'  Task1 correct trials: {correct_mask_t1.sum()} / {len(correct_mask_t1)}')
    print(f'  Task2 correct trials: {correct_mask_t2.sum()} / {len(correct_mask_t2)}')

    print('\nTask1 confidence label distribution by id_sess, all trials:')
    print(pd.crosstab(
        beh_aligned['id_sess'],
        y_conf1,
        rownames=['id_sess'],
        colnames=['abs1_lt_sub2_w1_group'],
    ))

    print('\nTask2 confidence label distribution by id_sess, all trials:')
    print(pd.crosstab(
        beh_aligned['id_sess'],
        y_conf2,
        rownames=['id_sess'],
        colnames=['abs1_lt_sub2_w1_group'],
    ))

    print('\nTask1 confidence label distribution by id_sess, correct trials only:')
    print(pd.crosstab(
        beh_aligned.loc[correct_mask_t1, 'id_sess'],
        y_conf1[correct_mask_t1],
        rownames=['id_sess'],
        colnames=['abs1_lt_sub2_w1_group_correct'],
    ))

    print('\nTask2 confidence label distribution by id_sess, correct trials only:')
    print(pd.crosstab(
        beh_aligned.loc[correct_mask_t2, 'id_sess'],
        y_conf2[correct_mask_t2],
        rownames=['id_sess'],
        colnames=['abs1_lt_sub2_w1_group_correct'],
    ))

    print('\nTask1 accuracy label distribution by id_sess:')
    print(pd.crosstab(
        beh_aligned['id_sess'],
        y_acc1,
        rownames=['id_sess'],
        colnames=['acc1_from_epochs'],
    ))

    print('\nTask2 accuracy label distribution by id_sess:')
    print(pd.crosstab(
        beh_aligned['id_sess'],
        y_acc2,
        rownames=['id_sess'],
        colnames=['acc2'],
    ))

    print('\nConfidence source check by id_sess:')
    print(pd.DataFrame({
        'id_sess': beh_aligned['id_sess'],
        'w1': w1,
        'abs1': abs1,
        'y_conf': y_conf1,
    }).groupby('id_sess').agg(
        n_trials=('y_conf', 'size'),
        w1_min=('w1', 'min'),
        w1_max=('w1', 'max'),
        abs1_min=('abs1', 'min'),
        abs1_max=('abs1', 'max'),
        n_low_conf=('y_conf', lambda x: int((x == 0).sum())),
        n_high_conf=('y_conf', lambda x: int((x == 1).sum())),
    ))

    # ============================================================
    # Data arrays
    # ============================================================
    X_t1_resp = ep_t1_resp.get_data(copy=False)
    X_t2_stim = ep_t2_stim.get_data(copy=False)

    times_t1 = ep_t1_resp.times
    times_t2 = ep_t2_stim.times

    if len(X_t1_resp) != len(y_conf1):
        raise RuntimeError(
            f'Task1 Response 和 y_conf1 样本数不一致: '
            f'X_t1_resp={len(X_t1_resp)}, y_conf1={len(y_conf1)}'
        )

    if len(X_t2_stim) != len(y_conf2):
        raise RuntimeError(
            f'Task2 Stimulus 和 y_conf2 样本数不一致: '
            f'X_t2_stim={len(X_t2_stim)}, y_conf2={len(y_conf2)}'
        )

    if len(X_t1_resp) != len(y_acc1):
        raise RuntimeError(
            f'Task1 Response 和 y_acc1 样本数不一致: '
            f'X_t1_resp={len(X_t1_resp)}, y_acc1={len(y_acc1)}'
        )

    if len(X_t2_stim) != len(y_acc2):
        raise RuntimeError(
            f'Task2 Stimulus 和 y_acc2 样本数不一致: '
            f'X_t2_stim={len(X_t2_stim)}, y_acc2={len(y_acc2)}'
        )

    X_t1_resp_correct = X_t1_resp[correct_mask_t1]
    y_conf1_correct = y_conf1[correct_mask_t1]

    X_t2_stim_correct = X_t2_stim[correct_mask_t2]
    y_conf2_correct = y_conf2[correct_mask_t2]

    print(f'\nData shape check:')
    print(f'  X_t1_resp all trials:       {X_t1_resp.shape}')
    print(f'  X_t1_resp correct trials:   {X_t1_resp_correct.shape}')
    print(f'  X_t2_stim all trials:       {X_t2_stim.shape}')
    print(f'  X_t2_stim correct trials:   {X_t2_stim_correct.shape}')

    # ============================================================
    # Decode 1: Task1 Response confidence all trials
    # ============================================================
    result_t1_all, t1_all_status, t1_all_msg = try_run_sliding_decoding(
        X=X_t1_resp,
        y=y_conf1,
        times=times_t1,
        subject=subject,
        analysis_name='Task1 Response: Confidence all trials',
        figure_prefix='Task1_Resp_Confidence_all_trials',
        figures_dir=figures_dir,
        test_size=test_size,
        n_splits=n_splits,
        random_state=random_state,
    )

    # ============================================================
    # Decode 2: Task1 Response confidence correct trials only
    # ============================================================
    result_t1_correct, t1_correct_status, t1_correct_msg = try_run_sliding_decoding(
        X=X_t1_resp_correct,
        y=y_conf1_correct,
        times=times_t1,
        subject=subject,
        analysis_name='Task1 Response: Confidence correct trials only',
        figure_prefix='Task1_Resp_Confidence_correct_trials',
        figures_dir=figures_dir,
        test_size=test_size,
        n_splits=n_splits,
        random_state=random_state,
    )

    # ============================================================
    # Decode 3: Task2 Stimulus confidence all trials
    # ============================================================
    result_t2_all, t2_all_status, t2_all_msg = try_run_sliding_decoding(
        X=X_t2_stim,
        y=y_conf2,
        times=times_t2,
        subject=subject,
        analysis_name='Task2 Stimulus: Confidence all trials',
        figure_prefix='Task2_Stim_Confidence_all_trials',
        figures_dir=figures_dir,
        test_size=test_size,
        n_splits=n_splits,
        random_state=random_state,
    )

    # ============================================================
    # Decode 4: Task2 Stimulus confidence correct trials only
    # ============================================================
    result_t2_correct, t2_correct_status, t2_correct_msg = try_run_sliding_decoding(
        X=X_t2_stim_correct,
        y=y_conf2_correct,
        times=times_t2,
        subject=subject,
        analysis_name='Task2 Stimulus: Confidence correct trials only',
        figure_prefix='Task2_Stim_Confidence_correct_trials',
        figures_dir=figures_dir,
        test_size=test_size,
        n_splits=n_splits,
        random_state=random_state,
    )

    # ============================================================
    # Decode 5: Task1 Response accuracy all trials
    # ============================================================
    result_t1_acc_all, t1_acc_all_status, t1_acc_all_msg = try_run_sliding_decoding(
        X=X_t1_resp,
        y=y_acc1,
        times=times_t1,
        subject=subject,
        analysis_name='Task1 Response: Accuracy all trials',
        figure_prefix='Task1_Resp_Accuracy_all_trials',
        figures_dir=figures_dir,
        test_size=test_size,
        n_splits=n_splits,
        random_state=random_state,
    )

    # ============================================================
    # Decode 6: Task2 Stimulus accuracy all trials
    # ============================================================
    result_t2_acc_all, t2_acc_all_status, t2_acc_all_msg = try_run_sliding_decoding(
        X=X_t2_stim,
        y=y_acc2,
        times=times_t2,
        subject=subject,
        analysis_name='Task2 Stimulus: Accuracy all trials',
        figure_prefix='Task2_Stim_Accuracy_all_trials',
        figures_dir=figures_dir,
        test_size=test_size,
        n_splits=n_splits,
        random_state=random_state,
    )

    # ============================================================
    # Save values
    # ============================================================
    save_dict = {
        'times_t1': times_t1,
        'times_t2': times_t2,

        'confidence_rule': CONFIDENCE_RULE,
        'fit_par_model': FIT_PAR_MODEL,
        'w1': w1.values,
        'abs1': abs1.values,
        'abs2': abs2.values,
        'abs2_filter_threshold': np.array(ABS2_FILTER_THRESHOLD),
        'abs2_filter_rule': np.array(ABS2_FILTER_RULE),
        'abs2_filter_keep_indices': abs2_filter_keep_indices,
        'n_trials_before_abs2_filter': np.array(n_trials_before_abs2_filter),
        'n_trials_after_abs2_filter': np.array(n_trials_after_abs2_filter),
        'n_trials_removed_abs2_filter': np.array(n_trials_removed_abs2_filter),

        'y_acc1': y_acc1,
        'y_acc2': y_acc2,
        'y_conf1': y_conf1,
        'y_conf2': y_conf2,

        'correct_mask_t1': correct_mask_t1,
        'correct_mask_t2': correct_mask_t2,
        'y_conf1_correct': y_conf1_correct,
        'y_conf2_correct': y_conf2_correct,

        'behavior_sessions': np.array(behavior_sessions, dtype=str),
        'eeg_sessions': np.array(keep_sessions, dtype=str),

        't1_all_status': t1_all_status,
        't1_all_message': t1_all_msg,
        't1_correct_status': t1_correct_status,
        't1_correct_message': t1_correct_msg,
        't2_all_status': t2_all_status,
        't2_all_message': t2_all_msg,
        't2_correct_status': t2_correct_status,
        't2_correct_message': t2_correct_msg,

        't1_acc_all_status': t1_acc_all_status,
        't1_acc_all_message': t1_acc_all_msg,
        't2_acc_all_status': t2_acc_all_status,
        't2_acc_all_message': t2_acc_all_msg,
    }

    add_result_to_save_dict(save_dict, prefix='t1_all_trials', result=result_t1_all)
    add_result_to_save_dict(save_dict, prefix='t1_correct_trials', result=result_t1_correct)
    add_result_to_save_dict(save_dict, prefix='t2_all_trials', result=result_t2_all)
    add_result_to_save_dict(save_dict, prefix='t2_correct_trials', result=result_t2_correct)

    add_result_to_save_dict(
        save_dict,
        prefix='t1_accuracy_all_trials',
        result=result_t1_acc_all,
    )

    add_result_to_save_dict(
        save_dict,
        prefix='t2_accuracy_all_trials',
        result=result_t2_acc_all,
    )

    np.savez(npz_path, **save_dict)

    print(f'\nNPZ saved to: {os.path.abspath(npz_path)}')
    print(f'===== DONE {subject} =====')

    overall_status = 'done'
    messages = []

    for label, status, msg in [
        ('t1_all', t1_all_status, t1_all_msg),
        ('t1_correct', t1_correct_status, t1_correct_msg),
        ('t2_all', t2_all_status, t2_all_msg),
        ('t2_correct', t2_correct_status, t2_correct_msg),
        ('t1_acc_all', t1_acc_all_status, t1_acc_all_msg),
        ('t2_acc_all', t2_acc_all_status, t2_acc_all_msg),
    ]:
        if status != 'done':
            messages.append(f'{label}: {msg}')

    if len(messages) > 0:
        overall_status = 'partial'

    return {
        'subject': subject,
        'status': overall_status,
        'message': '; '.join(messages) if messages else 'success',
        'n_trials': int(len(beh_aligned)),
        'n_trials_before_abs2_filter': int(n_trials_before_abs2_filter),
        'n_trials_removed_abs2_filter': int(n_trials_removed_abs2_filter),
        'n_correct_task1': int(correct_mask_t1.sum()),
        'n_correct_task2': int(correct_mask_t2.sum()),

        't1_all_status': t1_all_status,
        't1_correct_status': t1_correct_status,
        't2_all_status': t2_all_status,
        't2_correct_status': t2_correct_status,

        't1_acc_all_status': t1_acc_all_status,
        't2_acc_all_status': t2_acc_all_status,

        'behavior_sessions': ','.join(behavior_sessions),
        'eeg_sessions': ','.join(keep_sessions),
    }


# ============================================================
# Single-subject main
# ============================================================
def build_arg_parser():
    parser = argparse.ArgumentParser(
        description='Run one abs2>1 gated sliding condition for one subject.'
    )
    parser.add_argument('--subject', default=sub, help='Subject folder, e.g. sub18')
    parser.add_argument('--load-data', choices=tuple(CS.LOCK_CONFIGS), default=load_data)
    parser.add_argument('--decode-type', choices=CS.VALID_DECODE_TYPES, default=decode_type)
    parser.add_argument('--decode-method', choices=('sliding',), default=decode_method)
    parser.add_argument('--n-jobs', type=int, default=n_jobs)
    parser.add_argument('--skip-existing', action='store_true')
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()

    subject = str(args.subject).strip()
    if args.n_jobs < 1:
        raise ValueError('--n-jobs must be at least 1')
    request = utils.resolve_decoding_request(
        subject, args.load_data, args.decode_type, args.decode_method
    )

    print('Current working directory:', os.getcwd())

    clean_eeg_root = os.path.join(
        '..',
        '..',
        '..',
        'data',
        'clean_nondiscrete',
    )

    subject_dir = os.path.join(clean_eeg_root, subject)

    behavior_path = os.path.join(
        '..',
        '..',
        '..',
        'data',
        'behavior_for_behavior',
        'data_wide_wmPred.txt',
    )

    fit_par_path = os.path.join(
        os.path.dirname(behavior_path),
        FIT_PAR_FILENAME,
    )

    results_root = os.path.join(
        '..',
        '..',
        '..',
        'results',
        'decoding_idsess_abs2_gt1_nondiscrete',
    )

    figures_root = os.path.join(
        '..',
        '..',
        '..',
        'figures',
        'decoding_idsess_abs2_gt1_nondiscrete',
    )

    os.makedirs(results_root, exist_ok=True)
    os.makedirs(figures_root, exist_ok=True)

    # Keep the original decoding settings.
    test_size = 0.2
    n_splits = 100
    random_state = 12345
    resample_hz = 100

    print('================ SINGLE SUBJECT ABS2>1 DECODING START ================')
    print(f'subject: {subject}')
    print(f'subject_dir: {os.path.abspath(subject_dir)}')
    print(f'behavior_path: {os.path.abspath(behavior_path)}')
    print(f'fit_par_path: {os.path.abspath(fit_par_path)}')
    print(f'results_root: {os.path.abspath(results_root)}')
    print(f'figures_root: {os.path.abspath(figures_root)}')
    print(f'CONFIDENCE_RULE = {CONFIDENCE_RULE}')
    print(f'ABS2_FILTER_RULE = {ABS2_FILTER_RULE}')
    print(f'FIT_PAR_MODEL = {FIT_PAR_MODEL}')
    print(f'n_splits = {n_splits}')
    print(f'test_size = {test_size}')
    print(f'resample_hz = {resample_hz}')
    print(f'skip_existing = {args.skip_existing}')

    if not os.path.isdir(subject_dir):
        raise FileNotFoundError(
            f'Subject EEG directory not found:\n{os.path.abspath(subject_dir)}'
        )

    if not os.path.exists(behavior_path):
        raise FileNotFoundError(
            f'Behavior file not found:\n{os.path.abspath(behavior_path)}'
        )

    needs_fit_par = request['decode_type'] == 'w1'
    if needs_fit_par and not os.path.exists(fit_par_path):
        raise FileNotFoundError(
            f'fit_par file not found:\n{os.path.abspath(fit_par_path)}'
        )

    # Each process reads only what its selected target requires.
    df_pred = read_table_auto(behavior_path)
    df_fit_par = read_fit_par(fit_par_path) if needs_fit_par else None

    if 'abs2' not in df_pred.columns:
        raise RuntimeError(
            'data_wide_wmPred does not contain abs2; cannot apply abs2 > 1 filter.'
        )

    record = run_one_subject(
        subject_dir=subject_dir,
        df_pred=df_pred,
        df_fit_par=df_fit_par,
        behavior_path=behavior_path,
        results_root=results_root,
        figures_root=figures_root,
        test_size=test_size,
        n_splits=n_splits,
        random_state=random_state,
        resample_hz=resample_hz,
        skip_existing=args.skip_existing,
        request=request,
        n_jobs=args.n_jobs,
        result_suffix='gateabs2',
    )

    print('\n================ SINGLE SUBJECT SUMMARY ================')
    for key, value in record.items():
        print(f'{key}: {value}')
    print('================ SINGLE SUBJECT ABS2>1 DECODING DONE ================')
