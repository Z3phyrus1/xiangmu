# -*- coding: utf-8 -*-
"""
Group-level subject-wise mean for sliding decoding results from 5.1.

Input:
    results/decoding_idsess/subXX/
        subXX_Task1Resp_Task2Stim_Confidence_Accuracy_scores.npz
"""

import os
import re
import glob
from shutil import copyfile

import numpy as np
import pandas as pd
from mne.stats import permutation_cluster_1samp_test

copyfile('../common_settings.py', 'common_settings.py')
copyfile('../utils.py', 'utils.py')

import common_settings as CS
import utils


METRICS = {
    't1_resp_conf_all': {
        'score_key': 't1_resp_conf_all_trials_scores',
        'time_key': 'times_t1_resp',
        'title': 'Task1 Response - Confidence all trials',
        'fname': 'group_sub_t1_resp_conf_all_trials',
    },
    't1_resp_conf_correct': {
        'score_key': 't1_resp_conf_correct_trials_scores',
        'time_key': 'times_t1_resp',
        'title': 'Task1 Response - Confidence correct trials only',
        'fname': 'group_sub_t1_resp_conf_correct_trials',
    },
    't1_resp_accuracy': {
        'score_key': 't1_resp_accuracy_all_trials_scores',
        'time_key': 'times_t1_resp',
        'title': 'Task1 Response - Accuracy acc1',
        'fname': 'group_sub_t1_resp_accuracy_all_trials',
    },
    't2_stim_conf_all': {
        'score_key': 't2_stim_conf_all_trials_scores',
        'time_key': 'times_t2_stim',
        'title': 'Task2 Stimulus - Confidence all trials',
        'fname': 'group_sub_t2_stim_conf_all_trials',
    },
    't2_stim_conf_correct': {
        'score_key': 't2_stim_conf_correct_trials_scores',
        'time_key': 'times_t2_stim',
        'title': 'Task2 Stimulus - Confidence correct trials only',
        'fname': 'group_sub_t2_stim_conf_correct_trials',
    },
    't2_stim_accuracy': {
        'score_key': 't2_stim_accuracy_all_trials_scores',
        'time_key': 'times_t2_stim',
        'title': 'Task2 Stimulus - Accuracy acc2',
        'fname': 'group_sub_t2_stim_accuracy_all_trials',
    },
}


def safe_get(data, key):
    if key not in data:
        return None

    x = data[key]

    if isinstance(x, np.ndarray) and x.dtype == object and x.shape == ():
        x = x.item()

    x = np.asarray(x)

    if x.size == 0:
        return None

    return x


def subject_from_path(fp):
    path = fp.replace('\\', '/')
    m = re.search(r'/(sub\d+)/', path)

    if m:
        return m.group(1)

    base = os.path.basename(fp)
    m = re.search(r'(sub\d+)', base)

    return m.group(1) if m else None


def sub_number(sub):
    m = re.search(r'\d+', sub)
    return int(m.group()) if m else 999999


def to_curve(scores, n_times):
    scores = np.asarray(scores)

    if scores.ndim == 2:
        if scores.shape[1] != n_times:
            return None
        return scores.mean(axis=0)

    if scores.ndim == 1:
        if scores.shape[0] != n_times:
            return None
        return scores

    return None


def find_files(root):
    return sorted(
        glob.glob(
            os.path.join(root, 'sub*', '*_Task1Resp_Task2Stim_Confidence_Accuracy_scores.npz')
        ),
        key=lambda fp: sub_number(subject_from_path(fp) or 'sub999999'),
    )


def load_metric(files, metric_key, score_key, time_key):
    by_sub = {}
    skipped = []
    time_ref = None

    for fp in files:
        sub = subject_from_path(fp)

        try:
            data = np.load(fp, allow_pickle=True)

            times = safe_get(data, time_key)
            scores = safe_get(data, score_key)

            if times is None:
                skipped.append({'subject': sub, 'file': fp, 'metric': metric_key, 'reason': f'missing {time_key}'})
                continue

            if scores is None:
                skipped.append({'subject': sub, 'file': fp, 'metric': metric_key, 'reason': f'missing {score_key}'})
                continue

            if time_ref is None:
                time_ref = times
            else:
                if len(times) != len(time_ref) or not np.allclose(times, time_ref):
                    skipped.append({'subject': sub, 'file': fp, 'metric': metric_key, 'reason': 'time mismatch'})
                    continue

            curve = to_curve(scores, len(time_ref))

            if curve is None:
                skipped.append({'subject': sub, 'file': fp, 'metric': metric_key, 'reason': f'bad score shape={scores.shape}'})
                continue

            if sub not in by_sub:
                by_sub[sub] = []

            by_sub[sub].append(curve)

        except Exception as e:
            skipped.append({'subject': sub, 'file': fp, 'metric': metric_key, 'reason': repr(e)})

    return by_sub, time_ref, skipped


def build_subject_matrix(by_sub):
    arr = []
    subjects = []
    file_count = {}

    for sub in sorted(by_sub.keys(), key=sub_number):
        curves = by_sub[sub]

        if len(curves) == 0:
            continue

        mat = np.vstack(curves)
        arr.append(mat.mean(axis=0))
        subjects.append(sub)
        file_count[sub] = mat.shape[0]

    if len(arr) == 0:
        return None, [], {}

    return np.vstack(arr), subjects, file_count


def run_metric(files, metric_key, cfg, out_dir, fig_dir):
    by_sub, times, skipped = load_metric(
        files,
        metric_key,
        cfg['score_key'],
        cfg['time_key'],
    )

    skipped_path = os.path.join(out_dir, f'{cfg["fname"]}_skipped.csv')
    pd.DataFrame(skipped).to_csv(skipped_path, index=False, encoding='utf-8-sig')

    if times is None:
        print(f'[SKIP] {cfg["title"]}: missing times')
        return None

    arr_subj, subjects, file_count = build_subject_matrix(by_sub)

    if arr_subj is None or arr_subj.shape[0] < 2:
        print(f'[SKIP] {cfg["title"]}: subjects < 2')
        return None

    mean = arr_subj.mean(axis=0)
    sem = arr_subj.std(axis=0, ddof=1) / np.sqrt(arr_subj.shape[0])

    cluster_stats = permutation_cluster_1samp_test(
        arr_subj - CS.CHANCE_LEVEL,
        tail=1,
        n_permutations=CS.DEFAULT_N_PERMUTATIONS,
        seed=CS.DEFAULT_RANDOM_STATE,
        n_jobs=1,
        out_type='mask',
        verbose=False,
    )

    T_obs, clusters, cluster_p_vals, H0 = cluster_stats

    sig_mask = np.zeros_like(T_obs, dtype=bool)

    for clu, p in zip(clusters, cluster_p_vals):
        if p <= CS.DEFAULT_ALPHA:
            mask = np.asarray(clu)

            if mask.dtype == bool:
                sig_mask |= mask
            elif isinstance(clu, tuple) and len(clu) == 1:
                m = np.zeros_like(T_obs, dtype=bool)
                m[clu[0]] = True
                sig_mask |= m

    fig_path = os.path.join(fig_dir, f'{cfg["fname"]}.png')

    utils.plot_with_cluster_highlight(
        times=times,
        scores_mean=mean,
        scores_sem=sem,
        permutation_result=cluster_stats,
        title=f'{cfg["title"]} (n_sub={arr_subj.shape[0]})',
        save_path=fig_path,
        chance_level=CS.CHANCE_LEVEL,
    )

    pd.DataFrame({
        'time': times,
        'mean_auc': mean,
        'sem_auc': sem,
        't_value_vs_0.5': T_obs,
        'cluster_corrected_significant': sig_mask.astype(int),
    }).to_csv(
        os.path.join(out_dir, f'{cfg["fname"]}_group_summary.csv'),
        index=False,
        encoding='utf-8-sig',
    )

    df_mat = pd.DataFrame(arr_subj, columns=[f'{t:.3f}' for t in times])
    df_mat.insert(0, 'subject', subjects)
    df_mat.to_csv(
        os.path.join(out_dir, f'{cfg["fname"]}_subject_by_time.csv'),
        index=False,
        encoding='utf-8-sig',
    )

    np.savez(
        os.path.join(out_dir, f'{cfg["fname"]}_group_results.npz'),
        times=times,
        subject_scores=arr_subj,
        subjects=np.array(subjects, dtype=str),
        mean=mean,
        sem=sem,
        T_obs=T_obs,
        cluster_p_vals=cluster_p_vals,
        sig_mask=sig_mask,
        chance_level=CS.CHANCE_LEVEL,
        confidence_rule=CS.CONFIDENCE_RULE,
    )

    return {
        'metric': metric_key,
        'title': cfg['title'],
        'n_subjects': arr_subj.shape[0],
        'n_times': arr_subj.shape[1],
        'n_sig_points': int(sig_mask.sum()),
        'min_cluster_p': float(np.nanmin(cluster_p_vals)) if len(cluster_p_vals) > 0 else np.nan,
    }


if __name__ == "__main__":
    in_root = os.path.join(CS.RESULTS_ROOT, 'decoding_idsess')
    out_dir = os.path.join(CS.RESULTS_ROOT, 'decoding_idsess_mean')
    fig_dir = os.path.join(CS.FIGURES_ROOT, 'decoding_idsess_mean')

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    files = find_files(in_root)

    if len(files) == 0:
        raise RuntimeError(
            f'没有找到 5.1 输出文件。\n'
            f'搜索目录: {os.path.abspath(in_root)}'
        )

    rows = []

    for metric_key, cfg in METRICS.items():
        result = run_metric(files, metric_key, cfg, out_dir, fig_dir)

        if result is not None:
            rows.append(result)

    pd.DataFrame(rows).to_csv(
        os.path.join(out_dir, 'group_sliding_summary_overview.csv'),
        index=False,
        encoding='utf-8-sig',
    )

    print('DONE')