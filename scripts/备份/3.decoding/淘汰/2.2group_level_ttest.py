# -*- coding: utf-8 -*-
"""
Group-level t-test for confidence decoding by difficulty.

Input:
    results/decoding_confidence_by_difficulty/subXX/
        subXX_confidence_by_difficulty_scores.npz

Scores:
    t1_resp_conf_all_scores_mean
    t1_resp_conf_easy_scores_mean
    t1_resp_conf_hard_scores_mean
    t2_stim_conf_all_scores_mean
    t2_stim_conf_easy_scores_mean
    t2_stim_conf_hard_scores_mean
"""

import os
import re
from glob import glob
from shutil import copyfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

copyfile('../common_settings.py', 'common_settings.py')
copyfile('../utils.py', 'utils.py')

import common_settings as CS


def subject_from_path(fp):
    path = fp.replace('\\', '/')
    m = re.search(r'/(sub\d+)/', path)
    if m:
        return m.group(1)

    base = os.path.basename(fp)
    m = re.search(r'(sub\d+)', base)
    return m.group(1) if m else base


def sub_number(sub):
    m = re.search(r'\d+', sub)
    return int(m.group()) if m else 999999


def load_group_curves(files, score_key, time_key):
    rows = []
    skipped = []
    ref_times = None

    for fp in files:
        sub = subject_from_path(fp)

        try:
            data = np.load(fp, allow_pickle=True)

            if score_key not in data:
                skipped.append({'subject': sub, 'file': fp, 'reason': f'missing {score_key}'})
                continue

            if time_key not in data:
                skipped.append({'subject': sub, 'file': fp, 'reason': f'missing {time_key}'})
                continue

            score = np.asarray(data[score_key], dtype=float)
            times = np.asarray(data[time_key], dtype=float)

            if score.ndim != 1:
                skipped.append({'subject': sub, 'file': fp, 'reason': f'{score_key} shape={score.shape}'})
                continue

            if ref_times is None:
                ref_times = times
            else:
                if len(times) != len(ref_times) or not np.allclose(times, ref_times):
                    skipped.append({'subject': sub, 'file': fp, 'reason': 'time mismatch'})
                    continue

            rows.append({'subject': sub, 'score': score})

        except Exception as e:
            skipped.append({'subject': sub, 'file': fp, 'reason': repr(e)})

    if len(rows) == 0:
        raise RuntimeError(f'没有成功读取任何被试: {score_key}')

    rows = sorted(rows, key=lambda x: sub_number(x['subject']))

    subjects = [r['subject'] for r in rows]
    scores_all = np.vstack([r['score'] for r in rows])

    return scores_all, ref_times, subjects, skipped


def compute_ttest(scores_all, times):
    n_sub = scores_all.shape[0]

    mean_auc = np.nanmean(scores_all, axis=0)
    sem_auc = np.nanstd(scores_all, axis=0, ddof=1) / np.sqrt(n_sub)

    t_vals, p_two = stats.ttest_1samp(
        scores_all,
        popmean=CS.CHANCE_LEVEL,
        axis=0,
        nan_policy='omit',
    )

    p_vals = np.where(t_vals > 0, p_two / 2, 1 - p_two / 2)

    sig = (
        np.isfinite(p_vals)
        & (p_vals < CS.DEFAULT_ALPHA)
        & (mean_auc > CS.CHANCE_LEVEL)
    )

    return {
        'scores_all': scores_all,
        'times': times,
        'mean_auc': mean_auc,
        'sem_auc': sem_auc,
        't_vals': t_vals,
        'p_vals': p_vals,
        'p_two': p_two,
        'sig': sig,
        'n_sub': n_sub,
    }


def plot_result(result, title, save_path):
    times = result['times']
    mean_auc = result['mean_auc']
    sem_auc = result['sem_auc']

    plt.figure(figsize=(10, 5))
    plt.plot(times, mean_auc, lw=2, label=f'Group mean AUC (n={result["n_sub"]})')
    plt.fill_between(times, mean_auc - sem_auc, mean_auc + sem_auc, alpha=0.25)
    plt.axhline(CS.CHANCE_LEVEL, color='k', linestyle='--')
    plt.axvline(0, color='k', linestyle='-')

    if result['sig'].any():
        idx = np.where(result['sig'])[0]
        plt.scatter(times[idx], mean_auc[idx], s=10, color='orange', label='p < 0.05 uncorrected')

    plt.xlabel('Time (s)')
    plt.ylabel('AUC')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def run_condition(files, score_key, time_key, title, prefix, out_dir, fig_dir):
    scores_all, times, subjects, skipped = load_group_curves(files, score_key, time_key)
    result = compute_ttest(scores_all, times)

    df = pd.DataFrame({
        'time': times,
        'mean_auc': result['mean_auc'],
        'sem_auc': result['sem_auc'],
        't_value': result['t_vals'],
        'p_value_one_tailed': result['p_vals'],
        'p_value_two_tailed': result['p_two'],
        'significant_uncorrected': result['sig'].astype(int),
    })

    df.to_csv(os.path.join(out_dir, f'{prefix}_group_ttest.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(skipped).to_csv(os.path.join(out_dir, f'{prefix}_skipped.csv'), index=False, encoding='utf-8-sig')

    with open(os.path.join(out_dir, f'{prefix}_subjects.txt'), 'w', encoding='utf-8') as f:
        for sub in subjects:
            f.write(f'{sub}\n')

    plot_result(result, title, os.path.join(fig_dir, f'{prefix}_group_ttest.png'))

    np.savez(
        os.path.join(out_dir, f'{prefix}_group_ttest_results.npz'),
        scores_all=scores_all,
        times=times,
        subjects=np.array(subjects, dtype=str),
        mean_auc=result['mean_auc'],
        sem_auc=result['sem_auc'],
        t_vals=result['t_vals'],
        p_vals=result['p_vals'],
        p_two=result['p_two'],
        sig=result['sig'],
    )


if __name__ == "__main__":
    in_root = os.path.join(CS.RESULTS_ROOT, 'decoding_confidence_by_difficulty')
    out_dir = os.path.join(CS.RESULTS_ROOT, 'group_ttest_confidence_by_difficulty')
    fig_dir = os.path.join(CS.FIGURES_ROOT, 'group_ttest_confidence_by_difficulty')

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    files = sorted(glob(os.path.join(in_root, 'sub*', '*_confidence_by_difficulty_scores.npz')))

    conditions = [
        ('t1_resp_conf_all_scores_mean', 'times_t1_resp', 'Task1 Response confidence all', 't1_resp_conf_all'),
        ('t1_resp_conf_easy_scores_mean', 'times_t1_resp', 'Task1 Response confidence easy', 't1_resp_conf_easy'),
        ('t1_resp_conf_hard_scores_mean', 'times_t1_resp', 'Task1 Response confidence hard', 't1_resp_conf_hard'),
        ('t2_stim_conf_all_scores_mean', 'times_t2_stim', 'Task2 Stimulus confidence all', 't2_stim_conf_all'),
        ('t2_stim_conf_easy_scores_mean', 'times_t2_stim', 'Task2 Stimulus confidence easy', 't2_stim_conf_easy'),
        ('t2_stim_conf_hard_scores_mean', 'times_t2_stim', 'Task2 Stimulus confidence hard', 't2_stim_conf_hard'),
    ]

    for score_key, time_key, title, prefix in conditions:
        run_condition(files, score_key, time_key, title, prefix, out_dir, fig_dir)

    print('DONE')