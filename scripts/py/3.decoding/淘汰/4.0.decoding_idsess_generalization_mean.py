# -*- coding: utf-8 -*-
"""
Group mean and 2D cluster permutation for cross-task temporal generalization.

Input:
    results/cross_task_generalization/subXX/subXX_generalization_results.npz

Keys:
    scores_gen_acc
    scores_gen_conf
    scores_gen_conf_correct_trials

Confidence rule expected:
    high confidence = w1 > abs1
"""

import os
import re
from glob import glob
from shutil import copyfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from mne.stats import permutation_cluster_1samp_test

copyfile('../common_settings.py', 'common_settings.py')
copyfile('../utils.py', 'utils.py')

import common_settings as CS


N_PERM = 500
TAIL = 1
VMIN = 0.4
VMAX = 0.6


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


def load_group_matrix(files, score_key):
    mats = []
    subjects = []
    skipped = []

    times_train_ref = None
    times_test_ref = None

    for fp in files:
        sub = subject_from_path(fp)

        try:
            data = np.load(fp, allow_pickle=True)

            scores = safe_get(data, score_key)
            times_train = safe_get(data, 'times_train')
            times_test = safe_get(data, 'times_test')

            if scores is None:
                skipped.append({'subject': sub, 'file': fp, 'reason': f'missing {score_key}'})
                continue

            if times_train is None or times_test is None:
                skipped.append({'subject': sub, 'file': fp, 'reason': 'missing times'})
                continue

            if scores.ndim != 2:
                skipped.append({'subject': sub, 'file': fp, 'reason': f'{score_key} shape={scores.shape}'})
                continue

            if times_train_ref is None:
                times_train_ref = times_train
                times_test_ref = times_test
            else:
                if not np.allclose(times_train, times_train_ref) or not np.allclose(times_test, times_test_ref):
                    skipped.append({'subject': sub, 'file': fp, 'reason': 'time mismatch'})
                    continue

            mats.append(scores)
            subjects.append(sub)

        except Exception as e:
            skipped.append({'subject': sub, 'file': fp, 'reason': repr(e)})

    if len(mats) == 0:
        return None, None, None, [], skipped

    order = np.argsort([sub_number(s) for s in subjects])
    mats = [mats[i] for i in order]
    subjects = [subjects[i] for i in order]

    return np.stack(mats, axis=0), times_train_ref, times_test_ref, subjects, skipped


def cluster_perm_2d(mat_stack):
    n_sub = mat_stack.shape[0]
    X = mat_stack - CS.CHANCE_LEVEL

    threshold = stats.t.ppf(1 - CS.DEFAULT_ALPHA, df=n_sub - 1)

    T_obs, clusters, pvals, H0 = permutation_cluster_1samp_test(
        X,
        threshold=threshold,
        n_permutations=N_PERM,
        tail=TAIL,
        out_type='mask',
        n_jobs=1,
        verbose=False,
    )

    sig_mask = np.zeros_like(T_obs, dtype=bool)

    for mask, p in zip(clusters, pvals):
        if p <= CS.DEFAULT_ALPHA:
            sig_mask |= mask

    return {
        'mat_stack': mat_stack,
        'mean_mat': np.nanmean(mat_stack, axis=0),
        'sem_mat': np.nanstd(mat_stack, axis=0, ddof=1) / np.sqrt(n_sub),
        'T_obs': T_obs,
        'clusters_pvals': pvals,
        'sig_mask': sig_mask,
        'n_subjects': n_sub,
        'threshold': threshold,
    }


def plot_mean(mean_mat, sig_mask, times_train, times_test, title, save_path):
    fig, ax = plt.subplots(figsize=(8, 7))

    im = ax.imshow(
        mean_mat,
        origin='lower',
        interpolation='lanczos',
        extent=[times_test[0], times_test[-1], times_train[0], times_train[-1]],
        aspect='auto',
        cmap='RdBu_r',
        vmin=VMIN,
        vmax=VMAX,
    )

    if sig_mask.any():
        ax.contour(
            times_test,
            times_train,
            sig_mask.astype(int),
            levels=[0.5],
            colors='k',
            linewidths=1.2,
        )

    ax.axhline(0, color='k', lw=1)
    ax.axvline(0, color='k', lw=1)
    ax.set_xlabel('Testing time (s)')
    ax.set_ylabel('Training time (s)')
    ax.set_title(title)

    plt.colorbar(im, ax=ax, label='AUC')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def run_condition(files, score_key, title, prefix, out_dir, fig_dir):
    mat_stack, times_train, times_test, subjects, skipped = load_group_matrix(files, score_key)

    pd.DataFrame(skipped).to_csv(
        os.path.join(out_dir, f'{prefix}_skipped.csv'),
        index=False,
        encoding='utf-8-sig',
    )

    if mat_stack is None or mat_stack.shape[0] < 2:
        print(f'[SKIP] {title}: usable subjects < 2')
        return

    result = cluster_perm_2d(mat_stack)

    plot_mean(
        result['mean_mat'],
        result['sig_mask'],
        times_train,
        times_test,
        f'{title} (n={result["n_subjects"]})',
        os.path.join(fig_dir, f'{prefix}.png'),
    )

    rows = []
    for i, tr_t in enumerate(times_train):
        for j, te_t in enumerate(times_test):
            rows.append({
                'train_time': tr_t,
                'test_time': te_t,
                'mean_auc': result['mean_mat'][i, j],
                'sem_auc': result['sem_mat'][i, j],
                't_value_vs_0.5': result['T_obs'][i, j],
                'cluster_corrected_significant': int(result['sig_mask'][i, j]),
            })

    pd.DataFrame(rows).to_csv(
        os.path.join(out_dir, f'{prefix}_matrix_summary.csv'),
        index=False,
        encoding='utf-8-sig',
    )

    np.savez(
        os.path.join(out_dir, f'{prefix}_group_results.npz'),
        mat_stack=mat_stack,
        mean_mat=result['mean_mat'],
        sem_mat=result['sem_mat'],
        T_obs=result['T_obs'],
        clusters_pvals=result['clusters_pvals'],
        sig_mask=result['sig_mask'],
        times_train=times_train,
        times_test=times_test,
        subjects=np.array(subjects, dtype=str),
        confidence_rule=CS.CONFIDENCE_RULE,
        chance_level=CS.CHANCE_LEVEL,
        alpha=CS.DEFAULT_ALPHA,
        n_perm=N_PERM,
        tail=TAIL,
    )


if __name__ == "__main__":
    in_root = os.path.join(CS.RESULTS_ROOT, 'cross_task_generalization')
    out_dir = os.path.join(CS.RESULTS_ROOT, 'cross_task_generalization_mean')
    fig_dir = os.path.join(CS.FIGURES_ROOT, 'cross_task_generalization_mean')

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    files = sorted(glob(os.path.join(in_root, 'sub*', '*_generalization_results.npz')))

    run_condition(files, 'scores_gen_acc', 'Mean Generalization: Accuracy', 'mean_gen_accuracy', out_dir, fig_dir)
    run_condition(files, 'scores_gen_conf', 'Mean Generalization: Confidence all trials', 'mean_gen_confidence', out_dir, fig_dir)
    run_condition(files, 'scores_gen_conf_correct_trials', 'Mean Generalization: Confidence correct trials only', 'mean_gen_confidence_correct_trials', out_dir, fig_dir)

    print('DONE')