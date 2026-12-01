# -*- coding: utf-8 -*-
"""
Plot sliding decoding figures from existing single-subject npz files.

This script does NOT rerun decoding.
It only reads existing npz results and generates sliding decoding figures.

Input:
    /home/ChenQi_13/xiangmu/results/decoding_idsess/subXX/
        subXX_Task1Resp_Task2Stim_Confidence_Accuracy_scores.npz

Output:
    /home/ChenQi_13/xiangmu/figures/decoding_idsess/subXX/
        PNG figures for all available sliding decoding curves.

Run:
    python3 plot_sliding_from_existing_npz.py
"""

import os
import re
from glob import glob

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ============================================================
# Basic settings
# ============================================================

CHANCE_LEVEL = 0.5


# ============================================================
# Paths
# ============================================================

def get_project_root():
    """
    This script can be placed in either:

        /home/ChenQi_13/xiangmu/scripts/py/3.decoding(remote)
        /home/ChenQi_13/xiangmu/scripts/py/bash_decoding_jobs_all

    In both cases:
        ../../../ -> /home/ChenQi_13/xiangmu
    """
    this_dir = os.path.dirname(os.path.abspath(__file__))

    project_root = os.path.abspath(
        os.path.join(
            this_dir,
            '..',
            '..',
            '..'
        )
    )

    return project_root


PROJECT_ROOT = get_project_root()

RESULTS_DIR = os.path.join(
    PROJECT_ROOT,
    'results',
    'decoding_idsess'
)

FIGURES_DIR = os.path.join(
    PROJECT_ROOT,
    'figures',
    'decoding_idsess'
)


# ============================================================
# Utility functions
# ============================================================

def subject_from_path(fp):
    path = fp.replace('\\', '/')

    m = re.search(r'/(sub\d+)/', path)

    if m:
        return m.group(1)

    base = os.path.basename(fp)

    m = re.search(r'(sub\d+)', base)

    if m:
        return m.group(1)

    return os.path.splitext(base)[0]


def sub_number(sub):
    m = re.search(r'\d+', sub)

    if m:
        return int(m.group())

    return 999999


def list_npz_keys(data):
    keys = list(data.keys())
    keys = sorted(keys)
    return keys


def find_first_existing_key(data, candidate_keys):
    for key in candidate_keys:
        if key in data:
            return key

    return None


def find_key_by_keywords(data, include_words, exclude_words=None):
    """
    Fallback fuzzy key finder.

    include_words:
        all words must appear in the key.

    exclude_words:
        no words may appear in the key.
    """
    if exclude_words is None:
        exclude_words = []

    keys = list_npz_keys(data)

    matches = []

    for key in keys:
        key_low = key.lower()

        ok = True

        for w in include_words:
            if w.lower() not in key_low:
                ok = False
                break

        if not ok:
            continue

        for w in exclude_words:
            if w.lower() in key_low:
                ok = False
                break

        if ok:
            matches.append(key)

    if len(matches) == 0:
        return None

    # Prefer raw scores over mean if both exist
    raw_matches = [
        k for k in matches
        if not k.endswith('_mean') and not k.endswith('_sem')
    ]

    if len(raw_matches) > 0:
        return sorted(raw_matches)[0]

    return sorted(matches)[0]


def get_times_from_npz(data, candidate_time_keys, score_len=None):
    """
    Try candidate time keys first.
    If none found, search any key containing 'time'.
    """
    time_key = find_first_existing_key(
        data,
        candidate_time_keys
    )

    if time_key is None:
        all_time_keys = [
            key for key in list_npz_keys(data)
            if 'time' in key.lower()
        ]

        if score_len is not None:
            for key in all_time_keys:
                arr = np.asarray(data[key])

                if arr.ndim == 1 and len(arr) == score_len:
                    time_key = key
                    break

        if time_key is None and len(all_time_keys) > 0:
            time_key = all_time_keys[0]

    if time_key is None:
        raise KeyError(
            'Missing time key. Candidate time keys were: {}'.format(
                candidate_time_keys
            )
        )

    times = np.asarray(
        data[time_key],
        dtype=float
    )

    if times.ndim != 1:
        raise ValueError(
            '{} has unsupported shape: {}'.format(
                time_key,
                times.shape
            )
        )

    return times, time_key


def get_mean_sem_from_npz(data, candidate_score_keys):
    """
    Support several possible saving styles.

    1. score_key = shape (n_splits, n_times)
       -> mean and SEM across splits.

    2. score_key = shape (n_times,)
       -> SEM is set to 0.

    3. score_key + '_mean'
       score_key + '_sem'

    Returns:
        mean, sem, used_score_key
    """

    score_key = find_first_existing_key(
        data,
        candidate_score_keys
    )

    if score_key is None:
        # Try mean keys
        candidate_mean_keys = [
            key + '_mean'
            for key in candidate_score_keys
        ]

        score_key = find_first_existing_key(
            data,
            candidate_mean_keys
        )

    if score_key is None:
        raise KeyError(
            'Missing score key. Candidate score keys were: {}'.format(
                candidate_score_keys
            )
        )

    # Case 1/2: direct score key exists
    if score_key in data and not score_key.endswith('_mean'):
        arr = np.asarray(
            data[score_key],
            dtype=float
        )

        if arr.ndim == 1:
            mean = arr
            sem = np.zeros_like(mean)

        elif arr.ndim == 2:
            mean = np.nanmean(
                arr,
                axis=0
            )

            n = np.sum(
                np.isfinite(arr),
                axis=0
            )

            sd = np.nanstd(
                arr,
                axis=0,
                ddof=1
            )

            sem = sd / np.sqrt(
                np.maximum(n, 1)
            )

        else:
            raise ValueError(
                '{} has unsupported shape: {}'.format(
                    score_key,
                    arr.shape
                )
            )

        return mean, sem, score_key

    # Case 3: mean key
    if score_key.endswith('_mean'):
        mean = np.asarray(
            data[score_key],
            dtype=float
        )

        base_key = score_key[:-5]
        sem_key = base_key + '_sem'

        if sem_key in data:
            sem = np.asarray(
                data[sem_key],
                dtype=float
            )
        else:
            sem = np.zeros_like(mean)

        return mean, sem, score_key

    raise KeyError(
        'Could not read score key: {}'.format(score_key)
    )


def plot_curve(
    times,
    mean,
    sem,
    title,
    save_path
):
    os.makedirs(
        os.path.dirname(save_path),
        exist_ok=True
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.plot(
        times,
        mean,
        lw=2,
        label='AUC'
    )

    ax.fill_between(
        times,
        mean - sem,
        mean + sem,
        alpha=0.25,
        linewidth=0
    )

    ax.axhline(
        CHANCE_LEVEL,
        color='k',
        linestyle='--',
        lw=1,
        label='Chance'
    )

    ax.axvline(
        0,
        color='k',
        linestyle='-',
        lw=1,
        alpha=0.6
    )

    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Decoding performance (AUC)')
    ax.set_title(title)
    ax.legend(loc='best')
    ax.grid(alpha=0.2)

    try:
        ymin = np.nanmin(
            mean - sem
        )

        ymax = np.nanmax(
            mean + sem
        )

        ax.set_ylim(
            min(
                CHANCE_LEVEL - 0.05,
                ymin - 0.02
            ),
            max(
                CHANCE_LEVEL + 0.05,
                ymax + 0.02
            )
        )

    except Exception:
        pass

    fig.tight_layout()

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches='tight'
    )

    plt.close(fig)

    print('[SAVE] {}'.format(save_path))


# ============================================================
# Condition definitions
# ============================================================

def get_condition_definitions():
    """
    Each condition contains many aliases because your existing npz files may
    have been saved by different script versions.
    """

    conditions = [
        {
            'name': 't1_resp_conf_all',
            'title': 'Task1 Response Confidence All Trials',
            'filename_suffix': 't1_resp_conf_all_trials_sliding',
            'score_candidates': [
                't1_resp_conf_all_trials_scores',
                't1_resp_conf_all_scores',
                't1_resp_conf_scores',
                'scores_t1_conf',
                'scores_t1_resp_conf',
                'scores_t1_conf_all',
                'scores_task1_conf',
                'scores_task1_response_conf',
            ],
            'time_candidates': [
                'times_t1_resp',
                'times_t1',
                'times_task1',
                'times_task1_resp',
                'times_task1_response',
            ],
            'fuzzy_include': [
                't1',
                'conf'
            ],
            'fuzzy_exclude': [
                'correct',
                'acc',
                'easy',
                'hard'
            ],
        },
        {
            'name': 't1_resp_conf_correct',
            'title': 'Task1 Response Confidence Correct Trials',
            'filename_suffix': 't1_resp_conf_correct_trials_sliding',
            'score_candidates': [
                't1_resp_conf_correct_trials_scores',
                't1_resp_conf_correct_scores',
                'scores_t1_conf_correct',
                'scores_t1_resp_conf_correct',
                'scores_task1_conf_correct',
                'scores_task1_response_conf_correct',
            ],
            'time_candidates': [
                'times_t1_resp',
                'times_t1',
                'times_task1',
                'times_task1_resp',
                'times_task1_response',
            ],
            'fuzzy_include': [
                't1',
                'conf',
                'correct'
            ],
            'fuzzy_exclude': [
                'acc',
                'easy',
                'hard'
            ],
        },
        {
            'name': 't1_resp_accuracy_all',
            'title': 'Task1 Response Accuracy All Trials',
            'filename_suffix': 't1_resp_accuracy_all_trials_sliding',
            'score_candidates': [
                't1_resp_accuracy_all_trials_scores',
                't1_resp_accuracy_scores',
                'scores_t1_acc',
                'scores_t1_resp_acc',
                'scores_task1_acc',
                'scores_task1_response_acc',
                'scores_t1_accuracy',
            ],
            'time_candidates': [
                'times_t1_resp',
                'times_t1',
                'times_task1',
                'times_task1_resp',
                'times_task1_response',
            ],
            'fuzzy_include': [
                't1',
                'acc'
            ],
            'fuzzy_exclude': [
                'correct',
                'conf',
                'easy',
                'hard'
            ],
        },
        {
            'name': 't2_stim_conf_all',
            'title': 'Task2 Stimulus Confidence All Trials',
            'filename_suffix': 't2_stim_conf_all_trials_sliding',
            'score_candidates': [
                't2_stim_conf_all_trials_scores',
                't2_stim_conf_all_scores',
                't2_stim_conf_scores',
                'scores_t2_conf',
                'scores_t2_stim_conf',
                'scores_t2_conf_all',
                'scores_task2_conf',
                'scores_task2_stim_conf',
                'scores_task2_stimulus_conf',
            ],
            'time_candidates': [
                'times_t2_stim',
                'times_t2',
                'times_task2',
                'times_task2_stim',
                'times_task2_stimulus',
            ],
            'fuzzy_include': [
                't2',
                'conf'
            ],
            'fuzzy_exclude': [
                'correct',
                'acc',
                'easy',
                'hard'
            ],
        },
        {
            'name': 't2_stim_conf_correct',
            'title': 'Task2 Stimulus Confidence Correct Trials',
            'filename_suffix': 't2_stim_conf_correct_trials_sliding',
            'score_candidates': [
                't2_stim_conf_correct_trials_scores',
                't2_stim_conf_correct_scores',
                'scores_t2_conf_correct',
                'scores_t2_stim_conf_correct',
                'scores_task2_conf_correct',
                'scores_task2_stim_conf_correct',
                'scores_task2_stimulus_conf_correct',
            ],
            'time_candidates': [
                'times_t2_stim',
                'times_t2',
                'times_task2',
                'times_task2_stim',
                'times_task2_stimulus',
            ],
            'fuzzy_include': [
                't2',
                'conf',
                'correct'
            ],
            'fuzzy_exclude': [
                'acc',
                'easy',
                'hard'
            ],
        },
        {
            'name': 't2_stim_accuracy_all',
            'title': 'Task2 Stimulus Accuracy All Trials',
            'filename_suffix': 't2_stim_accuracy_all_trials_sliding',
            'score_candidates': [
                't2_stim_accuracy_all_trials_scores',
                't2_stim_accuracy_scores',
                'scores_t2_acc',
                'scores_t2_stim_acc',
                'scores_task2_acc',
                'scores_task2_stim_acc',
                'scores_task2_stimulus_acc',
                'scores_t2_accuracy',
            ],
            'time_candidates': [
                'times_t2_stim',
                'times_t2',
                'times_task2',
                'times_task2_stim',
                'times_task2_stimulus',
            ],
            'fuzzy_include': [
                't2',
                'acc'
            ],
            'fuzzy_exclude': [
                'correct',
                'conf',
                'easy',
                'hard'
            ],
        },
    ]

    return conditions


# ============================================================
# Main plotting logic
# ============================================================

def resolve_score_key(data, cond):
    key = find_first_existing_key(
        data,
        cond['score_candidates']
    )

    if key is not None:
        return key

    mean_key = find_first_existing_key(
        data,
        [
            k + '_mean'
            for k in cond['score_candidates']
        ]
    )

    if mean_key is not None:
        return mean_key

    fuzzy_key = find_key_by_keywords(
        data,
        cond['fuzzy_include'],
        cond['fuzzy_exclude']
    )

    return fuzzy_key


def plot_one_file(npz_path):
    sub = subject_from_path(npz_path)

    out_dir = os.path.join(
        FIGURES_DIR,
        sub
    )

    os.makedirs(
        out_dir,
        exist_ok=True
    )

    print('')
    print('-' * 100)
    print(sub)
    print(npz_path)

    data = np.load(
        npz_path,
        allow_pickle=True
    )

    keys = list_npz_keys(data)

    print('Available keys:')
    for key in keys:
        try:
            arr = np.asarray(data[key])
            print('  {}  shape={}'.format(key, arr.shape))
        except Exception:
            print('  {}'.format(key))

    conditions = get_condition_definitions()

    saved = 0
    skipped = []

    for cond in conditions:
        try:
            used_score_key = resolve_score_key(
                data,
                cond
            )

            if used_score_key is None:
                raise KeyError(
                    'No matched score key for condition: {}'.format(
                        cond['name']
                    )
                )

            mean, sem, actual_score_key = get_mean_sem_from_npz(
                data,
                [used_score_key]
            )

            times, actual_time_key = get_times_from_npz(
                data,
                cond['time_candidates'],
                score_len=len(mean)
            )

            if len(times) != len(mean):
                raise ValueError(
                    'time/score length mismatch: {}={}, {}={}'.format(
                        actual_time_key,
                        len(times),
                        actual_score_key,
                        len(mean)
                    )
                )

            save_path = os.path.join(
                out_dir,
                '{}_{}.png'.format(
                    sub,
                    cond['filename_suffix']
                )
            )

            title = '{} {}'.format(
                sub,
                cond['title']
            )

            print(
                '[PLOT] {} | score_key={} | time_key={}'.format(
                    cond['name'],
                    actual_score_key,
                    actual_time_key
                )
            )

            plot_curve(
                times=times,
                mean=mean,
                sem=sem,
                title=title,
                save_path=save_path
            )

            saved += 1

        except Exception as e:
            msg = '{} | {}: {}'.format(
                sub,
                cond['name'],
                repr(e)
            )

            print('[SKIP] {}'.format(msg))

            skipped.append(msg)

    return saved, skipped


def main():
    print('=' * 100)
    print('PLOT SLIDING FIGURES FROM EXISTING NPZ')
    print('=' * 100)
    print('PROJECT_ROOT = {}'.format(PROJECT_ROOT))
    print('RESULTS_DIR  = {}'.format(RESULTS_DIR))
    print('FIGURES_DIR  = {}'.format(FIGURES_DIR))

    pattern = os.path.join(
        RESULTS_DIR,
        'sub*',
        '*Task1Resp_Task2Stim_Confidence_Accuracy_scores.npz'
    )

    files = sorted(
        glob(pattern),
        key=lambda x: sub_number(
            subject_from_path(x)
        )
    )

    print('')
    print('Found npz files: {}'.format(len(files)))

    if len(files) == 0:
        raise RuntimeError(
            'No npz files found with pattern: {}'.format(pattern)
        )

    total_saved = 0
    all_skipped = []

    for fp in files:
        saved, skipped = plot_one_file(fp)

        total_saved += saved
        all_skipped.extend(skipped)

    print('')
    print('=' * 100)
    print('DONE')
    print('Total saved figures: {}'.format(total_saved))
    print('Total skipped plots: {}'.format(len(all_skipped)))

    if len(all_skipped) > 0:
        os.makedirs(
            FIGURES_DIR,
            exist_ok=True
        )

        skipped_log = os.path.join(
            FIGURES_DIR,
            'plot_sliding_from_existing_npz_skipped.txt'
        )

        with open(
            skipped_log,
            'w',
            encoding='utf-8'
        ) as f:
            for msg in all_skipped:
                f.write(msg + '\n')

        print('Skipped log saved to: {}'.format(skipped_log))


if __name__ == '__main__':
    main()