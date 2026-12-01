# -*- coding: utf-8 -*-
"""
Batch confidence decoding by difficulty.

Decoding label:
    y_conf = 1 if w1 > abs1
    y_conf = 0 if w1 <= abs1

Difficulty grouping:
    y_difficulty = 1 if abs1 > 1
    y_difficulty = 0 if abs1 <= 1
"""

import os
import re
import traceback
from glob import glob
from shutil import copyfile

import numpy as np
import pandas as pd
import mne

from mne.stats import permutation_cluster_1samp_test

copyfile('../common_settings.py', 'common_settings.py')
copyfile('../utils.py', 'utils.py')

import common_settings as CS
import utils


def get_subject_dirs(clean_eeg_root):
    dirs = sorted(glob(os.path.join(clean_eeg_root, 'sub*')))
    dirs = [d for d in dirs if os.path.isdir(d)]

    def sub_number(path):
        m = re.search(r'\d+', os.path.basename(path))
        return int(m.group()) if m else 999999

    return sorted(dirs, key=sub_number)


def run_one_condition(X, y, times, subject, condition_name, prefix, figures_dir, random_state):
    print('\n' + '=' * 80)
    print(condition_name)

    try:
        result = utils.run_sliding_decoding_core(
            X=X,
            y=y,
            times=times,
            random_state=random_state,
            test_size=CS.DEFAULT_TEST_SIZE,
            n_splits=CS.DEFAULT_N_SPLITS,
            n_jobs=1,
        )

        T_obs, clusters, cluster_p_vals, H0 = permutation_cluster_1samp_test(
            result['scores'] - CS.CHANCE_LEVEL,
            n_permutations=CS.DEFAULT_N_PERMUTATIONS,
            tail=1,
            threshold=None,
            out_type='mask',
            seed=random_state,
            n_jobs=1,
            verbose=False,
        )

        fig_path = os.path.join(figures_dir, f'{subject}_{prefix}.png')

        utils.plot_with_cluster_highlight(
            times=times,
            scores_mean=result['scores_mean'],
            scores_sem=result['scores_sem'],
            permutation_result=(T_obs, clusters, cluster_p_vals, H0),
            title=f'{condition_name} ({subject})',
            save_path=fig_path,
            chance_level=CS.CHANCE_LEVEL,
        )

        result['T_obs'] = T_obs
        result['clusters'] = clusters
        result['cluster_p_vals'] = cluster_p_vals
        result['H0'] = H0

        return result, 'done', 'success'

    except Exception as e:
        print(f'[SKIP] {condition_name}: {repr(e)}')
        print(traceback.format_exc())
        return None, 'skipped', repr(e)


def add_result(save_dict, prefix, result, status, message):
    save_dict[f'{prefix}_status'] = status
    save_dict[f'{prefix}_message'] = message

    if result is None:
        return

    save_dict[f'{prefix}_scores'] = result['scores']
    save_dict[f'{prefix}_scores_mean'] = result['scores_mean']
    save_dict[f'{prefix}_scores_sem'] = result['scores_sem']
    save_dict[f'{prefix}_T_obs'] = result['T_obs']
    save_dict[f'{prefix}_cluster_p_vals'] = result['cluster_p_vals']


def run_one_subject(subject_dir, df_pred, df_fit, results_root, figures_root):
    subject = os.path.basename(subject_dir)
    sub_id_int = int(re.search(r'\d+', subject).group())

    results_dir = os.path.join(results_root, subject)
    figures_dir = os.path.join(figures_root, subject)

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    behavior_sessions = utils.get_behavior_sessions_for_subject(df_pred, sub_id_int)
    keep_sessions = utils.behavior_sessions_to_eeg_sessions(behavior_sessions)

    beh_aligned = utils.get_behavior_blocks_by_sessions(
        df_pred,
        sub_id_int,
        behavior_sessions,
    )

    w1 = utils.get_subject_w1(df_fit, sub_id_int, model=CS.FIT_PAR_MODEL)

    task1_resp_all = sorted(glob(os.path.join(subject_dir, 'clean_epochs_response1_ICA_*.fif')))
    task2_stim_all = sorted(glob(os.path.join(subject_dir, 'clean_epochs_task2_ICA_*.fif')))

    task1_resp_files = utils.select_files_by_sessions(
        task1_resp_all,
        keep_sessions,
        name='Task1 Response files',
    )

    task2_stim_files = utils.select_files_by_sessions(
        task2_stim_all,
        keep_sessions,
        name='Task2 Stimulus files',
    )

    ep_t1_resp = utils.read_concat_epochs(
        task1_resp_files,
        baseline=CS.baseline_response,
        crop_tmin=-0.5,
        crop_tmax=CS.tmax_response,
        resample_hz=CS.DEFAULT_RESAMPLE_HZ,
    )

    ep_t2_stim = utils.read_concat_epochs(
        task2_stim_files,
        baseline=CS.baseline_task2,
        crop_tmin=CS.tmin_task2,
        crop_tmax=CS.tmax_task2,
        resample_hz=CS.DEFAULT_RESAMPLE_HZ,
    )

    utils.strict_length_check(
        Task1_Response_epochs=ep_t1_resp,
        Task2_Stim_epochs=ep_t2_stim,
        Behavior_rows=beh_aligned,
    )

    y_conf, abs1_values = utils.make_confidence_label(beh_aligned, w1, abs_col='abs1')
    y_difficulty, _ = utils.make_difficulty_label(
        beh_aligned,
        threshold=CS.DIFFICULTY_THRESHOLD,
        abs_col='abs1',
    )

    X_t1 = ep_t1_resp.get_data(copy=False)
    X_t2 = ep_t2_stim.get_data(copy=False)

    times_t1 = ep_t1_resp.times
    times_t2 = ep_t2_stim.times

    masks = {
        'all': np.ones(len(y_conf), dtype=bool),
        'easy': y_difficulty == 0,
        'hard': y_difficulty == 1,
    }

    save_dict = {
        'subject': subject,
        'confidence_rule': CS.CONFIDENCE_RULE,
        'difficulty_rule': CS.DIFFICULTY_RULE,
        'fit_par_model': CS.FIT_PAR_MODEL,
        'sub2_w1': w1,
        'abs1': abs1_values,
        'y_conf': y_conf,
        'y_difficulty': y_difficulty,
        'times_t1_resp': times_t1,
        'times_t2_stim': times_t2,
        'behavior_sessions': np.array(behavior_sessions, dtype=str),
        'eeg_sessions': np.array(keep_sessions, dtype=str),
    }

    for name, mask in masks.items():
        result, status, msg = run_one_condition(
            X=X_t1[mask],
            y=y_conf[mask],
            times=times_t1,
            subject=subject,
            condition_name=f'Task1 Response confidence {name}',
            prefix=f't1_resp_conf_{name}',
            figures_dir=figures_dir,
            random_state=CS.DEFAULT_RANDOM_STATE,
        )
        add_result(save_dict, f't1_resp_conf_{name}', result, status, msg)

        result, status, msg = run_one_condition(
            X=X_t2[mask],
            y=y_conf[mask],
            times=times_t2,
            subject=subject,
            condition_name=f'Task2 Stimulus confidence {name}',
            prefix=f't2_stim_conf_{name}',
            figures_dir=figures_dir,
            random_state=CS.DEFAULT_RANDOM_STATE + 1000,
        )
        add_result(save_dict, f't2_stim_conf_{name}', result, status, msg)

    npz_path = os.path.join(
        results_dir,
        f'{subject}_confidence_by_difficulty_scores.npz',
    )

    np.savez(npz_path, **save_dict)

    beh_out = beh_aligned.copy()
    beh_out['sub2_w1'] = w1
    beh_out['abs1_for_confidence'] = abs1_values
    beh_out['y_conf_high1_low0'] = y_conf
    beh_out['y_difficulty_hard1_easy0'] = y_difficulty

    beh_out.to_csv(
        os.path.join(results_dir, f'{subject}_behavior_used_confidence_by_difficulty.csv'),
        index=False,
        encoding='utf-8-sig',
    )

    return {
        'subject': subject,
        'status': 'done',
        'n_trials': len(y_conf),
        'n_easy': int((y_difficulty == 0).sum()),
        'n_hard': int((y_difficulty == 1).sum()),
        'n_high_conf': int((y_conf == 1).sum()),
        'n_low_conf': int((y_conf == 0).sum()),
    }


if __name__ == "__main__":
    clean_eeg_root = CS.CLEAN_EEG_ROOT
    behavior_path = os.path.join(CS.BEHAVIOR_DIR, CS.BEHAVIOR_FILENAME)
    fit_par_path = os.path.join(CS.BEHAVIOR_DIR, CS.FIT_PAR_FILENAME)

    results_root = os.path.join(CS.RESULTS_ROOT, 'decoding_confidence_by_difficulty')
    figures_root = os.path.join(CS.FIGURES_ROOT, 'decoding_confidence_by_difficulty')

    os.makedirs(results_root, exist_ok=True)
    os.makedirs(figures_root, exist_ok=True)

    df_pred = utils.read_behavior(behavior_path)
    df_fit = utils.read_fit_par(fit_par_path)

    subject_dirs = get_subject_dirs(clean_eeg_root)

    records = []

    for subject_dir in subject_dirs:
        subject = os.path.basename(subject_dir)

        try:
            rec = run_one_subject(subject_dir, df_pred, df_fit, results_root, figures_root)

        except Exception as e:
            print(f'[FAILED] {subject}: {repr(e)}')
            print(traceback.format_exc())
            rec = {
                'subject': subject,
                'status': 'failed',
                'message': repr(e),
            }

        records.append(rec)

        pd.DataFrame(records).to_csv(
            os.path.join(results_root, 'batch_summary_confidence_by_difficulty.csv'),
            index=False,
            encoding='utf-8-sig',
        )

    print('DONE')