# -*- coding: utf-8 -*-
"""
Single-subject Task1 Response + Task2 Stimulus sliding decoding.

Runs:
Task1 Response:
    1. confidence all trials
    2. confidence correct trials only, acc1 == 1
    3. accuracy, acc1

Task2 Stimulus:
    4. confidence all trials
    5. confidence correct trials only, acc2 == 1
    6. accuracy, acc2
"""

import os
import re
import traceback
from glob import glob
from shutil import copyfile

import numpy as np
import pandas as pd
import mne

copyfile('../common_settings.py', 'common_settings.py')
copyfile('../utils.py', 'utils.py')

import common_settings as CS
import utils


def try_run(X, y, times, subject, name, prefix, figures_dir, random_state):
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

        T_obs, clusters, cluster_p_vals, H0 = mne.stats.permutation_cluster_1samp_test(
            result['scores'] - CS.CHANCE_LEVEL,
            n_permutations=2000,
            tail=1,
            threshold=None,
            out_type='mask',
            seed=random_state,
            n_jobs=1,
            verbose=False,
        )

        utils.plot_with_cluster_highlight(
            times=times,
            scores_mean=result['scores_mean'],
            scores_sem=result['scores_sem'],
            permutation_result=(T_obs, clusters, cluster_p_vals, H0),
            title=f'{name} ({subject})',
            save_path=os.path.join(figures_dir, f'{subject}_{prefix}_cluster.png'),
            chance_level=CS.CHANCE_LEVEL,
        )

        result['T_obs'] = T_obs
        result['cluster_p_vals'] = cluster_p_vals

        return result, 'done', 'success'

    except Exception as e:
        print(f'[SKIP] {name}: {repr(e)}')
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


if __name__ == "__main__":
    subject = 'sub18'
    sub_id_int = int(re.search(r'\d+', subject).group())

    working_dir = os.path.join(CS.CLEAN_EEG_ROOT, subject)

    behavior_path = os.path.join(CS.BEHAVIOR_DIR, CS.BEHAVIOR_FILENAME)
    fit_par_path = os.path.join(CS.BEHAVIOR_DIR, CS.FIT_PAR_FILENAME)

    results_dir = os.path.join(CS.RESULTS_ROOT, 'decoding_idsess', subject)
    figures_dir = os.path.join(CS.FIGURES_ROOT, 'decoding_idsess', subject)

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    df_pred = utils.read_behavior(behavior_path)
    df_fit = utils.read_fit_par(fit_par_path)

    behavior_sessions = utils.get_behavior_sessions_for_subject(df_pred, sub_id_int)
    keep_sessions = utils.behavior_sessions_to_eeg_sessions(behavior_sessions)

    beh_aligned = utils.get_behavior_blocks_by_sessions(df_pred, sub_id_int, behavior_sessions)

    w1 = utils.get_subject_w1(df_fit, sub_id_int, model=CS.FIT_PAR_MODEL)

    task1_resp_all = sorted(glob(os.path.join(working_dir, 'clean_epochs_response1_ICA_*.fif')))
    task2_stim_all = sorted(glob(os.path.join(working_dir, 'clean_epochs_task2_ICA_*.fif')))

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

    y_acc1 = utils.get_behavior_accuracy_label(beh_aligned, 'acc1', 'Task1 accuracy')
    y_acc2 = utils.get_behavior_accuracy_label(beh_aligned, 'acc2', 'Task2 accuracy')

    correct_mask_t1 = y_acc1 == 1
    correct_mask_t2 = y_acc2 == 1

    X_t1 = ep_t1_resp.get_data(copy=False)
    X_t2 = ep_t2_stim.get_data(copy=False)

    times_t1 = ep_t1_resp.times
    times_t2 = ep_t2_stim.times

    save_dict = {
        'times_t1_resp': times_t1,
        'times_t2_stim': times_t2,
        'confidence_rule': CS.CONFIDENCE_RULE,
        'accuracy_rule_task1': CS.ACCURACY_RULE_TASK1,
        'accuracy_rule_task2': CS.ACCURACY_RULE_TASK2,
        'fit_par_model': CS.FIT_PAR_MODEL,
        'sub2_w1': w1,
        'abs1': abs1_values,
        'y_conf': y_conf,
        'y_acc1': y_acc1,
        'y_acc2': y_acc2,
        'correct_mask_t1': correct_mask_t1,
        'correct_mask_t2': correct_mask_t2,
        'y_conf_t1_correct': y_conf[correct_mask_t1],
        'y_conf_t2_correct': y_conf[correct_mask_t2],
        'behavior_sessions': np.array(behavior_sessions, dtype=str),
        'eeg_sessions': np.array(keep_sessions, dtype=str),
    }

    jobs = [
        ('t1_resp_conf_all_trials', X_t1, y_conf, times_t1, 'Task1 Response Confidence all trials', 'Task1Resp_Confidence_all', CS.DEFAULT_RANDOM_STATE),
        ('t1_resp_conf_correct_trials', X_t1[correct_mask_t1], y_conf[correct_mask_t1], times_t1, 'Task1 Response Confidence correct trials only', 'Task1Resp_Confidence_correct', CS.DEFAULT_RANDOM_STATE),
        ('t1_resp_accuracy_all_trials', X_t1, y_acc1, times_t1, 'Task1 Response Accuracy acc1', 'Task1Resp_Accuracy', CS.DEFAULT_RANDOM_STATE),

        ('t2_stim_conf_all_trials', X_t2, y_conf, times_t2, 'Task2 Stimulus Confidence all trials', 'Task2Stim_Confidence_all', CS.DEFAULT_RANDOM_STATE + 1000),
        ('t2_stim_conf_correct_trials', X_t2[correct_mask_t2], y_conf[correct_mask_t2], times_t2, 'Task2 Stimulus Confidence correct trials only', 'Task2Stim_Confidence_correct', CS.DEFAULT_RANDOM_STATE + 1000),
        ('t2_stim_accuracy_all_trials', X_t2, y_acc2, times_t2, 'Task2 Stimulus Accuracy acc2', 'Task2Stim_Accuracy', CS.DEFAULT_RANDOM_STATE + 1000),
    ]

    for prefix, X, y, times, name, fig_prefix, seed in jobs:
        result, status, msg = try_run(
            X=X,
            y=y,
            times=times,
            subject=subject,
            name=name,
            prefix=fig_prefix,
            figures_dir=figures_dir,
            random_state=seed,
        )
        add_result(save_dict, prefix, result, status, msg)

    beh_out = beh_aligned.copy()
    beh_out['sub2_w1'] = w1
    beh_out['abs1_for_confidence'] = abs1_values
    beh_out['y_conf_high1_low0'] = y_conf
    beh_out['y_acc1'] = y_acc1
    beh_out['y_acc2'] = y_acc2

    beh_out.to_csv(
        os.path.join(results_dir, f'{subject}_behavior_used_for_task1_response_task2_stim_confidence_accuracy.csv'),
        index=False,
        encoding='utf-8-sig',
    )

    np.savez(
        os.path.join(results_dir, f'{subject}_Task1Resp_Task2Stim_Confidence_Accuracy_scores.npz'),
        **save_dict,
    )

    print('DONE')