# -*- coding: utf-8 -*-
"""
Single-subject Task1 Response sliding decoding.

Runs:
1. Task1 Response -> confidence all trials
2. Task1 Response -> confidence correct trials only
3. Task1 Response -> accuracy acc1
"""

import os
import re
from glob import glob
from shutil import copyfile

import numpy as np
import pandas as pd
import mne

copyfile('../common_settings.py', 'common_settings.py')
copyfile('../utils.py', 'utils.py')

import common_settings as CS
import utils


def run_and_plot(X, y, times, subject, name, prefix, figures_dir, random_state):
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

    return result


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

    files_all = sorted(glob(os.path.join(working_dir, 'clean_epochs_response1_ICA_*.fif')))

    files = utils.select_files_by_sessions(
        files_all,
        keep_sessions,
        name='Task1 Response files',
    )

    ep_t1_resp = utils.read_concat_epochs(
        files,
        baseline=CS.baseline_response,
        crop_tmin=-0.5,
        crop_tmax=CS.tmax_response,
        resample_hz=CS.DEFAULT_RESAMPLE_HZ,
    )

    utils.strict_length_check(
        Task1_Response_epochs=ep_t1_resp,
        Behavior_rows=beh_aligned,
    )

    y_conf, abs1_values = utils.make_confidence_label(beh_aligned, w1, abs_col='abs1')
    y_acc = utils.get_behavior_accuracy_label(beh_aligned, 'acc1', 'Task1 accuracy')

    correct_mask = y_acc == 1

    X = ep_t1_resp.get_data(copy=False)
    times = ep_t1_resp.times

    result_conf_all = run_and_plot(
        X=X,
        y=y_conf,
        times=times,
        subject=subject,
        name='Task1 Response Confidence all trials',
        prefix='Task1Resp_Confidence_all_trials',
        figures_dir=figures_dir,
        random_state=CS.DEFAULT_RANDOM_STATE,
    )

    result_conf_correct = run_and_plot(
        X=X[correct_mask],
        y=y_conf[correct_mask],
        times=times,
        subject=subject,
        name='Task1 Response Confidence correct trials only',
        prefix='Task1Resp_Confidence_correct_trials',
        figures_dir=figures_dir,
        random_state=CS.DEFAULT_RANDOM_STATE,
    )

    result_acc = run_and_plot(
        X=X,
        y=y_acc,
        times=times,
        subject=subject,
        name='Task1 Response Accuracy acc1',
        prefix='Task1Resp_Accuracy_acc1',
        figures_dir=figures_dir,
        random_state=CS.DEFAULT_RANDOM_STATE,
    )

    np.savez(
        os.path.join(results_dir, f'{subject}_Task1_Resp_Confidence_Accuracy_scores.npz'),
        scores_conf_all_trials=result_conf_all['scores'],
        scores_conf_all_trials_mean=result_conf_all['scores_mean'],
        scores_conf_correct_trials=result_conf_correct['scores'],
        scores_conf_correct_trials_mean=result_conf_correct['scores_mean'],
        scores_acc_all_trials=result_acc['scores'],
        scores_acc_all_trials_mean=result_acc['scores_mean'],
        times=times,
        confidence_rule=CS.CONFIDENCE_RULE,
        accuracy_rule_task1=CS.ACCURACY_RULE_TASK1,
        fit_par_model=CS.FIT_PAR_MODEL,
        sub2_w1=w1,
        abs1=abs1_values,
        y_conf=y_conf,
        y_acc=y_acc,
        correct_mask=correct_mask,
        behavior_sessions=np.array(behavior_sessions, dtype=str),
        eeg_sessions=np.array(keep_sessions, dtype=str),
    )

    print('DONE')