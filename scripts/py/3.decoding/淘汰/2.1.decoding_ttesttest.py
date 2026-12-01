# -*- coding: utf-8 -*-
"""
Single-subject confidence decoding by difficulty.

This is a standalone script.
It does NOT import decoding_test_all.py.

Core logic:
1. EEG .fif files provide X only.
2. Confidence label:
       high confidence = 1 if w1 > abs1
       low confidence  = 0 if w1 <= abs1

3. Difficulty grouping:
       hard = 1 if abs1 > 1
       easy = 0 if abs1 <= 1

4. Run confidence decoding separately for:
       Task1 Response: all / easy / hard
       Task2 Stimulus: all / easy / hard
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


# ============================================================
# External settings
# ============================================================
copyfile('../common_settings.py', 'common_settings.py')
copyfile('../utils.py', 'utils.py')

import common_settings as CS
import utils


# ============================================================
# Local helper functions
# ============================================================
def run_one_condition(
    X,
    y,
    times,
    subject,
    condition_name,
    figure_prefix,
    figures_dir,
    random_state,
):
    print('\n' + '=' * 80)
    print(condition_name)
    print('=' * 80)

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

        fig_path = os.path.join(
            figures_dir,
            f'{subject}_{figure_prefix}_cluster.png',
        )

        utils.plot_with_cluster_highlight(
            times=times,
            scores_mean=result['scores_mean'],
            scores_sem=result['scores_sem'],
            permutation_result=(T_obs, clusters, cluster_p_vals, H0),
            title=f'{condition_name} ({subject})',
            save_path=fig_path,
            chance_level=CS.CHANCE_LEVEL,
            alpha=CS.DEFAULT_ALPHA,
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


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    # ============================================================
    # Basic settings
    # ============================================================
    subject = 'sub18'
    sub_id_int = int(re.search(r'\d+', subject).group())

    working_dir = os.path.join(
        '..',
        '..',
        '..',
        'data',
        'clean_EEG',
        subject,
    )

    behavior_path = os.path.join(
        '..',
        '..',
        '..',
        'data',
        'behavior_for_behavior',
        'data_wide_wmPred.txt',
    )

    fit_par_path = os.path.join(
        '..',
        '..',
        '..',
        'data',
        'behavior_for_behavior',
        CS.FIT_PAR_FILENAME,
    )

    results_dir = os.path.join(
        '..',
        '..',
        '..',
        'results',
        'decoding_confidence_by_difficulty_single',
        subject,
    )

    figures_dir = os.path.join(
        '..',
        '..',
        '..',
        'figures',
        'decoding_confidence_by_difficulty_single',
        subject,
    )

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    print(f'\n===== START {subject} =====')
    print(f'EEG working_dir: {os.path.abspath(working_dir)}')
    print(f'Behavior file: {os.path.abspath(behavior_path)}')
    print(f'fit_par file: {os.path.abspath(fit_par_path)}')
    print(f'CONFIDENCE_RULE = {CS.CONFIDENCE_RULE}')
    print(f'DIFFICULTY_RULE = {CS.DIFFICULTY_RULE}')
    print(f'FIT_PAR_MODEL = {CS.FIT_PAR_MODEL}')

    # ============================================================
    # Load behavior and fit_par
    # ============================================================
    df_pred = utils.read_behavior(behavior_path)
    df_fit = utils.read_fit_par(fit_par_path)

    behavior_sessions = utils.get_behavior_sessions_for_subject(
        df_pred=df_pred,
        sub_id_int=sub_id_int,
    )

    keep_sessions = utils.behavior_sessions_to_eeg_sessions(
        behavior_sessions,
    )

    beh_aligned = utils.get_behavior_blocks_by_sessions(
        df_pred=df_pred,
        sub_id_int=sub_id_int,
        behavior_sessions=behavior_sessions,
    )

    w1 = utils.get_subject_w1(
        df_fit_par=df_fit,
        sub_id_int=sub_id_int,
        model=CS.FIT_PAR_MODEL,
    )

    print(f'\nBehavior sessions: {behavior_sessions}')
    print(f'EEG sessions to keep: {keep_sessions}')
    print(f'Behavior rows before EEG loading: {len(beh_aligned)}')
    print(f'sub2 w1 = {w1:.6f}')

    # ============================================================
    # EEG files
    # ============================================================
    task1_resp_files_all = sorted(
        glob(os.path.join(
            working_dir,
            'clean_epochs_response1_ICA_*.fif',
        ))
    )

    task2_stim_files_all = sorted(
        glob(os.path.join(
            working_dir,
            'clean_epochs_task2_ICA_*.fif',
        ))
    )

    if len(task1_resp_files_all) == 0:
        raise RuntimeError('Task1 Response 文件没找到，请检查 working_dir 和文件名模式。')

    if len(task2_stim_files_all) == 0:
        raise RuntimeError('Task2 Stim 文件没找到，请检查 working_dir 和文件名模式。')

    task1_resp_files = utils.select_files_by_sessions(
        task1_resp_files_all,
        keep_sessions,
        name='Task1 Response files',
    )

    task2_stim_files = utils.select_files_by_sessions(
        task2_stim_files_all,
        keep_sessions,
        name='Task2 Stimulus files',
    )

    # ============================================================
    # Load EEG
    # ============================================================
    print('\nLoading Task1 Response EEG...')

    ep_t1_resp = utils.read_concat_epochs(
        task1_resp_files,
        baseline=CS.baseline_response,
        crop_tmin=-0.5,
        crop_tmax=CS.tmax_response,
        resample_hz=CS.DEFAULT_RESAMPLE_HZ,
    )

    print('\nLoading Task2 Stimulus EEG...')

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

    # ============================================================
    # Labels
    # ============================================================
    y_conf, abs1_values = utils.make_confidence_label(
        beh_aligned=beh_aligned,
        w1=w1,
        abs_col='abs1',
    )

    y_difficulty, _ = utils.make_difficulty_label(
        beh_aligned=beh_aligned,
        threshold=CS.DIFFICULTY_THRESHOLD,
        abs_col='abs1',
    )

    utils.print_label_counts(
        'Confidence label, high=1 low=0',
        y_conf,
        require_two_classes=True,
    )

    utils.print_label_counts(
        'Difficulty label, hard=1 easy=0',
        y_difficulty,
        require_two_classes=True,
    )

    print('\nFirst 20 label check:')
    print(pd.DataFrame({
        'id_sess': beh_aligned['id_sess'].values[:20],
        'abs1': abs1_values[:20],
        'w1': np.repeat(w1, min(20, len(abs1_values))),
        'y_conf_high1_low0': y_conf[:20],
        'y_difficulty_hard1_easy0': y_difficulty[:20],
    }).to_string(index=False))

    print('\nConfidence by id_sess:')
    print(pd.crosstab(
        beh_aligned['id_sess'],
        y_conf,
        rownames=['id_sess'],
        colnames=['conf_w1_gt_abs1'],
    ))

    print('\nDifficulty by id_sess:')
    print(pd.crosstab(
        beh_aligned['id_sess'],
        y_difficulty,
        rownames=['id_sess'],
        colnames=['difficulty_abs1_gt_1'],
    ))

    # ============================================================
    # Data arrays
    # ============================================================
    X_t1_resp = ep_t1_resp.get_data(copy=False)
    X_t2_stim = ep_t2_stim.get_data(copy=False)

    times_t1_resp = ep_t1_resp.times
    times_t2_stim = ep_t2_stim.times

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
        'times_t1_resp': times_t1_resp,
        'times_t2_stim': times_t2_stim,
        'behavior_sessions': np.array(behavior_sessions, dtype=str),
        'eeg_sessions': np.array(keep_sessions, dtype=str),
    }

    # ============================================================
    # Run decoding by difficulty group
    # ============================================================
    for group_name, mask in masks.items():
        print(f'\n===== Group: {group_name}, n={mask.sum()} =====')

        # Task1 Response confidence
        result, status, msg = run_one_condition(
            X=X_t1_resp[mask],
            y=y_conf[mask],
            times=times_t1_resp,
            subject=subject,
            condition_name=f'Task1 Response confidence {group_name}',
            figure_prefix=f'Task1Resp_Confidence_{group_name}',
            figures_dir=figures_dir,
            random_state=CS.DEFAULT_RANDOM_STATE,
        )

        add_result(
            save_dict,
            prefix=f't1_resp_conf_{group_name}',
            result=result,
            status=status,
            message=msg,
        )

        # Task2 Stimulus confidence
        result, status, msg = run_one_condition(
            X=X_t2_stim[mask],
            y=y_conf[mask],
            times=times_t2_stim,
            subject=subject,
            condition_name=f'Task2 Stimulus confidence {group_name}',
            figure_prefix=f'Task2Stim_Confidence_{group_name}',
            figures_dir=figures_dir,
            random_state=CS.DEFAULT_RANDOM_STATE + 1000,
        )

        add_result(
            save_dict,
            prefix=f't2_stim_conf_{group_name}',
            result=result,
            status=status,
            message=msg,
        )

    # ============================================================
    # Save
    # ============================================================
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
        os.path.join(
            results_dir,
            f'{subject}_behavior_used_confidence_by_difficulty.csv',
        ),
        index=False,
        encoding='utf-8-sig',
    )

    print(f'\nNPZ saved to: {os.path.abspath(npz_path)}')
    print('DONE')