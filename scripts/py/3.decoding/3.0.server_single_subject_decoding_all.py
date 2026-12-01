# -*- coding: utf-8 -*-
"""
Server single-subject decoding runner.

Run one subject at a time on the server.

This script assumes the following unified project rules:

1. EEG .fif files provide X only.

2. Accuracy labels come from behavior:
       acc1 and acc2 are both loaded.
       sliding_all decodes both acc1 and acc2 for Stimulus1, Response1, and Stimulus2.
       Generalization targets/CV are preserved; r1/s2 provenance is checked separately.

3. Direction labels come from behavior:
       Stimulus1 -> r1
       Response1 -> r1
       Stimulus2 -> r2
       0 = left, 1 = right

4. Confidence labels come from:
       fit_par.txt, model == "sub2", column w1
       data_wide_wmPred.txt, column abs1

       high confidence = 1 if abs1 >= w1
       low confidence  = 0 if abs1 < w1

5. Difficulty grouping:
       hard = 1 if abs1 > 1
       easy = 0 if abs1 <= 1

6. No silent n_min truncation.
   EEG and behavior length mismatch stops the subject.

7. Performance / inference rule:
       sliding decoding uses fixed-C LogisticRegression inside 100 outer CV splits.
       outer CV is parallelized; no nested LogisticRegressionCV is used for sliding.
       subject-level cluster permutation is not run; inference is done at group level.

Usage:
    python3 server_single_subject_decoding_all.py --subject sub18
    python3 server_single_subject_decoding_all.py --subject sub18 --analysis all
    python3 server_single_subject_decoding_all.py --subject sub18 --analysis sliding_all
    python3 server_single_subject_decoding_all.py --subject sub18 --analysis generalization
    python3 server_single_subject_decoding_all.py --subject sub18 --analysis patterns_only
    python3 server_single_subject_decoding_all.py --subject sub18 --load-data r1 --decode-type acc1 --analysis selected_patterns_only
    python3 server_single_subject_decoding_all.py --subject sub18 --analysis confidence_by_difficulty
"""

import os
from pathlib import Path
import json
import hashlib
import tempfile
import re
import argparse
import traceback
from glob import glob

import numpy as np
import pandas as pd
import mne
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mne.decoding import LinearModel, SlidingEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common_settings as CS
import utils


# ============================================================
# User settings (CLI arguments override these values)
# ============================================================
sub = 'sub18'
load_data = 'r1'          # s1 / r1 / s2
decode_type = "acc1"  # acc1 / acc2 / w1; acc is a legacy alias
decode_method = 'sliding'
n_jobs = 4


# ============================================================
# Basic helpers
# ============================================================

def sub_id_from_subject(subject):
    m = re.search(r'\d+', subject)
    if m is None:
        raise RuntimeError(f'Cannot extract numeric subject id from: {subject}')
    return int(m.group())


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def save_behavior_used(
    beh_aligned,
    save_path,
    w1,
    abs1_values,
    y_conf,
    y_acc1=None,
    y_acc2=None,
    y_r1=None,
    y_r2=None,
    correct_mask_acc1=None,
    correct_mask_acc2=None,
    y_acc_t1_used=None,
    y_acc_t2_used=None,
    y_difficulty=None,
):
    beh_out = beh_aligned.copy()
    beh_out['sub2_w1'] = w1
    beh_out['abs1_for_confidence'] = abs1_values
    beh_out['y_conf_high1_low0'] = y_conf

    if y_acc1 is not None:
        beh_out['y_acc1'] = y_acc1

    if y_acc2 is not None:
        beh_out['y_acc2'] = y_acc2

    if y_r1 is not None:
        beh_out['y_r1_direction_left0_right1'] = y_r1

    if y_r2 is not None:
        beh_out['y_r2_direction_left0_right1'] = y_r2

    if correct_mask_acc1 is not None:
        beh_out['mask_acc1_correct'] = np.asarray(correct_mask_acc1, dtype=int)

    if correct_mask_acc2 is not None:
        beh_out['mask_acc2_correct'] = np.asarray(correct_mask_acc2, dtype=int)

    if y_acc_t1_used is not None:
        beh_out['y_acc_t1_used_for_decoding'] = y_acc_t1_used

    if y_acc_t2_used is not None:
        beh_out['y_acc_t2_used_for_decoding'] = y_acc_t2_used

    if y_difficulty is not None:
        beh_out['y_difficulty_hard1_easy0'] = y_difficulty

    beh_out.to_csv(
        save_path,
        index=False,
        encoding='utf-8-sig',
    )

    print(f'[SAVE] behavior used: {os.path.abspath(save_path)}')

# ============================================================
# Subject data loading
# ============================================================

def load_subject_common(subject, include_sliding_extensions=True):
    """
    Load behavior, fit_par, labels, and EEG epochs for one subject.

    The original Response1/Stimulus2 inputs are always loaded. Stimulus1 and
    r1/r2 direction labels are loaded only when sliding_all/patterns_only (or
    analysis=all) needs them, so the legacy confidence_by_difficulty and
    generalization-only modes keep their previous input requirements.
    """
    sub_id_int = sub_id_from_subject(subject)

    working_dir = os.path.join(CS.CLEAN_EEG_ROOT, subject)

    behavior_path = os.path.join(
        CS.BEHAVIOR_DIR,
        CS.BEHAVIOR_FILENAME,
    )

    fit_par_path = os.path.join(
        CS.BEHAVIOR_DIR,
        CS.FIT_PAR_FILENAME,
    )

    print('\n' + '=' * 90)
    print(f'LOAD SUBJECT: {subject}')
    print('=' * 90)
    print(f'working_dir: {os.path.abspath(working_dir)}')
    print(f'behavior_path: {os.path.abspath(behavior_path)}')
    print(f'fit_par_path: {os.path.abspath(fit_par_path)}')
    print(f'CONFIDENCE_RULE: {CS.CONFIDENCE_RULE}')
    print(f'DIFFICULTY_RULE: {CS.DIFFICULTY_RULE}')
    print(f'include_sliding_extensions: {include_sliding_extensions}')

    if not os.path.isdir(working_dir):
        raise RuntimeError(f'clean_EEG subject folder does not exist: {working_dir}')

    df_pred = utils.read_behavior(behavior_path)
    df_fit = utils.read_fit_par(fit_par_path)

    behavior_sessions = utils.get_behavior_sessions_for_subject(
        df_pred,
        sub_id_int,
    )

    keep_sessions = utils.behavior_sessions_to_eeg_sessions(
        behavior_sessions,
    )

    beh_aligned = utils.get_behavior_blocks_by_sessions(
        df_pred,
        sub_id_int,
        behavior_sessions,
    )

    w1 = utils.get_subject_w1(
        df_fit,
        sub_id_int,
        model=CS.FIT_PAR_MODEL,
    )

    print(f'behavior_sessions: {behavior_sessions}')
    print(f'eeg sessions kept: {keep_sessions}')
    print(f'behavior rows: {len(beh_aligned)}')
    print(f'sub2 w1: {w1:.6f}')

    task1_resp_all = sorted(
        glob(os.path.join(
            working_dir,
            'clean_epochs_response1_ICA_*.fif',
        ))
    )

    task2_stim_all = sorted(
        glob(os.path.join(
            working_dir,
            'clean_epochs_task2_ICA_*.fif',
        ))
    )

    if len(task1_resp_all) == 0:
        raise RuntimeError(f'No Task1 Response files found for {subject}')

    if len(task2_stim_all) == 0:
        raise RuntimeError(f'No Task2 Stimulus files found for {subject}')

    task1_resp_files = utils.select_files_by_sessions(
        task1_resp_all,
        keep_sessions,
        name='Task1 Response files',
        verbose=True,
    )

    task2_stim_files = utils.select_files_by_sessions(
        task2_stim_all,
        keep_sessions,
        name='Task2 Stimulus files',
        verbose=True,
    )

    ep_t1_resp = utils.read_concat_epochs(
        task1_resp_files,
        baseline=CS.LOCK_CONFIGS['r1']['baseline'],
        crop_tmin=CS.LOCK_CONFIGS['r1']['crop'][0],
        crop_tmax=CS.LOCK_CONFIGS['r1']['crop'][1],
        resample_hz=CS.LOCK_CONFIGS['r1']['resample_hz'],
    )

    ep_t2_stim = utils.read_concat_epochs(
        task2_stim_files,
        baseline=CS.LOCK_CONFIGS['s2']['baseline'],
        crop_tmin=CS.LOCK_CONFIGS['s2']['crop'][0],
        crop_tmax=CS.LOCK_CONFIGS['s2']['crop'][1],
        resample_hz=CS.LOCK_CONFIGS['s2']['resample_hz'],
    )

    ep_t1_stim = None
    if include_sliding_extensions:
        task1_stim_all = sorted(
            glob(os.path.join(
                working_dir,
                'clean_epochs_task1_ICA_*.fif',
            ))
        )

        if len(task1_stim_all) == 0:
            raise RuntimeError(f'No Task1 Stimulus files found for {subject}')

        task1_stim_files = utils.select_files_by_sessions(
            task1_stim_all,
            keep_sessions,
            name='Task1 Stimulus files',
            verbose=True,
        )

        # Apply the original Task1 baseline first, then keep only the requested
        # Stimulus1 decoding window [-0.42, 0.30] s.
        ep_t1_stim = utils.read_concat_epochs(
            task1_stim_files,
            baseline=CS.LOCK_CONFIGS['s1']['baseline'],
            crop_tmin=CS.LOCK_CONFIGS['s1']['crop'][0],
            crop_tmax=CS.LOCK_CONFIGS['s1']['crop'][1],
            resample_hz=CS.LOCK_CONFIGS['s1']['resample_hz'],
        )

        utils.strict_length_check(
            Task1_Stim_epochs=ep_t1_stim,
            Task1_Response_epochs=ep_t1_resp,
            Task2_Stim_epochs=ep_t2_stim,
            Behavior_rows=beh_aligned,
        )
    else:
        utils.strict_length_check(
            Task1_Response_epochs=ep_t1_resp,
            Task2_Stim_epochs=ep_t2_stim,
            Behavior_rows=beh_aligned,
        )

    y_conf, abs1_values = utils.make_confidence_label(
        beh_aligned,
        w1,
        abs_col='abs1',
    )

    y_acc1 = utils.get_behavior_accuracy_label(
        beh_aligned,
        'acc1',
        'Task1 accuracy',
    )

    y_acc2 = utils.get_behavior_accuracy_label(
        beh_aligned,
        'acc2',
        'Task2 accuracy',
    )

    y_difficulty, _ = utils.make_difficulty_label(
        beh_aligned,
        threshold=CS.DIFFICULTY_THRESHOLD,
        abs_col='abs1',
    )

    y_r1 = None
    y_r2 = None
    direction_behavior_source = None

    if include_sliding_extensions:
        direction_behavior_path = os.path.join(
            CS.BEHAVIOR_DIR,
            CS.DIRECTION_BEHAVIOR_FILENAME,
        )

        if os.path.exists(direction_behavior_path):
            df_direction = utils.read_behavior(direction_behavior_path)
            beh_direction_aligned = utils.get_behavior_blocks_by_sessions(
                df_direction,
                sub_id_int,
                behavior_sessions,
            )

            utils.strict_length_check(
                Direction_behavior_rows=beh_direction_aligned,
                Main_behavior_rows=beh_aligned,
            )

            main_sessions = beh_aligned['id_sess'].astype(str).values
            direction_sessions = beh_direction_aligned['id_sess'].astype(str).values
            if not np.array_equal(main_sessions, direction_sessions):
                raise RuntimeError(
                    'data_wide_Prem and main behavior table have different id_sess row order; '
                    'cannot safely align r1/r2 labels to EEG trials.'
                )

            direction_behavior_source = os.path.abspath(direction_behavior_path)
        elif {'r1', 'r2'}.issubset(beh_aligned.columns):
            # Fallback for datasets where r1/r2 were already copied into the
            # main behavior table.
            beh_direction_aligned = beh_aligned
            direction_behavior_source = os.path.abspath(behavior_path) + ' (r1/r2 fallback)'
            print(
                f'[WARN] direction behavior file not found: {os.path.abspath(direction_behavior_path)}; '
                'use r1/r2 from the main behavior table instead.'
            )
        else:
            raise RuntimeError(
                f'Direction labels require {os.path.abspath(direction_behavior_path)} with r1/r2 '
                'columns, or r1/r2 columns in the main behavior table.'
            )

        y_r1 = utils.get_behavior_binary_label(
            beh_direction_aligned,
            'r1',
            'Task1 direction r1 (0=left, 1=right)',
        )
        y_r2 = utils.get_behavior_binary_label(
            beh_direction_aligned,
            'r2',
            'Task2 direction r2 (0=left, 1=right)',
        )

    utils.print_label_counts(
        'Confidence label, high=1 low=0',
        y_conf,
        require_two_classes=False,
    )

    utils.print_label_counts(
        'Task1 accuracy acc1',
        y_acc1,
        require_two_classes=False,
    )

    utils.print_label_counts(
        'Task2 accuracy acc2',
        y_acc2,
        require_two_classes=False,
    )

    if y_r1 is not None:
        utils.print_label_counts(
            'Task1 direction r1, left=0 right=1',
            y_r1,
            require_two_classes=False,
        )
        utils.print_label_counts(
            'Task2 direction r2, left=0 right=1',
            y_r2,
            require_two_classes=False,
        )

    utils.print_label_counts(
        'Difficulty label, hard=1 easy=0',
        y_difficulty,
        require_two_classes=False,
    )

    preview = {
        'id_sess': beh_aligned['id_sess'].values[:20],
        'abs1': abs1_values[:20],
        'w1': np.repeat(w1, min(20, len(abs1_values))),
        'y_conf_high1_low0': y_conf[:20],
        'y_difficulty_hard1_easy0': y_difficulty[:20],
        'acc1': y_acc1[:20],
        'acc2': y_acc2[:20],
    }
    if y_r1 is not None:
        preview['r1_left0_right1'] = y_r1[:20]
        preview['r2_left0_right1'] = y_r2[:20]

    print('\nFirst 20 label check:')
    print(pd.DataFrame(preview).to_string(index=False))

    X_t1_resp = ep_t1_resp.get_data(copy=False)
    X_t2_stim = ep_t2_stim.get_data(copy=False)
    X_t1_stim = ep_t1_stim.get_data(copy=False) if ep_t1_stim is not None else None

    return {
        'subject': subject,
        'sub_id_int': sub_id_int,
        'working_dir': working_dir,
        'beh_aligned': beh_aligned,
        'behavior_sessions': behavior_sessions,
        'keep_sessions': keep_sessions,
        'w1': w1,
        'abs1_values': abs1_values,
        'y_conf': y_conf,
        'y_acc1': y_acc1,
        'y_acc2': y_acc2,
        'y_r1': y_r1,
        'y_r2': y_r2,
        'direction_rule': getattr(CS, 'DIRECTION_RULE', 'r1/r2: 0 = left, 1 = right'),
        'direction_behavior_source': direction_behavior_source,
        'y_difficulty': y_difficulty,
        'ep_t1_stim': ep_t1_stim,
        'ep_t1_resp': ep_t1_resp,
        'ep_t2_stim': ep_t2_stim,
        'X_t1_stim': X_t1_stim,
        'X_t1_resp': X_t1_resp,
        'X_t2_stim': X_t2_stim,
        'times_t1_stim': ep_t1_stim.times if ep_t1_stim is not None else None,
        'times_t1_resp': ep_t1_resp.times,
        'times_t2_stim': ep_t2_stim.times,
    }

# ============================================================
# Decoding helpers
# ============================================================

def channel_positions_from_info(info, ch_names):
    """Return EEG channel positions in head coordinates, or None if unavailable."""
    positions = []
    for ch_name in ch_names:
        if ch_name not in info.ch_names:
            raise ValueError(f'Channel {ch_name!r} is missing from info')
        idx = info.ch_names.index(ch_name)
        pos = np.asarray(info['chs'][idx]['loc'][:3], dtype=float)
        if pos.shape != (3,) or not np.all(np.isfinite(pos)):
            return None
        positions.append(pos)

    positions = np.asarray(positions, dtype=float)
    if positions.shape != (len(ch_names), 3):
        return None
    if np.all(np.linalg.norm(positions, axis=1) < 1e-12):
        return None
    return positions


def pattern_model_config(random_state):
    """Parameters of the configured standard AUC classifier, not CV averages."""
    return dict(scaler='StandardScaler', penalty='l1', solver='liblinear',
                class_weight='balanced', C=float(CS.DEFAULT_LOGREG_C),
                max_iter=int(CS.DEFAULT_MAX_ITER), random_state=int(random_state))


def fit_sliding_haufe_patterns(X, y, times, ch_names, random_state, n_jobs=1, ch_pos=None):
    """Fit the configured classifier per time; return centered Cov(X) @ filter.

    These are full-data descriptive patterns. They never add the across-trial
    ERP mean, normalize by a maximum, or flip subjects by map correlation.
    """
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    times, ch_names = np.asarray(times, dtype=float), np.asarray(ch_names, dtype=str)
    if X.ndim != 3 or y.ndim != 1 or len(y) != len(X):
        raise ValueError('Expected aligned trials x channels x times and one binary label per trial')
    if times.shape != (X.shape[2],) or ch_names.shape != (X.shape[1],):
        raise ValueError('Pattern channel/time dimensions do not match X')
    if len(y) < 5:
        raise ValueError('too few samples: {}'.format(len(y)))
    if len(np.unique(y)) != 2:
        raise ValueError('label must have exactly two classes')
    if not np.isfinite(X).all() or not np.isfinite(times).all():
        raise ValueError('Pattern inputs contain NaN or inf')
    if len(set(ch_names)) != len(ch_names) or (len(times)>1 and np.any(np.diff(times)<=0)):
        raise ValueError('Pattern channels must be unique and time samples increasing')
    if ch_pos is not None:
        ch_pos = np.asarray(ch_pos, dtype=float)
        if ch_pos.shape != (X.shape[1],3) or not np.isfinite(ch_pos).all():
            raise ValueError('Expected finite channel positions with shape (channels, 3)')
    config = pattern_model_config(random_state)
    estimator = utils.make_fixed_logreg_classifier(random_state=config['random_state'],
        c_value=config['C'], max_iter=config['max_iter'])
    decoder = SlidingEstimator(estimator, scoring='roc_auc', n_jobs=n_jobs, verbose=False)
    decoder.fit(X,y)
    patterns, filters, standardized, intercepts, classes = [], [], [], [], None
    for time_index, fitted in enumerate(decoder.estimators_):
        scaler, model = fitted.steps[0][1], fitted.steps[-1][1]
        these_classes = np.asarray(model.classes_)
        if classes is None:
            classes = these_classes.copy()
        elif not np.array_equal(classes,these_classes):
            raise RuntimeError('Classifier class order changed across time')
        weight = np.asarray(model.coef_,dtype=float)
        if weight.shape != (1,X.shape[1]):
            raise RuntimeError('Expected one binary coefficient vector per time sample')
        sensor_filter = weight[0]/np.asarray(scaler.scale_)
        centered = X[:,:,time_index]-X[:,:,time_index].mean(axis=0,keepdims=True)
        covariance = centered.T @ centered/(len(y)-1)
        patterns.append(covariance @ sensor_filter)
        filters.append(sensor_filter)
        standardized.append(weight[0])
        # Intercepts below operate on original sensor units, with the mean
        # absorbed in the intercept rather than incorrectly added to a pattern.
        intercepts.append(float(model.intercept_[0]-scaler.mean_ @ sensor_filter))
    result = dict(patterns=np.stack(patterns,axis=1), filters=np.stack(filters,axis=1),
        standardized_filters=np.stack(standardized,axis=1), intercepts=np.asarray(intercepts),
        times=times.copy(), ch_names=ch_names.copy(), n_trials=int(len(y)), classes=classes,
        pattern_schema='centered-haufe-fixed-logreg-v2',
        pattern_transform='sample_covariance_X_times_sensor_filter_no_mean',
        pattern_fit_scope='all_trials_per_timepoint',
        pattern_model_json=json.dumps(config,sort_keys=True,separators=(',',':')))
    if not np.isfinite(result['patterns']).all():
        raise RuntimeError('Haufe patterns contain NaN or inf')
    if ch_pos is not None:
        result['ch_pos'] = ch_pos.copy()
    return result



def run_pattern_condition(
    X,
    y,
    times,
    ch_names,
    condition_name,
    random_state,
    ch_pos=None,
):
    """Run pattern fitting without changing the cross-validated AUC result."""
    print('\n' + '=' * 90)
    print(f'RUN HAUFE PATTERNS: {condition_name}')
    print('=' * 90)

    if len(y) < 5:
        msg = f'too few samples: {len(y)}'
        print(f'[SKIP] patterns {condition_name}: {msg}')
        return None, 'skipped', msg

    if len(np.unique(y)) < 2:
        msg = 'label has only one class'
        print(f'[SKIP] patterns {condition_name}: {msg}')
        return None, 'skipped', msg

    try:
        result = fit_sliding_haufe_patterns(
            X=X,
            y=y,
            times=times,
            ch_names=ch_names,
            random_state=random_state,
            n_jobs=1,
            ch_pos=ch_pos,
        )
        print(
            f'[PATTERN] {condition_name}: shape={result["patterns"].shape}, '
            f'n_trials={result["n_trials"]}, '
            f'classes={result["classes"].tolist()}'
        )
        return result, 'done', 'success'
    except Exception as e:
        msg = repr(e)
        print(f'[SKIP] patterns {condition_name}: {msg}')
        print(traceback.format_exc())
        return None, 'skipped', msg


def add_pattern_result(save_dict, prefix, result, status, message):
    """Add one pattern result to the same NPZ dictionary as AUC scores."""
    save_dict[f'{prefix}_pattern_status'] = status
    save_dict[f'{prefix}_pattern_message'] = message

    if result is None:
        return

    save_dict[f'{prefix}_patterns'] = result['patterns']
    save_dict[f'{prefix}_pattern_times'] = result['times']
    save_dict[f'{prefix}_pattern_ch_names'] = result['ch_names']
    save_dict[f'{prefix}_pattern_n_trials'] = result['n_trials']
    save_dict[f'{prefix}_pattern_classes'] = result['classes']
    if 'ch_pos' in result:
        save_dict[f'{prefix}_pattern_ch_pos'] = result['ch_pos']


def run_sliding_condition(
    X,
    y,
    times,
    subject,
    condition_name,
    figure_prefix,
    figures_dir,
    random_state,
):
    print('\n' + '=' * 90)
    print(f'RUN SLIDING: {condition_name}')
    print('=' * 90)

    if len(y) < 5:
        msg = f'too few samples: {len(y)}'
        print(f'[SKIP] {condition_name}: {msg}')
        return None, 'skipped', msg

    if len(np.unique(y)) < 2:
        msg = 'label has only one class'
        print(f'[SKIP] {condition_name}: {msg}')
        return None, 'skipped', msg

    try:
        result = utils.run_sliding_decoding_core(
            X=X,
            y=y,
            times=times,
            random_state=random_state,
            test_size=CS.DEFAULT_TEST_SIZE,
            n_splits=CS.DEFAULT_N_SPLITS,
            n_jobs=CS.DEFAULT_DECODING_N_JOBS,
        )

        # No subject-level cluster inference across overlapping CV splits.
        # Inferential cluster tests are reserved for the group level, where
        # subjects are the statistical unit.
        fig_path = os.path.join(
            figures_dir,
            f'{subject}_{figure_prefix}_auc.png',
        )

        utils.plot_sliding_auc_with_sem(
            times=times,
            scores_mean=result['scores_mean'],
            scores_sem=result['scores_sem'],
            title=f'{condition_name} ({subject})',
            save_path=fig_path,
            chance_level=CS.CHANCE_LEVEL,
        )

        return result, 'done', 'success'

    except Exception as e:
        msg = repr(e)
        print(f'[SKIP] {condition_name}: {msg}')
        print(traceback.format_exc())
        return None, 'skipped', msg


def add_sliding_result(save_dict, prefix, result, status, message):
    save_dict[f'{prefix}_status'] = status
    save_dict[f'{prefix}_message'] = message

    if result is None:
        return

    save_dict[f'{prefix}_scores'] = result['scores']
    save_dict[f'{prefix}_scores_mean'] = result['scores_mean']
    save_dict[f'{prefix}_scores_sem'] = result['scores_sem']
    save_dict[f'{prefix}_logreg_c'] = result.get('logreg_c', np.nan)
    save_dict[f'{prefix}_outer_cv_n_jobs'] = result.get('outer_cv_n_jobs', 1)



def run_generalization_condition(
    X_train,
    y_train,
    X_test,
    y_test,
    subject,
    condition_name,
    figure_prefix,
    figures_dir,
    times_train,
    times_test,
):
    print('\n' + '=' * 90)
    print(f'RUN GENERALIZATION: {condition_name}')
    print('=' * 90)

    if len(np.unique(y_train)) < 2:
        msg = 'train label has only one class'
        print(f'[SKIP] {condition_name}: {msg}')
        return None, 'skipped', msg

    if len(np.unique(y_test)) < 2:
        msg = 'test label has only one class'
        print(f'[SKIP] {condition_name}: {msg}')
        return None, 'skipped', msg

    try:
        raw_result = utils.run_generalization_core(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            n_jobs=n_jobs,
        )

        print(f'[DEBUG] raw generalization result type: {type(raw_result)}')

        # ------------------------------------------------------------
        # Critical fix:
        # utils.run_generalization_core may return either:
        #   1. a numeric 2D matrix directly
        #   2. a dict containing the matrix
        #   3. an object scalar wrapping either of the above
        # ------------------------------------------------------------

        if isinstance(raw_result, dict):
            print(f'[DEBUG] raw_result dict keys: {list(raw_result.keys())}')

            candidate_keys = [
                'scores',
                'score',
                'scores_mean',
                'mean_scores',
                'gen_scores',
                'generalization_scores',
                'data',
            ]

            scores = None
            used_key = None

            for key in candidate_keys:
                if key in raw_result:
                    scores = raw_result[key]
                    used_key = key
                    break

            if scores is None:
                msg = (
                    'utils.run_generalization_core returned a dict, but no known '
                    f'score key was found. Available keys: {list(raw_result.keys())}'
                )
                print(f'[SKIP] {condition_name}: {msg}')
                return None, 'skipped', msg

            print(f'[DEBUG] use raw_result["{used_key}"] as generalization scores')

        else:
            scores = raw_result

        # unwrap object scalar if needed
        scores = np.asarray(scores)

        if scores.dtype == object and scores.shape == ():
            scores = scores.item()
            print(f'[DEBUG] unwrap object scalar, new type: {type(scores)}')

            if isinstance(scores, dict):
                print(f'[DEBUG] unwrapped dict keys: {list(scores.keys())}')

                candidate_keys = [
                    'scores',
                    'score',
                    'scores_mean',
                    'mean_scores',
                    'gen_scores',
                    'generalization_scores',
                    'data',
                ]

                tmp = None
                used_key = None

                for key in candidate_keys:
                    if key in scores:
                        tmp = scores[key]
                        used_key = key
                        break

                if tmp is None:
                    msg = (
                        'unwrapped object scalar is a dict, but no known score key '
                        f'was found. Available keys: {list(scores.keys())}'
                    )
                    print(f'[SKIP] {condition_name}: {msg}')
                    return None, 'skipped', msg

                print(f'[DEBUG] use unwrapped dict["{used_key}"] as generalization scores')
                scores = tmp

            scores = np.asarray(scores)

        # final numeric conversion
        scores = np.asarray(scores, dtype=float)

        print(f'[DEBUG] scores dtype after conversion: {scores.dtype}')
        print(f'[DEBUG] scores shape after conversion: {scores.shape}')

        if scores.ndim != 2:
            msg = f'generalization scores should be 2D, got shape={scores.shape}'
            print(f'[SKIP] {condition_name}: {msg}')
            return None, 'skipped', msg

        if not np.all(np.isfinite(scores)):
            msg = 'generalization scores contain NaN or inf'
            print(f'[SKIP] {condition_name}: {msg}')
            return None, 'skipped', msg

        if scores.shape != (len(times_train), len(times_test)):
            msg = (
                f'generalization scores/time mismatch: '
                f'scores={scores.shape}, '
                f'times_train={len(times_train)}, '
                f'times_test={len(times_test)}'
            )
            print(f'[SKIP] {condition_name}: {msg}')
            return None, 'skipped', msg

        fig_path = os.path.join(
            figures_dir,
            f'{subject}_{figure_prefix}.png',
        )

        # Plot directly here, instead of utils.plot_temporal_generalization.
        # This avoids object-dtype imshow errors.
        try:
            fig, ax = plt.subplots(figsize=(7, 6))

            im = ax.imshow(
                scores,
                origin='lower',
                aspect='auto',
                extent=[
                    times_test[0],
                    times_test[-1],
                    times_train[0],
                    times_train[-1],
                ],
                vmin=0.4,
                vmax=0.6,
            )

            fig.colorbar(im, ax=ax, label='AUC')

            ax.axhline(0, linestyle='--', linewidth=1, color='black')
            ax.axvline(0, linestyle='--', linewidth=1, color='black')

            ax.set_title(f'{condition_name} ({subject})')
            ax.set_xlabel('Test time, Task2 Stimulus (s)')
            ax.set_ylabel('Train time, Task1 Response (s)')

            fig.tight_layout()
            fig.savefig(fig_path, dpi=300)
            plt.close(fig)

            print(f'[SAVE] generalization figure: {os.path.abspath(fig_path)}')

        except Exception as plot_error:
            print(f'[WARN] plotting failed for {condition_name}: {repr(plot_error)}')
            print('[WARN] scores are still valid and will be saved.')

        return scores, 'done', 'success'

    except Exception as e:
        msg = repr(e)
        print(f'[SKIP] {condition_name}: {msg}')
        print(traceback.format_exc())
        return None, 'skipped', msg

def run_confidence_by_difficulty(data):
    subject = data['subject']

    results_dir = ensure_dir(
        os.path.join(
            CS.RESULTS_ROOT,
            'decoding_confidence_by_difficulty',
            subject,
        )
    )

    figures_dir = ensure_dir(
        os.path.join(
            CS.FIGURES_ROOT,
            'decoding_confidence_by_difficulty',
            subject,
        )
    )

    X_t1 = data['X_t1_resp']
    X_t2 = data['X_t2_stim']

    times_t1 = data['times_t1_resp']
    times_t2 = data['times_t2_stim']

    y_conf = data['y_conf']
    y_difficulty = data['y_difficulty']

    masks = {
        'all': np.ones(len(y_conf), dtype=bool),
        'easy': y_difficulty == 0,
        'hard': y_difficulty == 1,
    }

    save_dict = {
        'subject': subject,
        'confidence_rule': CS.CONFIDENCE_RULE,
        'confidence_label_schema': CS.CONFIDENCE_LABEL_SCHEMA,
        'difficulty_rule': CS.DIFFICULTY_RULE,
        'fit_par_model': CS.FIT_PAR_MODEL,
        'sub2_w1': data['w1'],
        'abs1': data['abs1_values'],
        'y_conf': y_conf,
        'y_difficulty': y_difficulty,
        'times_t1_resp': times_t1,
        'times_t2_stim': times_t2,
        'behavior_sessions': np.array(data['behavior_sessions'], dtype=str),
        'eeg_sessions': np.array(data['keep_sessions'], dtype=str),
    }

    for group_name, mask in masks.items():
        print(f'\n[confidence_by_difficulty] group={group_name}, n={mask.sum()}')

        result, status, msg = run_sliding_condition(
            X=X_t1[mask],
            y=y_conf[mask],
            times=times_t1,
            subject=subject,
            condition_name=f'Task1 Response confidence {group_name}',
            figure_prefix=f'Task1Resp_Confidence_{group_name}',
            figures_dir=figures_dir,
            random_state=CS.DEFAULT_RANDOM_STATE,
        )

        add_sliding_result(
            save_dict,
            prefix=f't1_resp_conf_{group_name}',
            result=result,
            status=status,
            message=msg,
        )

        result, status, msg = run_sliding_condition(
            X=X_t2[mask],
            y=y_conf[mask],
            times=times_t2,
            subject=subject,
            condition_name=f'Task2 Stimulus confidence {group_name}',
            figure_prefix=f'Task2Stim_Confidence_{group_name}',
            figures_dir=figures_dir,
            random_state=CS.DEFAULT_RANDOM_STATE + 1000,
        )

        add_sliding_result(
            save_dict,
            prefix=f't2_stim_conf_{group_name}',
            result=result,
            status=status,
            message=msg,
        )

    npz_path = os.path.join(
        results_dir,
        f'{subject}_confidence_by_difficulty_scores.npz',
    )

    np.savez(npz_path, **save_dict)

    save_behavior_used(
        beh_aligned=data['beh_aligned'],
        save_path=os.path.join(
            results_dir,
            f'{subject}_behavior_used_confidence_by_difficulty.csv',
        ),
        w1=data['w1'],
        abs1_values=data['abs1_values'],
        y_conf=y_conf,
        y_difficulty=y_difficulty,
    )

    print(f'[SAVE] confidence_by_difficulty npz: {os.path.abspath(npz_path)}')


# ============================================================
# Analysis 2: sliding all
# ============================================================

def run_sliding_all(data):
    subject = data['subject']

    results_dir = ensure_dir(
        os.path.join(
            CS.RESULTS_ROOT,
            'decoding_idsess',
            subject,
        )
    )

    figures_dir = ensure_dir(
        os.path.join(
            CS.FIGURES_ROOT,
            'decoding_idsess',
            subject,
        )
    )

    X_t1_stim = data['X_t1_stim']
    X_t1_resp = data['X_t1_resp']
    X_t2_stim = data['X_t2_stim']

    times_t1_stim = data['times_t1_stim']
    times_t1_resp = data['times_t1_resp']
    times_t2_stim = data['times_t2_stim']

    ch_names_t1_stim = np.asarray(data['ep_t1_stim'].ch_names, dtype=str)
    ch_names_t1_resp = np.asarray(data['ep_t1_resp'].ch_names, dtype=str)
    ch_names_t2_stim = np.asarray(data['ep_t2_stim'].ch_names, dtype=str)

    ch_pos_t1_stim = channel_positions_from_info(data['ep_t1_stim'].info, ch_names_t1_stim)
    ch_pos_t1_resp = channel_positions_from_info(data['ep_t1_resp'].info, ch_names_t1_resp)
    ch_pos_t2_stim = channel_positions_from_info(data['ep_t2_stim'].info, ch_names_t2_stim)

    y_conf = data['y_conf']
    y_acc1 = data['y_acc1']
    y_acc2 = data['y_acc2']
    y_r1 = data['y_r1']
    y_r2 = data['y_r2']

    correct_mask_acc1 = y_acc1 == 1
    correct_mask_acc2 = y_acc2 == 1

    save_dict = {
        'subject': subject,
        'times_t1_stim': times_t1_stim,
        'times_t1_resp': times_t1_resp,
        'times_t2_stim': times_t2_stim,

        'confidence_rule': CS.CONFIDENCE_RULE,
        'confidence_label_schema': CS.CONFIDENCE_LABEL_SCHEMA,
        'accuracy_rule': 'Stimulus1/Response1/Stimulus2 each decode both acc1 and acc2',
        'direction_rule': data['direction_rule'],
        'direction_behavior_source': data['direction_behavior_source'],
        'direction_mapping_t1_stim': 'r1: 0=left, 1=right',
        'direction_mapping_t1_resp': 'r1: 0=left, 1=right',
        'direction_mapping_t2_stim': 'r2: 0=left, 1=right',
        'fit_par_model': CS.FIT_PAR_MODEL,
        'sub2_w1': data['w1'],
        'abs1': data['abs1_values'],

        'y_conf': y_conf,
        'y_acc1': y_acc1,
        'y_acc2': y_acc2,
        'y_r1': y_r1,
        'y_r2': y_r2,
        'correct_mask_acc1': correct_mask_acc1,
        'correct_mask_acc2': correct_mask_acc2,
        'y_conf_acc1_correct': y_conf[correct_mask_acc1],
        'y_conf_acc2_correct': y_conf[correct_mask_acc2],

        'behavior_sessions': np.array(data['behavior_sessions'], dtype=str),
        'eeg_sessions': np.array(data['keep_sessions'], dtype=str),
    }

    seed_t1_resp = CS.DEFAULT_RANDOM_STATE
    seed_t2_stim = CS.DEFAULT_RANDOM_STATE + 1000
    seed_t1_stim = CS.DEFAULT_RANDOM_STATE + 2000

    jobs = [
        # ------------------------------------------------------------
        # Stimulus1: confidence, acc1, acc2, direction r1
        # ------------------------------------------------------------
        (
            't1_stim_conf_all_trials', X_t1_stim, y_conf, times_t1_stim,
            'Task1 Stimulus Confidence all trials',
            'Task1Stim_Confidence_all', seed_t1_stim,
        ),
        (
            't1_stim_conf_acc1_correct_trials', X_t1_stim[correct_mask_acc1],
            y_conf[correct_mask_acc1], times_t1_stim,
            'Task1 Stimulus Confidence, acc1 correct trials only',
            'Task1Stim_Confidence_acc1_correct', seed_t1_stim,
        ),
        (
            't1_stim_conf_acc2_correct_trials', X_t1_stim[correct_mask_acc2],
            y_conf[correct_mask_acc2], times_t1_stim,
            'Task1 Stimulus Confidence, acc2 correct trials only',
            'Task1Stim_Confidence_acc2_correct', seed_t1_stim,
        ),
        (
            't1_stim_accuracy_acc1_all_trials', X_t1_stim, y_acc1, times_t1_stim,
            'Task1 Stimulus Accuracy acc1', 'Task1Stim_Accuracy_acc1', seed_t1_stim,
        ),
        (
            't1_stim_accuracy_acc2_all_trials', X_t1_stim, y_acc2, times_t1_stim,
            'Task1 Stimulus Accuracy acc2', 'Task1Stim_Accuracy_acc2', seed_t1_stim,
        ),
        (
            't1_stim_direction_r1_all_trials', X_t1_stim, y_r1, times_t1_stim,
            'Task1 Stimulus Direction r1, left=0 right=1',
            'Task1Stim_Direction_r1', seed_t1_stim,
        ),

        # ------------------------------------------------------------
        # Response1: confidence, acc1, acc2, direction r1
        # ------------------------------------------------------------
        (
            't1_resp_conf_all_trials', X_t1_resp, y_conf, times_t1_resp,
            'Task1 Response Confidence all trials',
            'Task1Resp_Confidence_all', seed_t1_resp,
        ),
        (
            't1_resp_conf_acc1_correct_trials', X_t1_resp[correct_mask_acc1],
            y_conf[correct_mask_acc1], times_t1_resp,
            'Task1 Response Confidence, acc1 correct trials only',
            'Task1Resp_Confidence_acc1_correct', seed_t1_resp,
        ),
        (
            't1_resp_conf_acc2_correct_trials', X_t1_resp[correct_mask_acc2],
            y_conf[correct_mask_acc2], times_t1_resp,
            'Task1 Response Confidence, acc2 correct trials only',
            'Task1Resp_Confidence_acc2_correct', seed_t1_resp,
        ),
        (
            't1_resp_accuracy_acc1_all_trials', X_t1_resp, y_acc1, times_t1_resp,
            'Task1 Response Accuracy acc1', 'Task1Resp_Accuracy_acc1', seed_t1_resp,
        ),
        (
            't1_resp_accuracy_acc2_all_trials', X_t1_resp, y_acc2, times_t1_resp,
            'Task1 Response Accuracy acc2', 'Task1Resp_Accuracy_acc2', seed_t1_resp,
        ),
        (
            't1_resp_direction_r1_all_trials', X_t1_resp, y_r1, times_t1_resp,
            'Task1 Response Direction r1, left=0 right=1',
            'Task1Resp_Direction_r1', seed_t1_resp,
        ),

        # ------------------------------------------------------------
        # Stimulus2: confidence, acc1, acc2, direction r2
        # ------------------------------------------------------------
        (
            't2_stim_conf_all_trials', X_t2_stim, y_conf, times_t2_stim,
            'Task2 Stimulus Confidence all trials',
            'Task2Stim_Confidence_all', seed_t2_stim,
        ),
        (
            't2_stim_conf_acc1_correct_trials', X_t2_stim[correct_mask_acc1],
            y_conf[correct_mask_acc1], times_t2_stim,
            'Task2 Stimulus Confidence, acc1 correct trials only',
            'Task2Stim_Confidence_acc1_correct', seed_t2_stim,
        ),
        (
            't2_stim_conf_acc2_correct_trials', X_t2_stim[correct_mask_acc2],
            y_conf[correct_mask_acc2], times_t2_stim,
            'Task2 Stimulus Confidence, acc2 correct trials only',
            'Task2Stim_Confidence_acc2_correct', seed_t2_stim,
        ),
        (
            't2_stim_accuracy_acc1_all_trials', X_t2_stim, y_acc1, times_t2_stim,
            'Task2 Stimulus Accuracy acc1', 'Task2Stim_Accuracy_acc1', seed_t2_stim,
        ),
        (
            't2_stim_accuracy_acc2_all_trials', X_t2_stim, y_acc2, times_t2_stim,
            'Task2 Stimulus Accuracy acc2', 'Task2Stim_Accuracy_acc2', seed_t2_stim,
        ),
        (
            't2_stim_direction_r2_all_trials', X_t2_stim, y_r2, times_t2_stim,
            'Task2 Stimulus Direction r2, left=0 right=1',
            'Task2Stim_Direction_r2', seed_t2_stim,
        ),
    ]

    for prefix, X, y, times, name, fig_prefix, seed in jobs:
        result, status, msg = run_sliding_condition(
            X=X,
            y=y,
            times=times,
            subject=subject,
            condition_name=name,
            figure_prefix=fig_prefix,
            figures_dir=figures_dir,
            random_state=seed,
        )

        add_sliding_result(
            save_dict,
            prefix=prefix,
            result=result,
            status=status,
            message=msg,
        )

        if prefix.startswith('t1_stim_'):
            pattern_ch_names = ch_names_t1_stim
            pattern_ch_pos = ch_pos_t1_stim
        elif prefix.startswith('t1_resp_'):
            pattern_ch_names = ch_names_t1_resp
            pattern_ch_pos = ch_pos_t1_resp
        elif prefix.startswith('t2_stim_'):
            pattern_ch_names = ch_names_t2_stim
            pattern_ch_pos = ch_pos_t2_stim
        else:
            raise RuntimeError(f'Unknown pattern condition prefix: {prefix}')

        pattern_result, pattern_status, pattern_msg = run_pattern_condition(
            X=X,
            y=y,
            times=times,
            ch_names=pattern_ch_names,
            ch_pos=pattern_ch_pos,
            condition_name=name,
            random_state=seed,
        )

        add_pattern_result(
            save_dict,
            prefix=prefix,
            result=pattern_result,
            status=pattern_status,
            message=pattern_msg,
        )

    # Keep the historical filename for downstream compatibility; the NPZ now
    # contains Stimulus1, acc1/acc2, and direction results as additional keys.
    npz_path = os.path.join(
        results_dir,
        f'{subject}_Task1Resp_Task2Stim_Confidence_Accuracy_scores.npz',
    )

    np.savez(npz_path, **save_dict)

    save_behavior_used(
        beh_aligned=data['beh_aligned'],
        save_path=os.path.join(
            results_dir,
            f'{subject}_behavior_used_for_task1_response_task2_stim_confidence_accuracy.csv',
        ),
        w1=data['w1'],
        abs1_values=data['abs1_values'],
        y_conf=y_conf,
        y_acc1=y_acc1,
        y_acc2=y_acc2,
        y_r1=y_r1,
        y_r2=y_r2,
        correct_mask_acc1=correct_mask_acc1,
        correct_mask_acc2=correct_mask_acc2,
    )

    print(f'[SAVE] sliding_all npz: {os.path.abspath(npz_path)}')

def run_sliding_patterns_only(data):
    """Add/refresh Haufe patterns for the same 18 sliding_all conditions."""
    subject = data['subject']
    results_dir = ensure_dir(
        os.path.join(
            CS.RESULTS_ROOT,
            'decoding_idsess',
            subject,
        )
    )
    npz_path = os.path.join(
        results_dir,
        f'{subject}_Task1Resp_Task2Stim_Confidence_Accuracy_scores.npz',
    )

    if os.path.exists(npz_path):
        with np.load(npz_path, allow_pickle=True) as existing:
            save_dict = {key: existing[key] for key in existing.files}
        if utils.confidence_rule_polarity(save_dict.get('confidence_rule', '')) != 'high_ge':
            raise ValueError('confidence polarity differs: recover patterns into a separate new result, preserving the legacy score archive')
        print(f'[LOAD] preserve existing score NPZ: {os.path.abspath(npz_path)}')
    else:
        save_dict = {
            'subject': subject,
            'times_t1_stim': data['times_t1_stim'],
            'times_t1_resp': data['times_t1_resp'],
            'times_t2_stim': data['times_t2_stim'],
            'confidence_rule': CS.CONFIDENCE_RULE,
        'confidence_label_schema': CS.CONFIDENCE_LABEL_SCHEMA,
            'accuracy_rule': 'Stimulus1/Response1/Stimulus2 each decode both acc1 and acc2',
            'direction_rule': data['direction_rule'],
            'direction_behavior_source': data['direction_behavior_source'],
            'direction_mapping_t1_stim': 'r1: 0=left, 1=right',
            'direction_mapping_t1_resp': 'r1: 0=left, 1=right',
            'direction_mapping_t2_stim': 'r2: 0=left, 1=right',
            'fit_par_model': CS.FIT_PAR_MODEL,
            'sub2_w1': data['w1'],
            'abs1': data['abs1_values'],
            'y_conf': data['y_conf'],
            'y_acc1': data['y_acc1'],
            'y_acc2': data['y_acc2'],
            'y_r1': data['y_r1'],
            'y_r2': data['y_r2'],
            'behavior_sessions': np.array(data['behavior_sessions'], dtype=str),
            'eeg_sessions': np.array(data['keep_sessions'], dtype=str),
        }
        print('[INFO] score NPZ does not exist; create a pattern-only NPZ')

    X_t1_stim = data['X_t1_stim']
    X_t1_resp = data['X_t1_resp']
    X_t2_stim = data['X_t2_stim']
    times_t1_stim = data['times_t1_stim']
    times_t1_resp = data['times_t1_resp']
    times_t2_stim = data['times_t2_stim']

    y_conf = data['y_conf']
    y_acc1 = data['y_acc1']
    y_acc2 = data['y_acc2']
    y_r1 = data['y_r1']
    y_r2 = data['y_r2']

    correct_mask_acc1 = y_acc1 == 1
    correct_mask_acc2 = y_acc2 == 1

    ch_names_t1_stim = np.asarray(data['ep_t1_stim'].ch_names, dtype=str)
    ch_names_t1_resp = np.asarray(data['ep_t1_resp'].ch_names, dtype=str)
    ch_names_t2_stim = np.asarray(data['ep_t2_stim'].ch_names, dtype=str)
    ch_pos_t1_stim = channel_positions_from_info(data['ep_t1_stim'].info, ch_names_t1_stim)
    ch_pos_t1_resp = channel_positions_from_info(data['ep_t1_resp'].info, ch_names_t1_resp)
    ch_pos_t2_stim = channel_positions_from_info(data['ep_t2_stim'].info, ch_names_t2_stim)

    seed_t1_resp = CS.DEFAULT_RANDOM_STATE
    seed_t2_stim = CS.DEFAULT_RANDOM_STATE + 1000
    seed_t1_stim = CS.DEFAULT_RANDOM_STATE + 2000

    jobs = [
        (
            't1_stim_conf_all_trials', X_t1_stim, y_conf, times_t1_stim,
            ch_names_t1_stim, ch_pos_t1_stim,
            'Task1 Stimulus Confidence all trials', seed_t1_stim,
        ),
        (
            't1_stim_conf_acc1_correct_trials', X_t1_stim[correct_mask_acc1],
            y_conf[correct_mask_acc1], times_t1_stim, ch_names_t1_stim, ch_pos_t1_stim,
            'Task1 Stimulus Confidence, acc1 correct trials only', seed_t1_stim,
        ),
        (
            't1_stim_conf_acc2_correct_trials', X_t1_stim[correct_mask_acc2],
            y_conf[correct_mask_acc2], times_t1_stim, ch_names_t1_stim, ch_pos_t1_stim,
            'Task1 Stimulus Confidence, acc2 correct trials only', seed_t1_stim,
        ),
        (
            't1_stim_accuracy_acc1_all_trials', X_t1_stim, y_acc1, times_t1_stim,
            ch_names_t1_stim, ch_pos_t1_stim, 'Task1 Stimulus Accuracy acc1', seed_t1_stim,
        ),
        (
            't1_stim_accuracy_acc2_all_trials', X_t1_stim, y_acc2, times_t1_stim,
            ch_names_t1_stim, ch_pos_t1_stim, 'Task1 Stimulus Accuracy acc2', seed_t1_stim,
        ),
        (
            't1_stim_direction_r1_all_trials', X_t1_stim, y_r1, times_t1_stim,
            ch_names_t1_stim, ch_pos_t1_stim,
            'Task1 Stimulus Direction r1, left=0 right=1', seed_t1_stim,
        ),
        (
            't1_resp_conf_all_trials', X_t1_resp, y_conf, times_t1_resp,
            ch_names_t1_resp, ch_pos_t1_resp,
            'Task1 Response Confidence all trials', seed_t1_resp,
        ),
        (
            't1_resp_conf_acc1_correct_trials', X_t1_resp[correct_mask_acc1],
            y_conf[correct_mask_acc1], times_t1_resp, ch_names_t1_resp, ch_pos_t1_resp,
            'Task1 Response Confidence, acc1 correct trials only', seed_t1_resp,
        ),
        (
            't1_resp_conf_acc2_correct_trials', X_t1_resp[correct_mask_acc2],
            y_conf[correct_mask_acc2], times_t1_resp, ch_names_t1_resp, ch_pos_t1_resp,
            'Task1 Response Confidence, acc2 correct trials only', seed_t1_resp,
        ),
        (
            't1_resp_accuracy_acc1_all_trials', X_t1_resp, y_acc1, times_t1_resp,
            ch_names_t1_resp, ch_pos_t1_resp, 'Task1 Response Accuracy acc1', seed_t1_resp,
        ),
        (
            't1_resp_accuracy_acc2_all_trials', X_t1_resp, y_acc2, times_t1_resp,
            ch_names_t1_resp, ch_pos_t1_resp, 'Task1 Response Accuracy acc2', seed_t1_resp,
        ),
        (
            't1_resp_direction_r1_all_trials', X_t1_resp, y_r1, times_t1_resp,
            ch_names_t1_resp, ch_pos_t1_resp,
            'Task1 Response Direction r1, left=0 right=1', seed_t1_resp,
        ),
        (
            't2_stim_conf_all_trials', X_t2_stim, y_conf, times_t2_stim,
            ch_names_t2_stim, ch_pos_t2_stim,
            'Task2 Stimulus Confidence all trials', seed_t2_stim,
        ),
        (
            't2_stim_conf_acc1_correct_trials', X_t2_stim[correct_mask_acc1],
            y_conf[correct_mask_acc1], times_t2_stim, ch_names_t2_stim, ch_pos_t2_stim,
            'Task2 Stimulus Confidence, acc1 correct trials only', seed_t2_stim,
        ),
        (
            't2_stim_conf_acc2_correct_trials', X_t2_stim[correct_mask_acc2],
            y_conf[correct_mask_acc2], times_t2_stim, ch_names_t2_stim, ch_pos_t2_stim,
            'Task2 Stimulus Confidence, acc2 correct trials only', seed_t2_stim,
        ),
        (
            't2_stim_accuracy_acc1_all_trials', X_t2_stim, y_acc1, times_t2_stim,
            ch_names_t2_stim, ch_pos_t2_stim, 'Task2 Stimulus Accuracy acc1', seed_t2_stim,
        ),
        (
            't2_stim_accuracy_acc2_all_trials', X_t2_stim, y_acc2, times_t2_stim,
            ch_names_t2_stim, ch_pos_t2_stim, 'Task2 Stimulus Accuracy acc2', seed_t2_stim,
        ),
        (
            't2_stim_direction_r2_all_trials', X_t2_stim, y_r2, times_t2_stim,
            ch_names_t2_stim, ch_pos_t2_stim,
            'Task2 Stimulus Direction r2, left=0 right=1', seed_t2_stim,
        ),
    ]

    for prefix, X, y, times, ch_names, ch_pos, name, seed in jobs:
        result, status, message = run_pattern_condition(
            X=X,
            y=y,
            times=times,
            ch_names=ch_names,
            ch_pos=ch_pos,
            condition_name=name,
            random_state=seed,
        )
        add_pattern_result(
            save_dict,
            prefix=prefix,
            result=result,
            status=status,
            message=message,
        )

    np.savez(npz_path, **save_dict)
    print(f'[SAVE] patterns added to NPZ: {os.path.abspath(npz_path)}')

# ============================================================
# Analysis 3: cross-task generalization
# ============================================================

def load_generalization_subject(subject):
    """Load only paired r1/s2 data, aligned before constructing the original labels."""
    sid = sub_id_from_subject(subject)
    frame = utils.read_behavior(os.path.join(CS.BEHAVIOR_DIR, CS.BEHAVIOR_FILENAME))
    sessions = utils.get_behavior_sessions_for_subject(frame, sid)
    eeg_sessions = utils.behavior_sessions_to_eeg_sessions(sessions)
    if len(set(eeg_sessions)) != len(eeg_sessions):
        raise utils.TrialAlignmentError('Multiple behavior recordings map to one EEG session')
    behavior = utils.get_behavior_blocks_by_sessions(frame, sid, sessions)
    blocks = {eeg: behavior.loc[behavior.id_sess.astype(str) == str(sess)].copy()
              for sess, eeg in zip(sessions, eeg_sessions)}
    indexed = {}
    for lock in ('r1', 's2'):
        candidates = glob(os.path.join(CS.CLEAN_EEG_ROOT, subject, CS.LOCK_CONFIGS[lock]['epoch_pattern']))
        indexed[lock] = {}
        for session in eeg_sessions:
            matches = [p for p in candidates if utils.file_has_exact_session(p, session)]
            if len(matches) != 1:
                raise utils.TrialAlignmentError(f'{subject} {session} {lock}: expected one file, got {len(matches)}')
            indexed[lock][session] = matches[0]
    left, right, aligned = utils.read_generalization_pairs(indexed['r1'], indexed['s2'], blocks)
    w1 = utils.get_subject_w1(utils.read_fit_par(os.path.join(CS.BEHAVIOR_DIR, CS.FIT_PAR_FILENAME)),
                              sid, model=CS.FIT_PAR_MODEL)
    conf, abs1 = utils.make_confidence_label(aligned, w1, abs_col='abs1')
    return dict(subject=subject, beh_aligned=aligned, behavior_sessions=sessions,
                keep_sessions=eeg_sessions, w1=w1, y_conf=conf, abs1_values=abs1,
                y_acc1=utils.get_behavior_accuracy_label(aligned, 'acc1'),
                y_acc2=utils.get_behavior_accuracy_label(aligned, 'acc2'),
                ep_t1_resp=left, ep_t2_stim=right,
                X_t1_resp=left.get_data(), X_t2_stim=right.get_data(),
                times_t1_resp=left.times.copy(), times_t2_stim=right.times.copy())


def run_generalization(data):
    subject = data['subject']

    results_dir = ensure_dir(
        os.path.join(
            CS.RESULTS_ROOT,
            'cross_task_generalization',
            subject,
        )
    )

    figures_dir = ensure_dir(
        os.path.join(
            CS.FIGURES_ROOT,
            'cross_task_generalization',
            subject,
        )
    )

    X_train = data['X_t1_resp']
    X_test = data['X_t2_stim']

    times_train = data['times_t1_resp']
    times_test = data['times_t2_stim']

    # Accuracy generalization:
    # train label and test label both use acc1.
    y_train_acc = data['y_acc1']
    y_test_acc = data['y_acc1']

    y_acc1 = data['y_acc1']
    y_acc2 = data['y_acc2']

    y_conf = data['y_conf']
    y_train_conf = y_conf
    y_test_conf = y_conf

    correct_train_mask = y_train_acc == 1
    correct_test_mask = y_test_acc == 1

    scores_acc, acc_status, acc_msg = run_generalization_condition(
        X_train=X_train,
        y_train=y_train_acc,
        X_test=X_test,
        y_test=y_test_acc,
        subject=subject,
        condition_name='Accuracy Generalization acc1: Task1 Response -> Task2 Stimulus',
        figure_prefix='gen_accuracy_acc1_cross_task',
        figures_dir=figures_dir,
        times_train=times_train,
        times_test=times_test,
    )

    scores_conf, conf_status, conf_msg = run_generalization_condition(
        X_train=X_train,
        y_train=y_train_conf,
        X_test=X_test,
        y_test=y_test_conf,
        subject=subject,
        condition_name='Confidence Generalization all trials: Task1 Response -> Task2 Stimulus',
        figure_prefix='gen_confidence_cross_task',
        figures_dir=figures_dir,
        times_train=times_train,
        times_test=times_test,
    )

    scores_conf_correct, conf_corr_status, conf_corr_msg = run_generalization_condition(
        X_train=X_train[correct_train_mask],
        y_train=y_train_conf[correct_train_mask],
        X_test=X_test[correct_test_mask],
        y_test=y_test_conf[correct_test_mask],
        subject=subject,
        condition_name='Confidence Generalization correct trials only, acc1 correct',
        figure_prefix='gen_confidence_correct_acc1_trials_cross_task',
        figures_dir=figures_dir,
        times_train=times_train,
        times_test=times_test,
    )

    npz_path = os.path.join(
        results_dir,
        f'{subject}_generalization_results.npz',
    )

    np.savez(
        npz_path,
        subject=subject,
        **utils.generalization_result_metadata(
            data['ep_t1_resp'], data['ep_t2_stim'],
            'all_r1_to_all_s2; StandardScaler+LogisticRegressionCV(l1,liblinear,Cs=logspace(-3,3,7),cv=5,roc_auc)'
        ),
        scores_gen_acc=scores_acc,
        scores_gen_conf=scores_conf,
        scores_gen_conf_correct_trials=scores_conf_correct,

        acc_status=acc_status,
        acc_message=acc_msg,
        conf_status=conf_status,
        conf_message=conf_msg,
        conf_correct_status=conf_corr_status,
        conf_correct_message=conf_corr_msg,

        times_train=times_train,
        times_test=times_test,

        confidence_rule=CS.CONFIDENCE_RULE,
        accuracy_rule_task1='Task1Resp accuracy/generalization uses acc1',
        accuracy_rule_task2='Task2Stim accuracy/generalization uses acc1',
        fit_par_model=CS.FIT_PAR_MODEL,
        sub2_w1=data['w1'],
        abs1=data['abs1_values'],

        y_acc1=y_acc1,
        y_acc2=y_acc2,
        y_train_acc=y_train_acc,
        y_test_acc=y_test_acc,
        y_conf=y_conf,

        correct_train_mask=correct_train_mask,
        correct_test_mask=correct_test_mask,
        y_train_conf_correct=y_train_conf[correct_train_mask],
        y_test_conf_correct=y_test_conf[correct_test_mask],

        behavior_sessions=np.array(data['behavior_sessions'], dtype=str),
        eeg_sessions=np.array(data['keep_sessions'], dtype=str),
    )

    save_behavior_used(
        beh_aligned=data['beh_aligned'],
        save_path=os.path.join(
            results_dir,
            f'{subject}_behavior_used_for_cross_task_generalization.csv',
        ),
        w1=data['w1'],
        abs1_values=data['abs1_values'],
        y_conf=y_conf,
        y_acc1=y_acc1,
        y_acc2=y_acc2,
        y_acc_t1_used=y_train_acc,
        y_acc_t2_used=y_test_acc,
    )

    print(f'[SAVE] generalization npz: {os.path.abspath(npz_path)}')


# ============================================================
# Main
# ============================================================

def _pattern_file_sha256(path):
    digest = hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def _pattern_score_reference(epochs, X, y, request, metadata, results_dir, core_name, behavior=None):
    """Validate unchanged score provenance, allowing only known label complement.

    A legacy score without model/trial metadata is recorded as such. Attaching
    its SHA is lineage, not a claim that its original CV has been reproduced.
    """
    score_path = Path(results_dir)/(core_name+'_scores.npz')
    score_hash = _pattern_file_sha256(score_path)
    scalar = lambda values,key:str(np.asarray(values[key]).item())
    with np.load(score_path,allow_pickle=False) as source:
        for key in ('sub','load_data','decode_type','decode_method','preprocessing_schema','epoch_pattern'):
            if scalar(source,key) != str(request[key]):
                raise ValueError('Pattern/score identity mismatch: '+key)
        for key in ('baseline','crop'):
            if not np.array_equal(np.asarray(source[key]),np.asarray(request[key])):
                raise ValueError('Pattern/score preprocessing mismatch: '+key)
        if float(source['resample_hz']) != float(request['resample_hz']):
            raise ValueError('Pattern/score resampling differs')
        if not np.allclose(source['times'],epochs.times,rtol=0,atol=1e-9) or source['times'].shape != epochs.times.shape:
            raise ValueError('Pattern/score time axis differs')
        if int(source['n_trials']) != len(y) or len(y) != len(X):
            raise ValueError('Pattern/score trial counts differ')
        for key in ('behavior_sessions','eeg_sessions','cv_description'):
            if not np.array_equal(np.asarray(source[key]),np.asarray(metadata[key])):
                raise ValueError('Pattern/score selection or CV metadata differs: '+key)
        scores = np.asarray(source['scores_raw'])
        if (scores.ndim!=2 or scores.shape[1]!=len(epochs.times) or not np.isfinite(scores).all()
                or np.any((scores<0)|(scores>1))):
            raise ValueError('Invalid source ROC AUC scores')
        old_rule,new_rule = scalar(source,'label_definition'),str(request['label_definition'])
        relation = 'same'
        if request['decode_type']=='w1':
            old_polarity = utils.confidence_rule_polarity(old_rule)
            if utils.confidence_rule_polarity(new_rule)!='high_ge':
                raise ValueError('Corrected w1 patterns require high=1 iff abs1 >= w1')
            for rule in (old_rule,new_rule):
                if re.search(r'\(w1=([^()]*)\)$',rule) is None:
                    raise ValueError('Cannot establish the individual w1 threshold from score metadata')
            old_w1 = float(re.search(r'\(w1=([^()]*)\)$',old_rule).group(1))
            new_w1 = float(re.search(r'\(w1=([^()]*)\)$',new_rule).group(1))
            if not np.isclose(old_w1,new_w1,rtol=0,atol=1e-12):
                raise ValueError('Pattern/score individual w1 threshold differs')
            relation = 'binary_complement' if old_polarity=='legacy_low_lt' else 'same'
        elif old_rule != new_rule:
            raise ValueError('Pattern/score targets differ')
        model_validation = 'legacy_score_model_not_recorded'
        if 'decoding_model_json' in source.files:
            if json.loads(scalar(source,'decoding_model_json')) != pattern_model_config(CS.DEFAULT_RANDOM_STATE):
                raise ValueError('Pattern parameters differ from the recorded score classifier')
            model_validation = 'recorded_model_matches'
    provenance = dict(score_reference_file=score_path.name,score_reference_sha256=score_hash,
        score_fit_label_definition=old_rule,score_label_relation=relation,
        score_model_validation=model_validation,score_trial_validation='legacy_count_sessions_time_only')
    behavior_path = Path(results_dir)/(core_name+'_behavior.csv')
    if behavior_path.is_file() and behavior is not None:
        behavior_hash = _pattern_file_sha256(behavior_path)
        saved = pd.read_csv(behavior_path)
        key = '_epoch_trial_key'
        if len(saved)!=len(y):
            raise ValueError('Saved behavior and current EEG trial counts differ')
        if key in saved.columns and key in behavior.columns and 'decoding_label' in saved.columns:
            if not np.array_equal(saved[key].astype(str).to_numpy(),behavior[key].astype(str).to_numpy()):
                raise ValueError('Pattern/score trial keys or order changed')
            expected = 1-np.asarray(y) if relation=='binary_complement' else np.asarray(y)
            if not np.array_equal(saved['decoding_label'].to_numpy(),expected):
                raise ValueError('Pattern/score label partitions differ on aligned trials')
            provenance.update(score_behavior_file=behavior_path.name,score_behavior_sha256=behavior_hash,
                score_trial_validation='aligned_trial_keys_and_saved_decoding_labels')
    return provenance


def save_selected_patterns(epochs, X, y, request, metadata, results_dir, core_name, behavior=None):
    """Replace selected centered patterns; never change score/behavior artifacts."""
    path = Path(results_dir)/(core_name+'_patterns.npz')
    path.unlink(missing_ok=True)
    provenance = _pattern_score_reference(epochs,X,y,request,metadata,results_dir,core_name,behavior)
    channel_names = np.asarray(epochs.ch_names,dtype=str)
    positions = channel_positions_from_info(epochs.info,channel_names)
    pattern,status,message = run_pattern_condition(X=X,y=y,times=epochs.times,ch_names=channel_names,
        ch_pos=positions,condition_name=core_name,random_state=CS.DEFAULT_RANDOM_STATE)
    if pattern is None:
        print('[WARN] {} patterns {}: {}'.format(core_name,status,message))
        return None
    score_path = Path(results_dir)/provenance['score_reference_file']
    if _pattern_file_sha256(score_path)!=provenance['score_reference_sha256']:
        raise RuntimeError('Source AUC file changed during pattern fitting')
    if 'score_behavior_file' in provenance:
        if _pattern_file_sha256(Path(results_dir)/provenance['score_behavior_file'])!=provenance['score_behavior_sha256']:
            raise RuntimeError('Saved behavior changed during pattern fitting')
    payload = {**request,**metadata,**pattern,**provenance}
    with tempfile.NamedTemporaryFile(dir=results_dir,suffix='.npz',delete=False) as stream:
        temporary = Path(stream.name)
        np.savez_compressed(stream,**payload)
    try:
        os.replace(str(temporary),str(path))
    finally:
        temporary.unlink(missing_ok=True)
    print('[SAVE] corrected centered patterns: '+str(path.resolve()))
    return pattern



def run_selected_sliding(data, request, n_jobs, *, patterns_only=False):
    """Run one lock/label, optionally exporting patterns without AUC fitting."""
    subject = data['subject']
    lock = request['load_data']
    epochs = data['epochs']
    X = epochs.get_data(copy=False)
    y, label_definition = utils.select_sliding_label(
        data['beh_aligned'], request, data['w1']
    )
    request = {**request, 'label_definition': label_definition}
    results_dir = ensure_dir(os.path.join(CS.RESULTS_ROOT, 'decoding_idsess', subject))
    core_name = utils.build_decoding_core_name(
        subject, lock, request['decode_type'], request['decode_method']
    )
    metadata = {
        'cv_description': (
            f"StratifiedShuffleSplit(n_splits={CS.DEFAULT_N_SPLITS}, "
            f"test_size={CS.DEFAULT_TEST_SIZE}, random_state={CS.DEFAULT_RANDOM_STATE})"
        ),
        'behavior_sessions': np.asarray(data['behavior_sessions'], dtype=str),
        'eeg_sessions': np.asarray(data['keep_sessions'], dtype=str),
        'n_trials': np.array(len(y)),
        'n_jobs': np.array(n_jobs),
    }
    if patterns_only:
        # Explicit exceptions for confirmed single-class sub44/sub67 w1 conditions.
        # Recheck labels so a later two-class dataset is still fitted normally.
        if (subject in ('sub44', 'sub67') and request['decode_type'] == 'w1'
                and np.unique(y).size == 1):
            (Path(results_dir)/(core_name+'_patterns.npz')).unlink(missing_ok=True)
            print(f'[SKIP] patterns {core_name}: known {subject} w1 single-class '
                  'condition; continue batch without saving patterns')
            return None
        pattern = save_selected_patterns(
            epochs, X, y, request, metadata, results_dir, core_name,
            behavior=data['beh_aligned'],
        )
        if pattern is None:
            # A recovery batch must not treat a skipped pattern as a success.
            raise RuntimeError(f'{core_name}: patterns were not saved; see the error above')
        return pattern

    metadata['decoding_model_json'] = json.dumps(pattern_model_config(CS.DEFAULT_RANDOM_STATE),sort_keys=True,separators=(',',':'))
    result = utils.run_sliding_decoding_core(
        X=X,
        y=y,
        times=epochs.times,
        random_state=CS.DEFAULT_RANDOM_STATE,
        test_size=CS.DEFAULT_TEST_SIZE,
        n_splits=CS.DEFAULT_N_SPLITS,
        n_jobs=n_jobs,
    )
    figures_dir = ensure_dir(os.path.join(CS.FIGURES_ROOT, 'decoding_idsess', subject))
    score_path = os.path.join(results_dir, f'{core_name}_scores.npz')
    utils.save_standard_sliding_npz(
        score_path,
        {
            'scores_raw': result['scores'],
            'scores_mean': result['scores_mean'],
            'scores_sem': result['scores_sem'],
            'times': result['times'],
        },
        request,
        metadata,
    )

    behavior_used = data['beh_aligned'].copy()
    behavior_used['decoding_label'] = y
    behavior_used.to_csv(
        os.path.join(results_dir, f'{core_name}_behavior.csv'),
        index=False,
        encoding='utf-8-sig',
    )
    with open(
        os.path.join(results_dir, f'{core_name}_alignment.txt'),
        'w',
        encoding='utf-8',
    ) as handle:
        handle.write(f'sub={subject}\n')
        handle.write(f'behavior_sessions={data["behavior_sessions"]}\n')
        handle.write(f'eeg_sessions={data["keep_sessions"]}\n')
        handle.write(f'n_trials={len(y)}\n')

    utils.plot_sliding_auc_with_sem(
        times=result['times'],
        scores_mean=result['scores_mean'],
        scores_sem=result['scores_sem'],
        title=f'{core_name} AUC',
        save_path=os.path.join(figures_dir, f'{core_name}_basic.png'),
        chance_level=CS.CHANCE_LEVEL,
    )

    save_selected_patterns(
        epochs, X, y, request, metadata, results_dir, core_name,
            behavior=data['beh_aligned'],
    )

    print(f'[SAVE] selected sliding: {os.path.abspath(score_path)}')
    return result


def build_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject', default=sub, help='Subject folder, e.g. sub18')
    parser.add_argument(
        '--analysis',
        default='sliding',
        choices=[
            'all', 'confidence_by_difficulty', 'sliding', 'sliding_all',
            'patterns_only', 'selected_patterns_only', 'generalization',
        ],
        help='selected_patterns_only: recover one selected lock/label; '
             'patterns_only: legacy multi-condition recovery',
    )
    parser.add_argument('--load-data', choices=('s1', 'r1', 's2'), default=load_data)
    parser.add_argument('--decode-type', choices=CS.VALID_DECODE_TYPES, default=decode_type)
    parser.add_argument('--decode-method', choices=('sliding', 'generalization'), default=decode_method)
    parser.add_argument('--n-jobs', type=int, default=n_jobs)
    return parser


def main():
    global n_jobs
    args = build_arg_parser().parse_args()

    subject = args.subject
    analysis = args.analysis

    if args.n_jobs < 1:
        raise ValueError('--n-jobs must be at least 1')
    n_jobs = args.n_jobs
    request = None
    if analysis in ('sliding', 'selected_patterns_only'):
        request = utils.resolve_decoding_request(
            subject, args.load_data, args.decode_type, args.decode_method
        )
        if request['decode_method'] != 'sliding':
            raise ValueError(
                'selected 入口只运行 sliding；旧 generalization 请用 --analysis generalization'
            )

    print('\n' + '#' * 100)
    print(f'SERVER SINGLE SUBJECT DECODING')
    print(f'Subject: {subject}')
    print(f'Analysis: {analysis}')
    print('#' * 100)

    if analysis in ('sliding', 'selected_patterns_only'):
        data = utils.load_selected_subject(subject, request)
        return run_selected_sliding(
            data, request, args.n_jobs,
            patterns_only=(analysis == 'selected_patterns_only'),
        )

    if analysis == 'generalization':
        return run_generalization(load_generalization_subject(subject))

    include_sliding_extensions = analysis in ['all', 'sliding', 'sliding_all', 'patterns_only']
    data = load_subject_common(
        subject,
        include_sliding_extensions=include_sliding_extensions,
    )

    if analysis in ['all', 'confidence_by_difficulty']:
        run_confidence_by_difficulty(data)

    if analysis in ['all', 'sliding_all']:
        run_sliding_all(data)

    if analysis == 'patterns_only':
        run_sliding_patterns_only(data)

    if analysis in ['all', 'generalization']:
        run_generalization(load_generalization_subject(subject))

    print('\n' + '#' * 100)
    print(f'DONE SUBJECT: {subject}')
    print('#' * 100)


if __name__ == "__main__":
    main()
