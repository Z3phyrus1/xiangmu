# -*- coding: utf-8 -*-
"""
Dual-task EEG preprocessing.

Change ``subject`` below and run this file directly.
One subject is processed at a time; there is no parallel processing.
"""

import json
import os
import sys
from glob import glob
from pathlib import Path

import mne
import numpy as np


# -----------------------------------------------------------------------------
# Project modules
# -----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import common_settings as CS
import utils
# -----------------------------------------------------------------------------
# Change subject here
# -----------------------------------------------------------------------------
subject = 'sub28'

# Later decoding reads clean_epochs_*.
# AutoReject is only an optional secondary output.
RUN_AUTOREJECT = False

LOCK_NAMES = {
    's1': 'task1',
    'r1': 'response1',
    's2': 'task2',
    'r2': 'response2',
}


def process_recording(raw_file, subject, results_dir, figures_dir,
                      overwrite=True, run_autoreject=False,
                      make_plots=True):
    """Process one BrainVision recording/session."""
    del overwrite  # keep the original behavior: clean FIF files are overwritten

    file_stem = os.path.basename(raw_file).replace('.vhdr', '').replace('-raw', '')
    session_num = utils.get_session_number(os.path.basename(raw_file))
    if session_num is None:
        raise ValueError(f'Cannot identify session from {raw_file}')

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    print('\n' + '=' * 60)
    print(f'Processing: {os.path.basename(raw_file)}')
    print(f'Session: {session_num}')
    print('=' * 60)

    # =====================================================================
    # Read + basic preprocessing
    # =====================================================================
    raw = mne.io.read_raw_brainvision(raw_file, preload=True)
    raw.set_montage('standard_1020')

    picks = mne.pick_types(raw.info, eeg=True)
    nyquist = raw.info['sfreq'] / 2.0
    notch_freqs = np.arange(50, 251, 50, dtype=float)
    notch_freqs = notch_freqs[notch_freqs < nyquist - 1.0]

    if len(notch_freqs) > 0:
        raw.notch_filter(notch_freqs, picks=picks, **CS.filter_args)
    raw.filter(CS.fmin, CS.fmax, picks=picks, **CS.filter_args)
    raw.set_eeg_reference('average', projection=False, verbose=False)

    # =====================================================================
    # Events: S1 - S1off - R1 - S2 - S2off - R2
    # =====================================================================
    events, _ = mne.events_from_annotations(
        raw, event_id=utils.brainvision_marker_code
    )

    event_id_tasks = utils.determine_event_id(subject, session_num)
    event_id_task1 = event_id_tasks['task1']
    event_id_task2 = event_id_tasks['task2']
    event_id_response = CS.response_id

    trial_table = utils.build_trial_table(
        events,
        raw.info['sfreq'],
        event_id_task1,
        event_id_task2,
        subject,
        session_num,
        file_stem,
    )
    print(f'Trials: {len(trial_table)}')

    timing_summary = utils.summarize_trial_timing(
        trial_table,
        expected_stimulus_duration=getattr(CS, 'EXPECTED_STIMULUS_DURATION', 0.3),
        expected_r1_to_s2=getattr(CS, 'EXPECTED_IDI', 0.42),
        tolerance=getattr(CS, 'MARKER_TIMING_TOLERANCE', 0.05),
    )
    utils.print_timing_summary(timing_summary)

    # =====================================================================
    # ICA: one solution for the whole session
    # =====================================================================
    clean_raw, ica = utils.run_ica_cleaning_raw(
        raw, figures_dir, file_stem, subject
    )

    # =====================================================================
    # Task1
    # =====================================================================
    print('\n--- Task1 ---')
    epochs_task1 = utils.make_one_epoch(
        clean_raw, trial_table, 's1', event_id_task1,
        CS.tmin_task1, CS.tmax_task1
    )

    # =====================================================================
    # Task2
    # =====================================================================
    print('\n--- Task2 ---')
    epochs_task2 = utils.make_one_epoch(
        clean_raw, trial_table, 's2', event_id_task2,
        CS.tmin_task2, CS.tmax_task2
    )

    # =====================================================================
    # Response1
    # =====================================================================
    print('\n--- Response1 ---')
    epochs_response1 = utils.make_one_epoch(
        clean_raw, trial_table, 'r1', event_id_response,
        CS.tmin_response, CS.tmax_response
    )

    # =====================================================================
    # Response2
    # =====================================================================
    print('\n--- Response2 ---')
    epochs_response2 = utils.make_one_epoch(
        clean_raw, trial_table, 'r2', event_id_response,
        CS.tmin_response, CS.tmax_response
    )

    # =====================================================================
    # Common S1 baseline mean
    # =====================================================================
    baseline_bank = utils.compute_s1_baseline(
        epochs_task1, CS.S1_BASELINE_WINDOW
    )

    epochs_task1 = utils.attach_baseline_metadata(
        epochs_task1, baseline_bank, copy=False
    )
    epochs_task2 = utils.attach_baseline_metadata(
        epochs_task2, baseline_bank, copy=False
    )
    epochs_response1 = utils.attach_baseline_metadata(
        epochs_response1, baseline_bank, copy=False
    )
    epochs_response2 = utils.attach_baseline_metadata(
        epochs_response2, baseline_bank, copy=False
    )

    # =====================================================================
    # Save clean epochs
    # =====================================================================
    clean_files = {
        's1': utils.save_clean_epochs(
            epochs_task1, results_dir, 'task1', subject, file_stem
        ),
        's2': utils.save_clean_epochs(
            epochs_task2, results_dir, 'task2', subject, file_stem
        ),
        'r1': utils.save_clean_epochs(
            epochs_response1, results_dir, 'response1', subject, file_stem
        ),
        'r2': utils.save_clean_epochs(
            epochs_response2, results_dir, 'response2', subject, file_stem
        ),
    }

    # Save baseline/trial audit information.
    audit_dir = os.path.join(results_dir, 'preprocessing_audit', file_stem)
    os.makedirs(audit_dir, exist_ok=True)
    utils.save_baseline_bank(
        os.path.join(audit_dir, 's1_baseline_mean.npz'), baseline_bank
    )
    trial_table.to_csv(
        os.path.join(audit_dir, 'trial_table.csv'), index=False
    )
    timing_summary.to_csv(
        os.path.join(audit_dir, 'timing_summary.csv'), index=False
    )

    # ERP figures use a corrected COPY only.
    if make_plots:
        utils.plot_common_baseline_erp(
            epochs_task1, event_id_task1,
            figures_dir, session_num, 'task1'
        )
        utils.plot_common_baseline_erp(
            epochs_task2, event_id_task2,
            figures_dir, session_num, 'task2'
        )
        utils.plot_common_baseline_erp(
            epochs_response1, event_id_response,
            figures_dir, session_num, 'response1'
        )
        utils.plot_common_baseline_erp(
            epochs_response2, event_id_response,
            figures_dir, session_num, 'response2'
        )

    # Optional AutoReject branch. It never replaces clean_epochs_*.
    if run_autoreject:
        utils.run_autoreject_branch(
            epochs_task1, figures_dir, session_num,
            'task1', subject, file_stem, results_dir
        )
        utils.run_autoreject_branch(
            epochs_task2, figures_dir, session_num,
            'task2', subject, file_stem, results_dir
        )
        utils.run_autoreject_branch(
            epochs_response1, figures_dir, session_num,
            'response1', subject, file_stem, results_dir
        )
        utils.run_autoreject_branch(
            epochs_response2, figures_dir, session_num,
            'response2', subject, file_stem, results_dir
        )

    status = {
        'status': 'complete',
        'n_trials': int(len(trial_table)),
        'ica_exclude': [int(x) for x in ica.exclude],
        'clean_files': clean_files,
        'canonical_clean_status': 'complete',
        'timing_qc_warning_metrics': [
            str(x)
            for x in timing_summary.loc[
                timing_summary['warning'], 'metric'
            ].tolist()
        ],
    }
    
    with open(
        os.path.join(audit_dir, 'manifest.json'),
        'w',
        encoding='utf-8'
    ) as f:
        json.dump(status, f, indent=2)
    print(f'\nFinished {file_stem}')
    print(f'  Task1: {len(epochs_task1)}')
    print(f'  Task2: {len(epochs_task2)}')
    print(f'  Response1: {len(epochs_response1)}')
    print(f'  Response2: {len(epochs_response2)}')

    return status


# =============================================================================
# Main: one manually selected subject, sequentially
# =============================================================================
if __name__ == '__main__':

    working_dir = os.path.join('../../..', 'data', 'eeg', subject)
    results_dir = os.path.join('../../..', 'data', 'clean_EEG', subject)
    figures_dir = os.path.join('../../..', 'figures', 'preprocessing_dual', subject)

    print(f'Subject: {subject}')
    print(f'EEG folder: {working_dir}')

    working_data = np.sort(
        glob(os.path.join(working_dir, '*', '*.vhdr'))
    )
    print(f'Found {len(working_data)} files')

    if len(working_data) == 0:
        raise FileNotFoundError(f'No .vhdr files found under {working_dir}')

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    for raw_file in working_data:
        process_recording(
            raw_file,
            subject,
            results_dir,
            figures_dir,
            run_autoreject=RUN_AUTOREJECT,
            make_plots=True,
        )

    print(f'\n{subject} preprocessing completed.')
