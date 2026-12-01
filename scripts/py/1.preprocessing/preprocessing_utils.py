# -*- coding: utf-8 -*-
"""Small preprocessing helpers used by 2.0.preprocessing_aftersoto.py."""

import os
import re

import mne
import numpy as np
import pandas as pd

import common_settings as CS
import utils
from eeg_baseline import SCHEMA, apply_analysis_baseline


def brainvision_marker_code(description):
    """Convert BrainVision Stimulus/S and Response/R markers to integers."""
    text = str(description).strip()
    lower = text.lower()

    if lower.startswith(('new segment', 'bad', 'edge')):
        return None
    if lower == 'syncstatus/sync on':
        return None

    match = re.fullmatch(r'(?:Stimulus/S|Response/R)\s*(\d+)', text, re.I)
    if match is None:
        raise ValueError(f'Unsupported annotation: {description!r}')
    return int(match.group(1))


def build_trial_table(events, sfreq, event_id_task1, event_id_task2,
                      subject, session_num, file_stem,
                      idi=0.42, tolerance=0.05):
    """Check the 6-marker trial structure and create stable trial IDs."""
    events = np.asarray(events)
    if events.ndim != 2 or events.shape[1] != 3 or len(events) == 0:
        raise ValueError('events must be a non-empty (n_events, 3) array')
    if len(events) % CS.events_per_trial != 0:
        raise ValueError(
            f'{len(events)} markers cannot form complete '
            f'{CS.events_per_trial}-marker trials'
        )

    s1_codes = set(event_id_task1.values())
    s2_codes = set(event_id_task2.values())
    response_codes = set(CS.response_id.values())
    stim_duration = float(getattr(CS, 'EXPECTED_STIMULUS_DURATION', 0.3))

    rows = []
    trial_blocks = events.reshape(-1, CS.events_per_trial, 3)

    for trial_id, block in enumerate(trial_blocks):
        samples = block[:, 0].astype(int)
        codes = block[:, 2].astype(int)

        for pos, allowed, name in [
            (0, s1_codes, 'S1'),
            (2, response_codes, 'R1'),
            (3, s2_codes, 'S2'),
            (5, response_codes, 'R2'),
        ]:
            if codes[pos] not in allowed:
                raise ValueError(
                    f'Trial {trial_id}: {name} marker={codes[pos]}, '
                    f'expected {sorted(allowed)}'
                )

        s1_duration = (samples[1] - samples[0]) / sfreq
        idi_duration = (samples[3] - samples[2]) / sfreq
        s2_duration = (samples[4] - samples[3]) / sfreq

        for name, observed, target in [
            ('S1 duration', s1_duration, stim_duration),
            ('IDI', idi_duration, idi),
            ('S2 duration', s2_duration, stim_duration),
        ]:
            if abs(observed - target) > tolerance + 1.0 / sfreq:
                raise ValueError(
                    f'Trial {trial_id}: {name}={observed:.4f}s, '
                    f'expected {target:.4f}s +/- {tolerance:.4f}s'
                )

        row = {
            'trial_id': trial_id,
            'trial_key': f'{subject}:sess{session_num}:{file_stem}:{trial_id}',
            'subject': subject,
            'session': session_num,
            'recording': file_stem,
            'n_trials': len(trial_blocks),
            's1_duration_s': s1_duration,
            'idi_s': idi_duration,
            's2_duration_s': s2_duration,
            's1_to_r1_s': (samples[2] - samples[0]) / sfreq,
            's2_to_r2_s': (samples[5] - samples[3]) / sfreq,
        }
        for pos, name in enumerate(['s1', 's1off', 'r1', 's2', 's2off', 'r2']):
            row[f'{name}_sample'] = samples[pos]
            row[f'{name}_code'] = codes[pos]
        rows.append(row)

    trial_table = pd.DataFrame(rows)

    if len(trial_table) > 1:
        baseline_starts = (
            trial_table['s1_sample'].to_numpy()[1:]
            + int(round(CS.S1_BASELINE_WINDOW[0] * sfreq))
        )
        previous_r2 = trial_table['r2_sample'].to_numpy()[:-1]
        if np.any(baseline_starts < previous_r2):
            raise ValueError('S1 baseline overlaps the previous trial')

    return trial_table


def run_ica_cleaning_raw(raw, figures_dir, file_stem, subject):
    """Fit one ICA to the whole recording and apply it once."""
    picks = mne.pick_types(raw.info, eeg=True, exclude='bads')
    cov = mne.compute_raw_covariance(
        raw, picks=picks, reject_by_annotation=True, verbose=False
    )

    ica = mne.preprocessing.ICA(noise_cov=cov, **CS.ica_args)
    ica.fit(raw, picks=picks, reject_by_annotation=True)

    eog_channels = [
        ch for ch in CS.ICA_EOG_CHANNELS
        if ch in raw.ch_names and ch not in raw.info['bads']
    ]
    if len(eog_channels) == 0:
        raise ValueError('No available EOG proxy channels for ICA cleaning')

    eog_idx, _ = ica.find_bads_eog(
        raw,
        ch_name=eog_channels,
        threshold=CS.ICA_EOG_THRESHOLD,
        measure='correlation',
    )
    muscle_idx, _ = ica.find_bads_muscle(
        raw, threshold=CS.ICA_MUSCLE_THRESHOLD
    )

    automatic_exclude = sorted(set(eog_idx + muscle_idx))
    manual_key = file_stem if file_stem in CS.MANUAL_ICA_EXCLUDE else subject
    ica.exclude = list(CS.MANUAL_ICA_EXCLUDE.get(manual_key, automatic_exclude))

    if len(ica.exclude) > 0:
        figures = ica.plot_properties(raw, picks=ica.exclude, show=False)
        for fig, idx in zip(figures, ica.exclude):
            fig.savefig(
                os.path.join(figures_dir, f'{file_stem}_ICA{idx}.png'),
                dpi=300,
                bbox_inches='tight',
            )

    clean_raw = raw.copy()
    ica.apply(clean_raw)
    return clean_raw, ica


def make_one_epoch(raw, trial_table, lock, event_id, tmin, tmax):
    """Create one lock while preserving the original trial identity."""
    events = np.column_stack([
        trial_table[f'{lock}_sample'].to_numpy(dtype=int),
        np.zeros(len(trial_table), dtype=int),
        trial_table[f'{lock}_code'].to_numpy(dtype=int),
    ])

    metadata = trial_table.copy()
    metadata['lock'] = lock

    epochs = mne.Epochs(
        raw,
        events=events,
        event_id=event_id,
        tmin=tmin,
        tmax=tmax,
        baseline=None,
        detrend=None,
        picks=mne.pick_types(raw.info, eeg=True),
        preload=True,
        proj=False,
        reject_by_annotation=True,
        metadata=metadata,
        on_missing='ignore',
        event_repeated='error',
        verbose=False,
    )

    if not np.array_equal(epochs.selection, np.arange(len(trial_table))):
        raise RuntimeError(
            f'{lock}: some trials were dropped. Stop instead of shifting trial alignment.'
        )
    return epochs


def make_task_epochs(raw, trial_table, event_id_task1, event_id_task2):
    """Return all four locks on their real time axes."""
    return {
        's1': make_one_epoch(raw, trial_table, 's1', event_id_task1,
                             CS.tmin_task1, CS.tmax_task1),
        'r1': make_one_epoch(raw, trial_table, 'r1', CS.response_id,
                             CS.tmin_response, CS.tmax_response),
        's2': make_one_epoch(raw, trial_table, 's2', event_id_task2,
                             CS.tmin_task2, CS.tmax_task2),
        'r2': make_one_epoch(raw, trial_table, 'r2', CS.response_id,
                             CS.tmin_response, CS.tmax_response),
    }


def save_clean_epochs(epochs, results_dir, task_name, subject, file_stem):
    """Save canonical clean epochs and the legacy alignment log."""
    fname = f'clean_epochs_{task_name}_ICA_{subject}_{file_stem}-epo.fif'
    epochs.save(os.path.join(results_dir, fname), overwrite=True)

    pd.DataFrame({
        'Subject': subject,
        'File': file_stem,
        'Task': task_name,
        'Trial_ID': epochs.metadata['trial_id'],
        'Status': 'OK',
        'trial_key': epochs.metadata['trial_key'],
        'schema': SCHEMA,
    }).to_csv(
        os.path.join(results_dir, f'{subject}_{file_stem}_{task_name}_drop_log.csv'),
        index=False,
    )
    return fname


def plot_common_baseline_erp(epochs, event_id, figures_dir,
                             session_num, task_name):
    """Plot a corrected copy without changing canonical clean data."""
    plot_epochs = apply_analysis_baseline(
        epochs, CS.S1_BASELINE_WINDOW, copy=True
    )
    utils.plot_and_save_joint(
        plot_epochs, event_id, figures_dir, session_num, task_name
    )


def run_autoreject_branch(epochs, figures_dir, session_num,
                          task_name, subject, file_stem, results_dir):
    """Optional secondary output; clean_epochs_* is never replaced."""
    ar_input = apply_analysis_baseline(
        epochs, CS.S1_BASELINE_WINDOW, copy=True
    )
    picks = mne.pick_types(ar_input.info, eeg=True)
    ar_epochs, reject_log = utils.run_autoreject(
        ar_input, picks, figures_dir, session_num, task_name
    )

    base = f'{task_name}_ICA_{subject}_{file_stem}'
    ar_epochs.save(
        os.path.join(results_dir, f'AR_epochs_{base}-epo.fif'),
        overwrite=True,
    )
    reject_log.save(
        os.path.join(results_dir, f'reject_log_{base}.npz'),
        overwrite=True,
    )
