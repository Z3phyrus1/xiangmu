# -*- coding: utf-8 -*-
"""Real-time epochs + trial-matched common S1 baseline (v2).

Run from the original preprocessing directory, e.g.:
    python 2.0.preprocessing_aftersoto.py --subject sub25
    python 2.0.preprocessing_aftersoto.py --all-subjects --max-jobs 4
    python 2.0.preprocessing_aftersoto.py --subject sub25 --project-root D:/xiangmu

Canonical clean_epochs_* files remain ICA-only and baseline-free. S1 baseline
means are embedded in metadata and applied by the updated analysis reader.
No waveform concatenation, independent epoch detrending, or trial truncation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

import mne
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# Prefer the shared files one level up, matching the original ../ settings layout.
SHARED_DIR = HERE.parent if (HERE.parent / 'common_settings.py').is_file() else HERE
sys.path.insert(0, str(SHARED_DIR))
import common_settings as CS
import utils
from eeg_baseline import (SCHEMA, compute_s1_baseline, attach_baseline_metadata,
                          apply_analysis_baseline, save_baseline_bank)

subject = 'sub25'  # Editable default; --subject overrides it.
LOCK_NAMES = {'s1': 'task1', 'r1': 'response1', 's2': 'task2', 'r2': 'response2'}


def brainvision_marker_code(description):
    """Normalize numeric stimulus/response markers without the +1000 offset.

    Only explicit system markers and BAD/EDGE annotations are ignored.
    Unknown comments/markers stop processing instead of changing trial counts.
    """
    text = str(description).strip()
    lower = text.lower()
    if lower.startswith(('new segment', 'bad', 'edge')) or lower == 'syncstatus/sync on':
        return None
    match = re.fullmatch(r'(?:Stimulus/S|Response/R)\s*(\d+)', text, re.IGNORECASE)
    if match is None:
        raise ValueError(f'Unsupported annotation {description!r}. Inspect annotations.csv and explicitly map its role.')
    return int(match.group(1))


def build_trial_table(events, sfreq, event_id_s1, event_id_s2, subject, session,
                      recording, *, idi=.42, tolerance=.05):
    """Validate all six marker positions and timing before assigning trial IDs.

    Offset numeric codes were not specified by the user. They are recorded,
    constrained by their six-event positions and 0.3 s timing. Codes may be reused.
    CS.STIMULUS_OFFSET_CODES can additionally enforce their exact values.
    """
    events = np.asarray(events)
    if events.ndim != 2 or events.shape[1] != 3 or len(events) == 0:
        raise ValueError('Expected a nonempty (n_events, 3) event array.')
    if len(events) % 6:
        raise ValueError(f'{len(events)} task markers cannot form complete six-marker (6) trials. Nothing is truncated.')
    if not np.issubdtype(events.dtype, np.integer):
        raise ValueError('Event samples/codes must be integers.')
    if sfreq <= 0 or tolerance <= 0:
        raise ValueError('sfreq and timing tolerance must be positive.')
    if np.any(np.diff(events[:, 0]) < 0):
        raise ValueError('Marker samples must be in acquisition order.')
    s1_codes = set(event_id_s1.values())
    s2_codes = set(event_id_s2.values())
    response_codes = set(CS.response_id.values())
    allowed_offsets = getattr(CS, 'STIMULUS_OFFSET_CODES', None)
    target_duration = float(getattr(CS, 'EXPECTED_STIMULUS_DURATION', .3))
    rows = []
    for trial_id, block in enumerate(events.reshape(-1, 6, 3)):
        samples, codes = block[:, 0], block[:, 2]
        for pos, allowed, role in [(0, s1_codes, 'S1'), (2, response_codes, 'R1'),
                                   (3, s2_codes, 'S2'), (5, response_codes, 'R2')]:
            if int(codes[pos]) not in allowed:
                raise ValueError(f'Trial {trial_id}: {role} has code {codes[pos]}, expected {sorted(allowed)}. Codes={codes.tolist()}')
        for pos in [1, 4]:
            if allowed_offsets is not None and int(codes[pos]) not in allowed_offsets:
                raise ValueError(f'Trial {trial_id}: unexpected stimulus-offset code {codes[pos]}.')
        intervals = np.diff(samples) / sfreq
        if np.any(intervals < 0):
            raise ValueError(f'Trial {trial_id}: nonchronological markers.')
        s1_duration, s2_duration = intervals[0], intervals[3]
        measured_idi = (samples[3] - samples[2]) / sfreq
        for value, expected, role in [(s1_duration, target_duration, 'S1 duration'),
                                      (s2_duration, target_duration, 'S2 duration'),
                                      (measured_idi, idi, 'IDI')]:
            if abs(value - expected) > tolerance + 1. / sfreq:
                raise ValueError(f'Trial {trial_id}: {role}={value:.6f}s, expected {expected:.3f}s +/- {tolerance:.3f}s. Check markers, not array truncation.')
        row = dict(trial_id=trial_id, trial_key=f'{subject}:sess{int(session)}:{recording}:{trial_id}',
                   subject=subject, session=int(session), recording=str(recording),
                   n_trials=len(events)//6, s1_duration_s=s1_duration, s2_duration_s=s2_duration,
                   idi_s=measured_idi, s1_to_r1_s=(samples[2]-samples[0])/sfreq,
                   s2_to_r2_s=(samples[5]-samples[3])/sfreq)
        for pos, role in enumerate(['s1', 's1off', 'r1', 's2', 's2off', 'r2']):
            row[role+'_sample'] = int(samples[pos])
            row[role+'_code'] = int(codes[pos])
        rows.append(row)
    frame = pd.DataFrame(rows)
    if len(frame) > 1:
        baseline_starts = frame['s1_sample'].to_numpy()[1:] + round(CS.S1_BASELINE_WINDOW[0]*sfreq)
        if np.any(baseline_starts < frame['r2_sample'].to_numpy()[:-1]):
            raise ValueError('An S1 baseline overlaps the previous trial before R2. Check event order/preparation duration.')
    return frame


def make_task_epochs(raw, table, event_id_s1, event_id_s2):
    """Extract each real lock, preserving trial IDs and MNE selections.

    Existing decoders mostly assume a complete behavior-ordered trial list.
    Therefore any boundary/BAD-annotation drop stops this recording. No padding,
    silent truncation, or disabling annotation rejection is used to force a match.
    """
    configs = {
        's1': (CS.tmin_task1, CS.tmax_task1, event_id_s1),
        'r1': (CS.tmin_response, CS.tmax_response, CS.response_id),
        's2': (CS.tmin_task2, CS.tmax_task2, event_id_s2),
        'r2': (CS.tmin_response, CS.tmax_response, CS.response_id),
    }
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    out = {}
    for lock, (tmin, tmax, event_id) in configs.items():
        events = np.column_stack([table[lock+'_sample'].to_numpy(dtype=int),
                                  np.zeros(len(table), dtype=int), table[lock+'_code'].to_numpy(dtype=int)])
        metadata = table.copy()
        metadata['lock'] = lock
        epochs = mne.Epochs(raw, events=events, event_id=event_id, tmin=tmin, tmax=tmax,
                            baseline=None, detrend=None, picks=picks, preload=True,
                            proj=False, reject_by_annotation=True, metadata=metadata,
                            on_missing='ignore', event_repeated='error', verbose=False)
        if not np.array_equal(epochs.selection, np.arange(len(table))):
            dropped = {int(idx): list(reason) for idx, reason in enumerate(epochs.drop_log) if reason}
            raise RuntimeError(f'{lock}: clean trials were dropped: {dropped}. Complete behavior-ordered trials are required by legacy readers. No FIFs have been saved for this recording.')
        out[lock] = epochs
    return out


def clean_recording_raw(raw, subject, recording, figures_dir, *, make_plots=True):
    """Fit one ICA to the recording, apply once, then use this Raw for ALL locks."""
    raw = raw.copy().load_data()
    raw.set_montage('standard_1020')
    configured_bads = set(CS.MANUAL_BADS.get(subject, [])) | set(CS.MANUAL_BADS.get(recording, []))
    missing_bads = configured_bads - set(raw.ch_names)
    if missing_bads:
        raise ValueError(f'Configured bad channels not found: {sorted(missing_bads)}')
    raw.info['bads'] = sorted(set(raw.info['bads']) | configured_bads)
    eeg_all = mne.pick_types(raw.info, eeg=True, exclude=[])
    filter_args = dict(CS.filter_args)
    nyquist = raw.info['sfreq'] / 2.
    # Preserve the original notch choices except impossible Nyquist-edge notches.
    notch_freqs = np.arange(50., 251., 50.)
    notch_freqs = notch_freqs[notch_freqs < nyquist - 1.]
    if len(notch_freqs):
        raw.notch_filter(notch_freqs, picks=eeg_all, **filter_args)
    raw.filter(CS.fmin, CS.fmax, picks=eeg_all, **filter_args)
    # Exclude persistent bad channels from reference and ICA. Apply, do not leave
    # different projectors pending on different epoch objects.
    raw.set_eeg_reference('average', projection=False, verbose=False)
    fit_raw = raw
    fit_min = max(float(CS.fmin or 0.), float(CS.ICA_FIT_MIN_HZ))
    if CS.fmin is None or float(CS.fmin) < fit_min:
        fit_raw = raw.copy().filter(fit_min, None, picks=eeg_all, **filter_args)
    good_eeg = mne.pick_types(fit_raw.info, eeg=True, exclude='bads')
    if len(good_eeg) < 3:
        raise ValueError('Need at least three usable EEG channels for this ICA workflow.')
    cov = mne.compute_raw_covariance(fit_raw, picks=good_eeg, reject_by_annotation=True, verbose=False)
    ica = mne.preprocessing.ICA(noise_cov=cov, **dict(CS.ica_args))
    ica.fit(fit_raw, picks=good_eeg, decim=CS.ICA_DECIM, reject_by_annotation=True)
    eog_channels = [name for name in CS.ICA_EOG_CHANNELS if name in fit_raw.ch_names and name not in fit_raw.info['bads']]
    if not eog_channels:
        raise ValueError('No configured EOG proxy channels found. Set ICA_EOG_CHANNELS explicitly; EOG rejection was not silently skipped.')
    eog_idx, eog_scores = ica.find_bads_eog(fit_raw, ch_name=eog_channels,
                                         threshold=CS.ICA_EOG_THRESHOLD, measure='correlation')
    # Detector settings retained from the supplied utils.py. Review the saved
    # diagnostics, particularly because analysis data are low-pass filtered at 30 Hz.
    muscle_idx, muscle_scores = ica.find_bads_muscle(fit_raw, threshold=CS.ICA_MUSCLE_THRESHOLD)
    automatic = sorted(set(map(int, eog_idx + muscle_idx)))
    manual_key = recording if recording in CS.MANUAL_ICA_EXCLUDE else subject
    chosen = CS.MANUAL_ICA_EXCLUDE.get(manual_key, automatic)
    ica.exclude = sorted(set(int(idx) for idx in chosen))
    if any(idx < 0 or idx >= ica.n_components_ for idx in ica.exclude):
        raise ValueError(f'ICA exclusion index outside 0..{ica.n_components_-1}.')
    if len(ica.exclude) >= ica.n_components_:
        raise ValueError('All ICA components would be excluded. Review ICA diagnostics/thresholds.')
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    diagnostic = {
        'schema': SCHEMA, 'fit_highpass_hz': fit_min, 'analysis_highpass_hz': CS.fmin,
        'analysis_lowpass_hz': CS.fmax, 'n_components': int(ica.n_components_),
        'bad_channels': list(raw.info['bads']), 'eog_candidates': list(map(int, eog_idx)),
        'muscle_candidates': list(map(int, muscle_idx)), 'automatic_exclude': automatic,
        'applied_exclude': ica.exclude, 'manual_override': manual_key in CS.MANUAL_ICA_EXCLUDE,
        'eog_scores': np.asarray(eog_scores).tolist(), 'muscle_scores': np.asarray(muscle_scores).tolist(),
    }
    (figures_dir/'ica_decisions.json').write_text(json.dumps(diagnostic, indent=2), encoding='utf-8')
    ica.save(figures_dir/f'{recording}-ica.fif', overwrite=True)
    if make_plots:
        import matplotlib.pyplot as plt
        figs = ica.plot_components(show=False)
        figs = figs if isinstance(figs, list) else [figs]
        for idx, fig in enumerate(figs):
            fig.savefig(figures_dir/f'{recording}_components_{idx}.png', dpi=150)
            plt.close(fig)
        if ica.exclude:
            figs = ica.plot_properties(fit_raw, picks=ica.exclude, show=False)
            for idx, fig in zip(ica.exclude, figs):
                fig.savefig(figures_dir/f'{recording}_excluded_{idx}.png', dpi=150)
                plt.close(fig)
    cleaned = ica.apply(raw)  # raw was already copied on entry; avoid another full-recording copy.
    if cleaned.info['bads']:
        cleaned.interpolate_bads(reset_bads=True)
        cleaned.set_eeg_reference('average', projection=False, verbose=False)
    return cleaned, diagnostic


def save_erp_preview(epochs, path):
    """Plot a common-S1-corrected COPY, never change canonical clean data."""
    import matplotlib.pyplot as plt
    corrected = apply_analysis_baseline(epochs, CS.S1_BASELINE_WINDOW, copy=True)
    fig = corrected.average().plot(spatial_colors=True, show=False)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def process_recording(raw_file, subject, output_dir, figures_dir, *, overwrite=False,
                       run_autoreject=True, make_plots=True):
    raw_file = Path(raw_file)
    stem = raw_file.stem.replace('-raw', '')
    session = utils.get_session_number(raw_file.name)
    if session is None:
        raise ValueError(f'Cannot identify sess<number> in {raw_file.name}; this file was not skipped.')
    output_dir, figures_dir = Path(output_dir), Path(figures_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    audit_dir = output_dir/'preprocessing_audit'/stem
    audit_dir.mkdir(parents=True, exist_ok=True)
    names = {lock: f'clean_epochs_{name}_ICA_{subject}_{stem}-epo.fif' for lock, name in LOCK_NAMES.items()}
    existing = [str(output_dir/name) for name in names.values() if (output_dir/name).exists()]
    if existing and not overwrite:
        raise FileExistsError('Output already exists. Back up the old subject directory first; use --overwrite only deliberately.\n' + '\n'.join(existing))
    status = {'schema': SCHEMA, 'subject': subject, 'recording': stem, 'session': session,
              'source': str(raw_file.resolve()), 'status': 'started',
              'started_utc': datetime.now(timezone.utc).isoformat(), 'mne_version': mne.__version__,
              'numpy_version': np.__version__, 'clean_baseline_applied': False,
              'baseline_source': 'S1 preparation', 'baseline_window_s': list(CS.S1_BASELINE_WINDOW),
              'detrend': None, 'ica_scope': 'one per recording/session'}
    manifest_path = audit_dir/'manifest.json'
    manifest_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
    try:
        raw = mne.io.read_raw_brainvision(raw_file, preload=True)
        pd.DataFrame({'onset_s': raw.annotations.onset, 'duration_s': raw.annotations.duration,
                      'description': raw.annotations.description}).to_csv(audit_dir/'annotations.csv', index=False)
        events, mapping = mne.events_from_annotations(raw, event_id=brainvision_marker_code)
        pd.DataFrame(events, columns=['sample', 'previous', 'normalized_code']).to_csv(audit_dir/'events.csv', index=False)
        (audit_dir/'marker_mapping.json').write_text(json.dumps(mapping, indent=2), encoding='utf-8')
        task_ids = utils.determine_event_id(subject, session)
        table = build_trial_table(events, float(raw.info['sfreq']), task_ids['task1'], task_ids['task2'],
                                  subject, session, stem, idi=CS.EXPECTED_IDI,
                                  tolerance=CS.MARKER_TIMING_TOLERANCE)
        table.to_csv(audit_dir/'trial_table.csv', index=False)
        for col in ['s1_duration_s', 's2_duration_s', 'idi_s', 's1_to_r1_s', 's2_to_r2_s']:
            status[col] = {'min': float(table[col].min()), 'median': float(table[col].median()), 'max': float(table[col].max())}
        if abs(float(table.idi_s.median()) - CS.EXPECTED_IDI) > 1.5/raw.info['sfreq']:
            print(f'[TIMING] Measured median IDI={table.idi_s.median():.6f}s; configured nominal={CS.EXPECTED_IDI:.6f}s. Times have NOT been shifted.')
        # Validate boundary/annotation coverage BEFORE an expensive ICA fit.
        del_epochs = make_task_epochs(raw, table, task_ids['task1'], task_ids['task2'])
        del del_epochs
        cleaned_raw, ica_diagnostic = clean_recording_raw(raw, subject, stem, figures_dir/stem, make_plots=make_plots)
        del raw
        epochs_by_lock = make_task_epochs(cleaned_raw, table, task_ids['task1'], task_ids['task2'])
        del cleaned_raw
        bank = compute_s1_baseline(epochs_by_lock['s1'], CS.S1_BASELINE_WINDOW)
        tagged = {lock: attach_baseline_metadata(ep, bank, copy=False) for lock, ep in epochs_by_lock.items()}
        status['n_trials'] = len(table)
        status['ica_exclude'] = ica_diagnostic['applied_exclude']
        status['clean_files'] = names
        status['autoreject_enabled'] = bool(run_autoreject)
        # Stage all FOUR canonical clean files before replacing any final file.
        with tempfile.TemporaryDirectory(prefix='.staging_s1baseline_', dir=output_dir) as temporary:
            staging = Path(temporary)
            for lock, ep in tagged.items():
                ep.save(staging/names[lock], fmt='single', overwrite=True, verbose=False)
            for path in staging.iterdir():
                os.replace(path, output_dir/path.name)
        save_baseline_bank(audit_dir/'s1_baseline_mean.npz', bank)
        # Retain the original log names/columns used by the legacy 1.1 reader.
        # These statuses describe canonical ICA-only clean data, not AR removal.
        for lock, ep in tagged.items():
            pd.DataFrame({'Subject': subject, 'File': stem, 'Task': LOCK_NAMES[lock],
                          'Trial_ID': ep.metadata.trial_id.to_numpy(), 'Status': 'OK',
                          'trial_key': ep.metadata.trial_key.to_numpy(), 'schema': SCHEMA}).to_csv(
                              output_dir/f'{subject}_{stem}_{LOCK_NAMES[lock]}_drop_log.csv', index=False)
        status['canonical_clean_status'] = 'complete'
        manifest_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
        if make_plots:
            for lock, ep in tagged.items():
                save_erp_preview(ep, figures_dir/stem/f'{LOCK_NAMES[lock]}_common_S1_ERP.png')
        if run_autoreject:
            # AR is a SECONDARY branch, never the decoder's clean_epochs input.
            # Apply common baseline first; subsequent spatial interpolation then
            # transforms signal and reference consistently. AR FIFs are labeled
            # already corrected and must not be used as a baseline=None source.
            status['ar_note'] = 'AR files: S1 mean subtracted BEFORE interpolation; canonical clean files remain uncorrected.'
            for lock, ep in tagged.items():
                corrected = apply_analysis_baseline(ep, CS.S1_BASELINE_WINDOW, copy=True)
                ar_ep, reject_log = utils.run_autoreject(corrected, mne.pick_types(corrected.info, eeg=True),
                                                         str(figures_dir/stem), session, LOCK_NAMES[lock])
                ar_ep.metadata['s1b_ar_interpolated'] = True
                base = f'{LOCK_NAMES[lock]}_ICA_{subject}_{stem}'
                ar_ep.save(output_dir/f'AR_epochs_{base}-epo.fif', overwrite=True)
                reject_log.save(output_dir/f'reject_log_{base}.npz', overwrite=True)
                pd.DataFrame({'trial_key': ep.metadata.trial_key, 'trial_id': ep.metadata.trial_id,
                              'dropped_by_AR': reject_log.bad_epochs}).to_csv(audit_dir/f'{lock}_AR_drop_log.csv', index=False)
                status[f'{lock}_AR_kept'] = len(ar_ep)
        status['status'] = 'complete'
        status['finished_utc'] = datetime.now(timezone.utc).isoformat()
        print(f'[DONE] {subject} {stem}: {len(table)} trials; one ICA; real time axes; S1 means stored.')
        return status
    except Exception as exc:
        status['status'] = 'failed'
        status['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest_path.write_text(json.dumps(status, indent=2), encoding='utf-8')


def discover_subjects(project_root):
    """Return numeric-sorted sub* directories under data/eeg."""
    root = Path(project_root).expanduser().resolve()
    eeg_root = root/'data'/'eeg'
    if not eeg_root.is_dir():
        raise FileNotFoundError(f'EEG root does not exist: {eeg_root}')
    subjects = [
        path.name for path in eeg_root.iterdir()
        if path.is_dir() and re.fullmatch(r'sub\d+', path.name)
    ]
    subjects.sort(key=lambda name: (int(re.search(r'\d+', name).group()), name))
    if not subjects:
        raise FileNotFoundError(f'No sub<number> directories under {eeg_root}')
    return subjects


def limit_inner_parallelism():
    """Prevent nested joblib parallelism inside outer subject parallelism."""
    CS.filter_args = dict(CS.filter_args)
    CS.filter_args['n_jobs'] = 1
    CS.autoreject_args = dict(CS.autoreject_args)
    CS.autoreject_args['n_jobs'] = 1


def process_subject(subject_name, args):
    """Run all recordings/sessions for one subject."""
    if not re.fullmatch(r'sub\d+', subject_name):
        raise ValueError('--subject must be sub<number>.')
    run_ar = bool(CS.RUN_AUTOREJECT and not args.no_autoreject)
    if run_ar:
        try:
            import autoreject  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                'AutoReject is not installed. Install it in the existing environment '
                'or use --no-autoreject for ICA-only clean files.'
            ) from exc
    root = Path(args.project_root).expanduser().resolve()
    input_dir = root/'data'/'eeg'/subject_name
    output_dir = root/'data'/'clean_EEG'/subject_name
    figures_dir = root/'figures'/'preprocessing_dual'/subject_name
    files = sorted(input_dir.rglob('*.vhdr'))
    if not files:
        raise FileNotFoundError(f'No .vhdr files under {input_dir}')
    session_files = {}
    for path in files:
        session = utils.get_session_number(path.name)
        if session is None:
            raise ValueError(f'Cannot identify a session from {path.name}')
        if session in session_files:
            raise ValueError(
                f'Multiple BrainVision files for session {session}: '
                f'{session_files[session]}, {path}. Existing decoders require one file '
                'per session; do not guess how to merge them.'
            )
        session_files[session] = path
    print(f'[SETTINGS] {Path(CS.__file__).resolve()}')
    print(f'[INPUT] {input_dir}\n[OUTPUT] {output_dir}\n[SCHEMA] {SCHEMA}')
    statuses = []
    for session in sorted(session_files):
        statuses.append(process_recording(
            session_files[session], subject_name, output_dir, figures_dir,
            overwrite=args.overwrite, run_autoreject=run_ar,
            make_plots=bool(CS.MAKE_PREPROCESSING_PLOTS and not args.no_plots),
        ))
    return statuses


def run_subject_subprocess(subject_name, args, log_dir):
    """Run one subject in an isolated Python process and capture its log."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir/f'{subject_name}.log'
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        '--subject', subject_name,
        '--project-root', str(Path(args.project_root).expanduser().resolve()),
        '--parallel-worker',
    ]
    if args.overwrite:
        command.append('--overwrite')
    if args.no_autoreject:
        command.append('--no-autoreject')
    if args.no_plots:
        command.append('--no-plots')

    env = os.environ.copy()
    # The outer level is already parallel by subject. Keep BLAS/OpenMP workers
    # single-threaded so four subjects do not each claim the whole server.
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[name] = '1'

    with log_path.open('w', encoding='utf-8', buffering=1) as log:
        log.write('[COMMAND] ' + ' '.join(command) + '\n')
        log.flush()
        completed = subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            check=False,
        )
    return {
        'subject': subject_name,
        'returncode': int(completed.returncode),
        'log': str(log_path),
    }


def run_all_subjects(args):
    """Run every discovered subject concurrently, without fail-fast behavior."""
    if int(args.max_jobs) < 1:
        raise ValueError('--max-jobs must be >= 1.')
    root = Path(args.project_root).expanduser().resolve()
    subjects = discover_subjects(root)
    max_jobs = min(int(args.max_jobs), len(subjects))
    log_dir = root/'logs'/'preprocessing_dual_parallel'
    log_dir.mkdir(parents=True, exist_ok=True)

    print(f'[ALL SUBJECTS] found {len(subjects)}: {", ".join(subjects)}')
    print(f'[PARALLEL] max_jobs={max_jobs}')
    print(f'[LOGS] {log_dir}')

    by_subject = {}
    with ThreadPoolExecutor(max_workers=max_jobs) as executor:
        futures = {
            executor.submit(run_subject_subprocess, sub, args, log_dir): sub
            for sub in subjects
        }
        for future in as_completed(futures):
            sub = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {
                    'subject': sub,
                    'returncode': -1,
                    'log': str(log_dir/f'{sub}.log'),
                    'launcher_error': f'{type(exc).__name__}: {exc}',
                }
            by_subject[sub] = result
            if result['returncode'] == 0:
                print(f'[OK]   {sub}')
            else:
                print(f'[FAIL] {sub} (code={result["returncode"]}) log={result["log"]}')

    results = [by_subject[sub] for sub in subjects]
    n_ok = sum(item['returncode'] == 0 for item in results)
    n_fail = len(results) - n_ok
    summary = {
        'schema': SCHEMA,
        'started_from': str(Path(__file__).resolve()),
        'project_root': str(root),
        'max_jobs': max_jobs,
        'n_subjects': len(results),
        'n_success': n_ok,
        'n_failed': n_fail,
        'results': results,
        'finished_utc': datetime.now(timezone.utc).isoformat(),
    }
    summary_path = log_dir/'summary.json'
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'[SUMMARY] success={n_ok} failed={n_fail} total={len(results)}')
    print(f'[SUMMARY FILE] {summary_path}')
    return results


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    target = parser.add_mutually_exclusive_group()
    target.add_argument('--subject', default=None)
    target.add_argument('--all-subjects', action='store_true',
                        help='Scan data/eeg/sub* and preprocess subjects concurrently.')
    parser.add_argument('--max-jobs', type=int, default=int(os.environ.get('MAX_JOBS', '4')),
                        help='Concurrent subjects for --all-subjects (default: MAX_JOBS env or 4).')
    parser.add_argument('--project-root', default=str(Path(CS.PROJECT_ROOT).resolve()))
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--no-autoreject', action='store_true', help='Skip secondary AR files; canonical clean files are unchanged.')
    parser.add_argument('--no-plots', action='store_true')
    parser.add_argument('--parallel-worker', action='store_true', help=argparse.SUPPRESS)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.all_subjects:
        results = run_all_subjects(args)
        if any(item['returncode'] != 0 for item in results):
            raise SystemExit(1)
        return 0

    subject_name = args.subject or subject
    if args.parallel_worker:
        limit_inner_parallelism()
    process_subject(subject_name, args)
    return 0


if __name__ == '__main__':
    main()
