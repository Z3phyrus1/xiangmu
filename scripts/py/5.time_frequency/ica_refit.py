"""Refit historical whole-recording ICA, publishing only waveform-verified models.

This creates a new fit; it never recovers or overwrites an original decomposition.
"""
import json
import numbers
from pathlib import Path
import runpy
import sys
import tempfile

import mne
import numpy as np
import scipy

import tfr_common as tfr

SCHEMA = 'verified-historical-ica-refit-v1'


def _paths(subject, project_root, raw_root, audit_root, settings_path):
    project = Path(project_root).resolve()
    return (project,
        (Path(raw_root) if raw_root is not None else project / 'data/eeg' / subject).resolve(),
        (Path(audit_root) if audit_root is not None else project / 'data/clean_EEG').resolve(),
        (Path(settings_path) if settings_path is not None else project / 'scripts/py/1.preprocessing/common_settings.py').resolve())


def _settings(path):
    source = tfr.fingerprint(path)
    values = runpy.run_path(str(path))  # Explicitly selected, trusted project configuration.
    fmin, fmax = float(values['fmin']), float(values['fmax'])
    filt, args = dict(values['filter_args']), dict(values['ica_args'])
    scientific = {k:v for k,v in filt.items() if k not in ('n_jobs', 'verbose')}
    expected = {k:v for k,v in tfr.FILTER_ARGS.items() if k not in ('n_jobs', 'verbose')}
    if scientific != expected:
        raise ValueError('Filter settings differ from the saved-model TFR reconstruction filter')
    if not np.isfinite([fmin, fmax]).all() or not 0 < fmin < fmax or fmax < 30:
        raise ValueError('Invalid analysis filter settings for 2–30 Hz TFR')
    seed = args.get('random_state')
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
        raise ValueError('ICA settings require a fixed integer random_state')
    args['random_state'] = int(seed)
    if 'noise_cov' in args:
        raise ValueError('ICA noise_cov must be computed from the whole filtered recording')
    # Validate constructor arguments now, without fitting or detecting components.
    mne.preprocessing.ICA(**args)
    tfr.check_unchanged([source])
    return dict(path=str(path), fingerprint=source, fmin=fmin, fmax=fmax,
        filter_args=filt, ica_args=args)


def _manifest(path, refs):
    source = tfr.fingerprint(path)
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('status') != 'complete' or data.get('canonical_clean_status') != 'complete':
        raise ValueError('Need complete canonical preprocessing audit: ' + str(path))
    files = data.get('clean_files', {})
    if any(files.get(lock) != refpath.name for lock,(refpath,_) in refs.items()):
        raise ValueError('Audit clean_files do not match canonical S1/S2 reference names')
    exclude = data.get('ica_exclude')
    if (not isinstance(exclude, list) or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in exclude)
            or len(set(exclude)) != len(exclude)):
        raise ValueError('Audit ica_exclude must contain unique nonnegative integer component IDs')
    if data.get('n_trials') != len(refs['s1'][1]):
        raise ValueError('Audit trial count differs from canonical trial mask')
    tfr.check_unchanged([source])
    return exclude, source


def _validate_references(refs, settings):
    first = refs['s1'][1]
    for lock,(_,ref) in refs.items():
        if ref.ch_names != first.ch_names or ref.get_channel_types() != first.get_channel_types():
            raise ValueError('S1/S2 reference channel order/types disagree')
        if ref.info['bads'] or ref.info['projs']:
            raise ValueError('Unsupported reference bad channels or projectors; inspect historical preprocessing')
        if not ref.info['custom_ref_applied']:
            raise ValueError('Reference does not record the expected applied EEG reference')
        if (not np.isclose(ref.info['highpass'], settings['fmin'], rtol=0, atol=1e-6)
                or not np.isclose(ref.info['lowpass'], settings['fmax'], rtol=0, atol=1e-6)):
            raise ValueError('Analysis filter settings differ from canonical reference')
        if ref.info['sfreq'] != first.info['sfreq']:
            raise ValueError('S1/S2 reference sampling frequencies disagree')
        for key in ('trial_key', 'trial_id', 's1_sample', 's1_code', 's2_sample', 's2_code'):
            if (key not in ref.metadata or key not in first.metadata
                    or not np.array_equal(ref.metadata[key].to_numpy(), first.metadata[key].to_numpy())):
                raise ValueError('S1/S2 trial mask/provenance disagree: ' + key)
        if any(not np.allclose(a['loc'], b['loc'], equal_nan=True, rtol=0, atol=1e-10)
               for a,b in zip(first.info['chs'], ref.info['chs'])):
            raise ValueError('S1/S2 reference montage/channel locations disagree')
        if len(ref) < 1 or not np.isfinite(ref.times).all():
            raise ValueError('Empty or invalid canonical reference')
    return first


def _reader(path, preload):
    reader = mne.io.read_raw_brainvision if path.suffix.lower() == '.vhdr' else mne.io.read_raw_fif
    return reader(path, preload=preload, verbose=False)


def _validate_raw(raw, reference, settings):
    tfr.validate_acquisition_grid(raw.info['sfreq'])
    names = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True, exclude=[])]
    if names != reference.ch_names:
        raise ValueError('Raw/reference EEG channel set or order differs; no channel policy is inferred')
    if raw.info['bads'] or raw.info['projs']:
        raise ValueError('Unsupported raw bad channels or projectors')
    if settings['fmax'] >= raw.info['sfreq']/2.:
        raise ValueError('Analysis filter exceeds raw Nyquist frequency')
    if raw.info['sfreq'] < reference.info['sfreq']:
        raise ValueError('Canonical reference sampling rate exceeds raw acquisition rate')


def _collect(subject, category, project, raw_root, audit_root, settings_path, progress=None):
    sources = []
    records = []
    if progress is not None:
        progress.update(sources=sources, records=records, stage='settings')
    sources.append(tfr.fingerprint(settings_path))
    if progress is not None:
        progress['settings'] = dict(path=str(settings_path), fingerprint=sources[0])
    settings = _settings(settings_path)
    if progress is not None:
        progress.update(settings=settings, stage='reference_catalog')
    # Fingerprint reference FIFs before their metadata or waveforms are read.
    for label in tfr.LOCK_NAMES.values():
        for path in sorted((project / 'data' / ('clean_' + category) / subject).rglob('clean_epochs_' + label + '_ICA_*.fif')):
            print(f'[ICA refit inputs] Fingerprinting reference: {path}', file=sys.stderr, flush=True)
            sources.append(tfr.fingerprint(path))
    catalog = tfr.reference_catalog(project, subject, category)
    for recording, refs in sorted(catalog.items()):
        if progress is not None:
            progress.update(active_recording=recording, stage='validate_reference')
        reference = _validate_references(refs, settings)
        rawpath = tfr.find_source(raw_root, subject, recording, 'raw')
        manifest = audit_root / subject / 'preprocessing_audit' / recording / 'manifest.json'
        if progress is not None:
            progress.update(stage='validate_audit', manifest=str(manifest))
        sources.append(tfr.fingerprint(manifest))
        exclude, _ = _manifest(manifest, refs)
        if any(i >= len(reference.ch_names) for i in exclude):
            raise ValueError('Audit exclusion component ID exceeds EEG channel count')
        print(f'[ICA refit inputs] Fingerprinting raw sources: {rawpath}', file=sys.stderr, flush=True)
        deps = tfr.brainvision_sources(rawpath) if rawpath.suffix.lower() == '.vhdr' else [tfr.fingerprint(rawpath)]
        # Refit provenance uses SHA256 even for large binary payloads, unlike the
        # TFR runner's cheaper size/mtime guard for those payloads.
        sources.extend(tfr.fingerprint(item['path']) for item in deps)
        raw = _reader(rawpath, preload=False)
        try:
            _validate_raw(raw, reference, settings)
            sfreq = float(raw.info['sfreq'])
            for filename in raw.filenames:
                if filename and str(Path(filename).resolve()) not in {s['path'] for s in sources}:
                    sources.append(tfr.fingerprint(filename))
        finally:
            raw.close()
        references = {}
        for lock,(path,ref) in refs.items():
            references[lock] = dict(path=str(path.resolve()), n_trials=len(ref),
                n_channels=len(ref.ch_names), sfreq=float(ref.info['sfreq']))
        records.append(dict(recording=recording, raw=str(rawpath), manifest=str(manifest),
            applied_exclude=exclude, native_sfreq=sfreq, references=references))
    sources = list({s['path']:s for s in sources}.values())
    tfr.check_unchanged(sources)
    report = dict(schema=SCHEMA, status='checked', subject=subject, category=category,
        settings=settings, records=records, sources=sources,
        versions=dict(mne=mne.__version__, numpy=np.__version__, scipy=scipy.__version__),
        refit=True, exclusion_source='complete historical preprocessing audit; no new component detection')
    return report, catalog


def inspect_refit_inputs(subject, category, *, project_root=tfr.PROJECT_ROOT, raw_root=None,
                         audit_root=None, settings_path=None):
    """Read and validate all inputs without fitting or writing any output."""
    tfr._validate_identity(subject, category)
    paths = _paths(subject, project_root, raw_root, audit_root, settings_path)
    return _collect(subject, category, *paths)[0]


def _prepare_raw(path, reference, settings, n_jobs):
    raw = _reader(path, preload=True)
    try:
        _validate_raw(raw, reference, settings)
        montage = reference.get_montage()
        if montage is not None:
            raw.set_montage(montage, on_missing='ignore', verbose=False)
        picks = mne.pick_types(raw.info, eeg=True, exclude='bads')
        filt = dict(settings['filter_args'], n_jobs=n_jobs, verbose=False)
        notch = np.arange(50., 251., 50.)
        notch = notch[notch < raw.info['sfreq']/2.-1.]
        if len(notch):
            raw.notch_filter(notch, picks=picks, **filt)
        raw.filter(settings['fmin'], settings['fmax'], picks=picks, **filt)
        raw.set_eeg_reference('average', projection=False, verbose=False)
        return raw, picks, notch.tolist()
    except BaseException:
        raw.close()
        raise


def _fit_record(record, refs, settings, folder, final_folder, n_jobs):
    record['stage'] = 'filter'
    raw, picks, notch = _prepare_raw(Path(record['raw']), refs['s1'][1], settings, n_jobs)
    cleaned = restored = None
    try:
        print(f"[ICA refit] {record['recording']}: fit start; {len(picks)} EEG channels, "
            f"{raw.n_times} samples, {raw.info['sfreq']:g} Hz", flush=True)
        record['stage'] = 'fit'
        covariance = mne.compute_raw_covariance(raw, picks=picks, reject_by_annotation=True, verbose=False)
        ica = mne.preprocessing.ICA(noise_cov=covariance, **settings['ica_args'])
        ica.fit(raw, picks=picks, reject_by_annotation=True, verbose=False)
        print(f"[ICA refit] {record['recording']}: fit complete; {ica.n_components_} components", flush=True)
        if any(i >= ica.n_components_ for i in record['applied_exclude']):
            raise ValueError('Audit exclusion component ID exceeds fitted ICA component count')
        ica.exclude = list(record['applied_exclude'])
        cleaned = ica.apply(raw.copy(), verbose=False)
        record['stage'] = 'in_memory_verification'
        record['in_memory'] = {lock:tfr.verify_reconstruction(cleaned, ref, lock) for lock,(_,ref) in refs.items()}
        print(f"[ICA refit] {record['recording']}: in-memory S1/S2 verified", flush=True)
        record['stage'] = 'serialization'
        folder.mkdir(parents=True)
        model = folder / (record['recording'] + '-ica.fif')
        decision = dict(refit=True, schema=SCHEMA, analysis_highpass_hz=settings['fmin'],
            analysis_lowpass_hz=settings['fmax'], bad_channels=[], applied_exclude=ica.exclude,
            historical_audit=record['manifest'], settings_sha256=settings['fingerprint']['sha256'],
            n_components=int(ica.n_components_), random_state=settings['ica_args']['random_state'])
        ica.save(model, overwrite=False, verbose=False)
        tfr.atomic_json(folder / 'ica_decisions.json', decision)
        model_sources = [tfr.fingerprint(model), tfr.fingerprint(folder / 'ica_decisions.json')]
        record['stage'] = 'saved_reload_verification'
        restored, pipeline, details, _ = tfr.reconstruct_raw(Path(record['raw']), model, refs['s1'][1])
        record['saved_reload'] = {lock:tfr.verify_reconstruction(restored, ref, lock) for lock,(_,ref) in refs.items()}
        print(f"[ICA refit] {record['recording']}: saved-model S1/S2 verified", flush=True)
        tfr.check_unchanged(model_sources)
        record.update(stage='verified', n_components=int(ica.n_components_), n_iter=int(ica.n_iter_), notch_hz=notch,
            pipeline=pipeline, ica=details, model=str(final_folder / model.name),
            model_fingerprint=dict(model_sources[0], path=str(final_folder / model.name)),
            decisions_fingerprint=dict(model_sources[1], path=str(final_folder / 'ica_decisions.json')))
        return model_sources
    finally:
        for item in (restored, cleaned, raw):
            if item is not None:
                item.close()


def refit_subject(subject, category, *, project_root=tfr.PROJECT_ROOT, raw_root=None,
                  audit_root=None, settings_path=None, output_root=None, n_jobs=1):
    """Refit and verify all recordings, then atomically publish the whole subject.

    Failures raise and leave only failed JSON reports in the ICA discovery root.
    An existing status or subject directory is never replaced; retry in a new root.
    """
    tfr._validate_identity(subject, category)
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int) or n_jobs < 1:
        raise ValueError('n_jobs must be a positive integer')
    paths = _paths(subject, project_root, raw_root, audit_root, settings_path)
    project = paths[0]
    root = (Path(output_root) if output_root is not None else project / 'results/tfr_ica_refit_verified').resolve()
    # Never stage or publish inside any original source tree.
    protected = tuple(p.resolve() for p in (paths[1], paths[2], project / 'data', project / 'scripts', project / 'figures'))
    if any(root == p or root.is_relative_to(p) for p in protected):
        raise ValueError('ICA output root must be outside original data/settings/figures trees')
    root.mkdir(parents=True, exist_ok=True)
    status, report_path = root / (subject + '_status.json'), root / (subject + '_report.json')
    final = root / subject
    if final.exists() or status.exists() or report_path.exists():
        raise FileExistsError('Existing ICA refit attempt; use a new output_root: ' + str(root))
    state = dict(schema=SCHEMA, status='pending', subject=subject, category=category,
        ica_root=str(root), refit=True, records=[], sources=[], stage='preflight',
        requested_paths=dict(project_root=str(project), raw_root=str(paths[1]),
            audit_root=str(paths[2]), settings_path=str(paths[3]), output_root=str(root)))
    # Exclusive status creation also reserves this subject against concurrent runs.
    with status.open('x', encoding='utf-8') as handle:
        handle.write(tfr.json_text(state))
    published = False
    try:
        tfr.atomic_json(report_path, state)
        checked, catalog = _collect(subject, category, *paths, progress=state)
        state.update(checked, status='pending', stage='refit', ica_root=str(root), n_jobs=n_jobs)
        state.pop('manifest', None)
        tfr.atomic_json(status, state)
        tfr.atomic_json(report_path, state)
        # Same filesystem permits one directory rename; candidates are outside
        # root, so find_source(root, ...) cannot discover any failed candidate.
        with tempfile.TemporaryDirectory(prefix='.' + subject + '-ica-refit-', dir=root.parent) as temporary:
            staged = Path(temporary) / subject
            staged.mkdir()
            models = []
            for record in state['records']:
                recording = record['recording']
                state['active_recording'] = recording
                models.extend(_fit_record(record, catalog[recording], state['settings'],
                    staged / recording, final / recording, n_jobs))
                tfr.check_unchanged(state['sources'])
                tfr.atomic_json(report_path, state)
            tfr.check_unchanged(state['sources'] + models)
            state.update(status='verified', stage='verified')
            state.pop('active_recording', None)
            tfr.atomic_json(staged / 'status.json', state)
            tfr.atomic_json(staged / 'report.json', state)
            tfr.check_unchanged(state['sources'] + models)
            if final.exists():
                raise FileExistsError('Subject model directory appeared during fitting: ' + str(final))
            staged.rename(final)
            published = True
        tfr.atomic_json(status, state)
        tfr.atomic_json(report_path, state)
        print(f'[ICA refit] {subject}: published verified models to {final}', flush=True)
        return state
    except BaseException as exc:
        # After the single publication rename the authoritative subject report
        # already says verified; failure updating the convenience copy must not
        # mislabel those verified models as failed candidates.
        if not published:
            state.update(status='failed', reason=type(exc).__name__ + ': ' + str(exc))
            if state.get('active_recording'):
                state['failed_recording'] = state['active_recording']
            tfr.atomic_json(status, state)
            tfr.atomic_json(report_path, state)
        raise
