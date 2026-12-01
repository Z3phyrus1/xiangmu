"""Independent synthetic oracle for the original covariance-whitened ICA path."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import mne
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_refit():
    path = ROOT / 'ica_refit.py'
    assert path.is_file(), 'ICA refit implementation is missing'
    sys.path.insert(0, str(ROOT))
    try:
        spec = importlib.util.spec_from_file_location('test_ica_refit_module', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def make_refit_recording(root, subject='sub1', category='discrete', recording=None, sfreq=100.):
    """Create canonical epochs without importing or calling production refit code."""
    root = Path(root)
    recording = recording or subject + '_sess1'
    settings = root / 'scripts/py/1.preprocessing/common_settings.py'
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text("fmin, fmax = 1., 30.\n"
        "filter_args = dict(filter_length='auto', method='fir', phase='zero', "
        "fir_window='hamming', fir_design='firwin', n_jobs=-1, verbose=False)\n"
        "ica_args = dict(n_components=.99, random_state=12345, method='infomax', max_iter=3000)\n",
        encoding='utf-8')
    names = ['Cz', 'Pz', 'Oz', 'Fp1']
    info = mne.create_info(names, sfreq, 'eeg').set_montage('standard_1020')
    rng = np.random.RandomState(983)
    times = np.arange(round(22 * sfreq)) / sfreq
    signals = np.array([np.sin(2*np.pi*f*times) for f in (6, 10, 18, 24)])
    signals += rng.normal(0, .3, signals.shape)
    mixing = np.array([[1., .2, .4, -.3], [.3, 1., .4, .2], [.1, .2, 1., .6], [.6, -.2, .3, 1.]])
    raw = mne.io.RawArray(mixing @ signals * 1e-5, info, verbose=False)
    s1 = np.rint(np.array([4., 10., 16.])*sfreq).astype(int)
    s2 = s1 + round(1.2*sfreq)
    raw.set_annotations(mne.Annotations(np.r_[s1, s2]/sfreq, np.zeros(6),
        ['Stimulus/S 11']*3 + ['Stimulus/S 22']*3))
    rawfolder = root / 'data/eeg' / subject
    rawfolder.mkdir(parents=True, exist_ok=True)
    rawpath = rawfolder / (recording + '-raw.fif')
    raw.save(rawpath, fmt='double', overwrite=True, verbose=False)
    # Start from the persisted input, exactly as the original preprocessing did.
    filtered = mne.io.read_raw_fif(rawpath, preload=True, verbose=False)
    picks = mne.pick_types(filtered.info, eeg=True, exclude='bads')
    filt = dict(filter_length='auto', method='fir', phase='zero', fir_window='hamming',
        fir_design='firwin', n_jobs=1, verbose=False)
    notch = np.arange(50., 251., 50.)
    notch = notch[notch < sfreq/2.-1.]
    if len(notch):
        filtered.notch_filter(notch, picks=picks, **filt)
    filtered.filter(1., 30., picks=picks, **filt)
    filtered.set_eeg_reference('average', projection=False, verbose=False)
    cov = mne.compute_raw_covariance(filtered, picks=picks, reject_by_annotation=True, verbose=False)
    ica = mne.preprocessing.ICA(noise_cov=cov, n_components=.99, random_state=12345,
        method='infomax', max_iter=3000)
    ica.fit(filtered, picks=picks, reject_by_annotation=True, verbose=False)
    ica.exclude = [0]
    clean = ica.apply(filtered.copy(), verbose=False)
    md = pd.DataFrame(dict(subject=subject, recording=recording, session=1, trial_id=np.arange(3),
        trial_key=[f'{subject}:sess1:{recording}:{i}' for i in range(3)], s1_sample=s1,
        s2_sample=s2, s1_code=11, s2_code=22, s1b_applied=False))
    folder = root / 'data' / ('clean_' + category) / subject
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for lock, label, samples, code, tmin in [('s1', 'task1', s1, 11, -1.2), ('s2', 'task2', s2, 22, -.42)]:
        events = np.c_[samples, np.zeros(3, int), np.full(3, code)]
        epochs = mne.Epochs(clean, events, event_id={label:code}, tmin=tmin, tmax=.3,
            baseline=None, detrend=None, proj=False, metadata=md.assign(lock=lock), preload=True, verbose=False)
        files[lock] = f'clean_epochs_{label}_ICA_{subject}_{recording}-epo.fif'
        epochs.save(folder / files[lock], fmt='double', overwrite=True, verbose=False)
    audit = root / 'data/clean_EEG' / subject / 'preprocessing_audit' / recording
    audit.mkdir(parents=True, exist_ok=True)
    (audit / 'manifest.json').write_text(json.dumps(dict(status='complete', n_trials=3,
        canonical_clean_status='complete', ica_exclude=[0], clean_files=files)), encoding='utf-8')
    raw.close(); filtered.close(); clean.close()
    return recording


class RefitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = tempfile.TemporaryDirectory()
        cls.recording = make_refit_recording(cls.fixture.name)

    @classmethod
    def tearDownClass(cls):
        cls.fixture.cleanup()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'project'
        shutil.copytree(self.fixture.name, self.root)
        self.m = load_refit()
        self.out = self.root / 'results/tfr_ica_refit_verified'
        self.manifest = self.root / 'data/clean_EEG/sub1/preprocessing_audit' / self.recording / 'manifest.json'
        self.settings = self.root / 'scripts/py/1.preprocessing/common_settings.py'

    def run_refit(self, **kwargs):
        return self.m.refit_subject('sub1', 'discrete', project_root=self.root, **kwargs)

    def change_manifest(self, **values):
        data = json.loads(self.manifest.read_text())
        data.update(values)
        self.manifest.write_text(json.dumps(data))

    def assert_failed_without_models(self):
        self.assertEqual(list(self.out.rglob('*-ica.fif')), [])
        status = json.loads((self.out / 'sub1_status.json').read_text())
        self.assertEqual(status['status'], 'failed')
        self.assertIn('reason', status)

    def test_preflight_reports_provenance_without_fitting_or_writing(self):
        with patch.object(mne.preprocessing.ICA, 'fit', side_effect=AssertionError('must not fit')):
            report = self.m.inspect_refit_inputs('sub1', 'discrete', project_root=self.root)
        self.assertEqual(report['status'], 'checked')
        self.assertEqual(report['records'][0]['applied_exclude'], [0])
        self.assertEqual(report['records'][0]['native_sfreq'], 100.)
        self.assertEqual(report['settings']['ica_args']['random_state'], 12345)
        self.assertTrue(all('sha256' in item for item in report['sources']))
        self.assertFalse((self.root / 'results').exists())
        json.dumps(report, allow_nan=False)

    def test_refit_matches_independent_covariance_ica_oracle_and_saved_tfr_reader(self):
        before = {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        report = self.run_refit()
        self.assertEqual(report['status'], 'verified')
        self.assertEqual(report['ica_root'], str(self.out.resolve()))
        model = self.m.tfr.find_source(self.out, 'sub1', self.recording, 'ica')
        decision = json.loads((model.parent / 'ica_decisions.json').read_text())
        self.assertEqual(decision['applied_exclude'], [0])
        self.assertEqual(decision['bad_channels'], [])
        self.assertTrue(decision['refit'])
        saved = mne.preprocessing.read_ica(model, verbose=False)
        self.assertIsNotNone(saved.noise_cov)
        refs = self.m.tfr.reference_catalog(self.root, 'sub1', 'discrete')[self.recording]
        rawpath = self.root / 'data/eeg/sub1' / (self.recording + '-raw.fif')
        raw, _, _, _ = self.m.tfr.reconstruct_raw(rawpath, model, refs['s1'][1])
        try:
            for lock, (_, ref) in refs.items():
                self.m.tfr.verify_reconstruction(raw, ref, lock)
        finally:
            raw.close()
        for phase in ('in_memory', 'saved_reload'):
            self.assertEqual(set(report['records'][0][phase]), {'s1', 's2'})
            for check in report['records'][0][phase].values():
                self.assertEqual(check['rtol'], 5e-5)
                self.assertEqual(check['atol_v'], 1e-10)
        self.assertEqual(json.loads((self.out / 'sub1/status.json').read_text())['status'], 'verified')
        self.assertEqual(json.loads((self.out / 'sub1/report.json').read_text())['status'], 'verified')
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content, str(path))
        json.dumps(report, allow_nan=False)

    def test_tampered_reference_fails_and_publishes_no_model(self):
        path = next((self.root / 'data/clean_discrete/sub1').glob('*task2*.fif'))
        epochs = mne.read_epochs(path, preload=True, verbose=False)
        epochs._data[0, 0] += 1e-5
        epochs.save(path, fmt='double', overwrite=True, verbose=False)
        with self.assertRaisesRegex(ValueError, 'reconstruction'):
            self.run_refit()
        self.assert_failed_without_models()

    def test_incomplete_or_stale_audit_is_rejected_before_fitting(self):
        for changes in ({'status':'pending'}, {'canonical_clean_status':'failed'}, {'clean_files':{'s1':'wrong.fif'}},
                        {'ica_exclude':[True]}, {'ica_exclude':[-1]}, {'ica_exclude':[0, 0]}):
            with self.subTest(changes=changes):
                shutil.copyfile(Path(self.fixture.name) / self.manifest.relative_to(self.root), self.manifest)
                self.change_manifest(**changes)
                with self.assertRaises(ValueError):
                    self.m.inspect_refit_inputs('sub1', 'discrete', project_root=self.root)

    def test_exclusion_index_beyond_fitted_components_leaves_no_model(self):
        self.change_manifest(ica_exclude=[99])
        with self.assertRaisesRegex(ValueError, 'exclude|exclusion|component'):
            self.run_refit()
        self.assert_failed_without_models()

    def test_nonreconstructible_filter_or_missing_random_seed_rejected(self):
        original = self.settings.read_text()
        for replacement in (original.replace('fmax = 1., 30.', 'fmax = 1., 25.'),
                            original.replace("phase='zero'", "phase='minimum'"),
                            original.replace('random_state=12345', 'random_state=None')):
            self.settings.write_text(replacement)
            with self.assertRaises(ValueError):
                self.m.inspect_refit_inputs('sub1', 'discrete', project_root=self.root)

    def test_reference_channel_or_trial_mask_disagreement_is_rejected(self):
        path = next((self.root / 'data/clean_discrete/sub1').glob('*task2*.fif'))
        original = path.read_bytes()
        for change in ('channels', 'mask'):
            path.write_bytes(original)
            epochs = mne.read_epochs(path, preload=True, verbose=False)
            epochs = epochs.copy().drop_channels(['Oz']) if change == 'channels' else epochs[1:]
            epochs.save(path, fmt='double', overwrite=True, verbose=False)
            with self.assertRaisesRegex(ValueError, 'channel|trial|mask'):
                self.m.inspect_refit_inputs('sub1', 'discrete', project_root=self.root)

    def test_changed_input_during_fit_is_rejected_and_source_change_reported(self):
        fit = mne.preprocessing.ICA.fit
        def change_after_fit(ica, *args, **kwargs):
            result = fit(ica, *args, **kwargs)
            self.settings.write_text(self.settings.read_text() + '\n# modified while fitting\n')
            return result
        with patch.object(mne.preprocessing.ICA, 'fit', new=change_after_fit):
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.run_refit()
        self.assert_failed_without_models()

    def test_existing_attempt_refused_and_new_root_is_required(self):
        self.change_manifest(ica_exclude=[99])
        with self.assertRaises(ValueError):
            self.run_refit()
        before = (self.out / 'sub1_status.json').read_bytes()
        with self.assertRaises(FileExistsError):
            self.run_refit()
        self.assertEqual((self.out / 'sub1_status.json').read_bytes(), before)
        self.change_manifest(ica_exclude=[0])
        report = self.run_refit(output_root=self.root / 'results/retry')
        self.assertEqual(report['status'], 'verified')

    def test_later_recording_failure_never_exposes_first_verified_model(self):
        second = make_refit_recording(self.root, recording='sub1_sess2')
        path = next((self.root / 'data/clean_discrete/sub1').glob('*task2*' + second + '*.fif'))
        epochs = mne.read_epochs(path, preload=True, verbose=False)
        epochs._data += 1e-5
        epochs.save(path, fmt='double', overwrite=True, verbose=False)
        with self.assertRaisesRegex(ValueError, 'reconstruction'):
            self.run_refit()
        self.assert_failed_without_models()

    def test_failed_preflight_report_preserves_invalid_settings_and_manifest_sources(self):
        self.change_manifest(ica_exclude=[True])
        with self.assertRaises(ValueError):
            self.run_refit()
        report = json.loads((self.out / 'sub1_report.json').read_text())
        paths = {item['path'] for item in report['sources']}
        self.assertIn(str(self.settings.resolve()), paths)
        self.assertIn(str(self.manifest.resolve()), paths)
        retry = self.root / 'results/invalid_settings'
        self.settings.write_text(self.settings.read_text().replace('random_state=12345', 'random_state=None'))
        with self.assertRaises(ValueError):
            self.run_refit(output_root=retry)
        report = json.loads((retry / 'sub1_report.json').read_text())
        self.assertIn(str(self.settings.resolve()), {item['path'] for item in report['sources']})

    def test_serialized_reconstruction_failure_removes_staged_candidate(self):
        reconstruct = self.m.tfr.reconstruct_raw
        candidates = []
        def perturb_saved_model(*args, **kwargs):
            candidates.append(Path(args[1]))
            self.assertFalse(Path(args[1]).is_relative_to(self.out.resolve()))
            self.assertTrue(Path(args[1]).is_file())
            raw, pipeline, details, dependencies = reconstruct(*args, **kwargs)
            raw._data += 1e-5
            return raw, pipeline, details, dependencies
        with patch.object(self.m.tfr, 'reconstruct_raw', new=perturb_saved_model):
            with self.assertRaisesRegex(ValueError, 'reconstruction'):
                self.run_refit()
        self.assertEqual(len(candidates), 1)
        self.assertFalse(candidates[0].exists())
        self.assert_failed_without_models()

    def test_native_1000_hz_refit_replays_notch_covariance_and_both_locks(self):
        native_root = self.root / 'native1000'
        recording = make_refit_recording(native_root, sfreq=1000.)
        report = self.m.refit_subject('sub1', 'discrete', project_root=native_root)
        self.assertEqual(report['status'], 'verified')
        record = report['records'][0]
        self.assertEqual(record['recording'], recording)
        self.assertEqual(record['native_sfreq'], 1000.)
        self.assertEqual(record['notch_hz'], [50., 100., 150., 200., 250.])
        self.assertEqual(set(record['saved_reload']), {'s1', 's2'})

    def test_physical_data_tree_alias_cannot_be_used_for_output(self):
        external_data = self.root.parent / 'external_data'
        link = self.root / 'data'
        link.rename(external_data)
        try:
            link.symlink_to(external_data, target_is_directory=True)
        except OSError:
            if os.name != 'nt':
                self.skipTest('Directory symlinks unavailable')
            result = subprocess.run(['cmd', '/c', 'mklink', '/J', str(link), str(external_data)],
                capture_output=True, text=True)
            if result.returncode:
                self.skipTest('Directory junction creation unavailable: ' + result.stderr)
        output = external_data / 'would_write_into_original_data'
        with self.assertRaisesRegex(ValueError, 'outside|original|source'):
            self.run_refit(output_root=output)
        self.assertFalse(output.exists())

    def test_default_results_alias_into_data_cannot_receive_output(self):
        link = self.root / 'results'
        target = (self.root / 'data').resolve()
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError:
            if os.name != 'nt':
                self.skipTest('Directory symlinks unavailable')
            result = subprocess.run(['cmd', '/c', 'mklink', '/J', str(link), str(target)],
                capture_output=True, text=True)
            if result.returncode:
                self.skipTest('Directory junction creation unavailable: ' + result.stderr)
        error = None
        try:
            self.run_refit()
        except Exception as exc:
            error = exc
        self.assertIsInstance(error, ValueError)
        self.assertRegex(str(error), 'outside|original|source')
        self.assertFalse((target / 'tfr_ica_refit_verified').exists())


if __name__ == '__main__':
    unittest.main()
