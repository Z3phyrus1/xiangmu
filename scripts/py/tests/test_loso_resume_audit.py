"""Audit frozen LOSO fixtures without importing MNE or fitting any model."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


BASE = Path(__file__).resolve().parents[1]
MODULE = BASE / 'loso_resume_audit.py'


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def text_file(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as handle:
        handle.write(text)


class LosoResumeAuditTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(MODULE.is_file(), 'resume audit module is not implemented')
        spec = importlib.util.spec_from_file_location('resume_audit_fixture', MODULE)
        self.audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.audit)
        self.temp = tempfile.TemporaryDirectory(prefix='loso audit ')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.run = self.root / 'scripts/py/dot_line_loso_run_original'
        self.settings = dict(n_jobs=4, random_state=12345, c_value=1.0, max_iter=3000)
        self.resources = dict(cpus=4, mem_gb=32, wall_time='100:00:00', account='ChenQi_13')
        self.subjects = ['sub1', 'sub2']
        self.locks = ['s1', 's2']
        self.directions = ['dot_to_line', 'line_to_dot']
        prepare, folds = [], []
        for category in ('discrete', 'nondiscrete'):
            folder = self.root / 'scripts/py' / ('bash_dot_line_loso_run1_' + category)
            files = {
                'common_settings.py': "PREPROCESSING_SCHEMA='s1-common-mean-v2'\nCONFIDENCE_LABEL_SCHEMA='confidence-high-ge-w1-v2'\n"
                    "S1_BASELINE_WINDOW=(-1.2,0.)\nbaseline_response=S1_BASELINE_WINDOW\nbaseline_task2=S1_BASELINE_WINDOW\n"
                    "LOCK_CONFIGS={'s1':{'baseline':baseline_response,'crop':(-.5,.3),'resample_hz':100},"
                    "'s2':{'baseline':baseline_task2,'crop':(-.42,.3),'resample_hz':100}}\n",
                'utils.py': '# frozen utilities\n',
                'eeg_baseline.py': "SCHEMA='s1-common-mean-v2'\n",
            }
            own_prepare, own_folds = [], []
            for lock in self.locks:
                name = 'prepare_{}_w1_{}'.format(lock, category)
                shell = 'proc_' + name + '.sh'
                own_prepare.append(shell)
                prepare.append(str(folder / shell))
                files[shell] = '#!/bin/bash -l\n# frozen prepare\n'
                files[name + '.py'] = self.frozen_python(category, lock, 'prepare', self.subjects[0], self.directions[0])
                for subject in self.subjects:
                    for direction in self.directions:
                        name = '{}_{}_w1_{}_{}'.format(subject, lock, direction, category)
                        shell = 'proc_' + name + '.sh'
                        own_folds.append(shell)
                        folds.append(str(folder / shell))
                        files[shell] = '#!/bin/bash -l\n# frozen fold\n'
                        files['decode_' + name + '.py'] = self.frozen_python(category, lock, 'fold', subject, direction)
            for name, content in files.items():
                text_file(folder / name, content)
            manifest = dict(schema='dot-line-loso-jobs-v1', category=category, subjects=self.subjects,
                            locks=self.locks, targets=['w1'], directions=self.directions,
                            settings=self.settings, resources=self.resources,
                            artifact_sha256={name: hashlib.sha256(content.encode()).hexdigest() for name, content in files.items()})
            text_file(folder / 'subjects.json', canonical(manifest))
            text_file(folder / 'prepare_jobs.txt', '\n'.join(own_prepare) + '\n')
            text_file(folder / 'jobs.txt', '\n'.join(own_folds) + '\n')
        text_file(self.run / 'prepare_tasks.txt', '\n'.join(prepare) + '\n')
        text_file(self.run / 'fold_tasks.txt', '\n'.join(folds) + '\n')
        text_file(self.run / 'resources.txt', '4\n32\n100:00:00\nChenQi_13\n')
        self.bundles = self.audit.load_bundles(self.root, self.run)
        self.bundle = self.bundles['discrete']

    def frozen_python(self, category, lock, analysis, subject, direction):
        values = dict(CATEGORY=category, load_data=lock, decode_type='w1', analysis=analysis,
                      subjects=self.subjects, sub=subject, direction=direction,
                      n_jobs=1 if analysis == 'prepare' else self.settings['n_jobs'],
                      random_state=self.settings['random_state'], c_value=self.settings['c_value'], max_iter=self.settings['max_iter'])
        return "PROJECT_ROOT=Path({!r})\n".format(str(self.root)) + ''.join('{}={!r}\n'.format(k, v) for k, v in values.items())

    def cohort(self, single_class=False):
        category, lock = 'discrete', 's1'
        path = self.audit.cohort_path(self.root, category, lock)
        self.times = np.arange(-.5, .3, .01)
        self.channels = np.array(['Cz', 'Pz'])
        self.preprocessing = dict(preprocessing_schema='s1-common-mean-v2', baseline=[-1.2, 0.0],
                                  crop=[-.5, .3], resample_hz=100, label_rule='abs1 >= subject_w1',
                                  label_schema='confidence-high-ge-w1-v2')
        model = dict(penalty='l1', solver='liblinear', class_weight='balanced', scaler='StandardScaler',
                     random_state=12345, c_value=1.0, max_iter=3000,
                     training='all_other_subject_source_trials', train_fraction=1.0)
        manifest = dict(schema='dot-line-loso-cohort-v1', category=category, lock=lock, load_data=lock,
                        decode_type='w1', subjects=self.subjects, times=self.times.tolist(),
                        ch_names=self.channels.tolist(), preprocessing=self.preprocessing, model_config=model, subject_files={})
        self.records = {}
        for index, subject in enumerate(self.subjects):
            labels = np.array([0, 1, 0, 1])
            if single_class and subject == 'sub1':
                labels[2:] = 0
            fingerprint = str(index + 1) * 64
            record = dict(schema='dot-line-loso-input-v1', category=category, subject=subject, lock=lock,
                          decode_type='w1', preprocessing_json=canonical(self.preprocessing), input_fingerprint=fingerprint,
                          X=np.zeros((4, 2, len(self.times))), y=labels,
                          domains=np.array(['dot', 'dot', 'line', 'line']),
                          sessions=np.array(['sess1'] * 4), trial_keys=np.array([subject + ':t' + str(i) for i in range(4)]),
                          times=self.times, ch_names=self.channels, abs1=labels.astype(float), w1=.5)
            filename = subject + '_' + fingerprint + '.npz'
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path.parent / filename, **record)
            manifest['subject_files'][subject] = dict(file=filename, input_fingerprint=fingerprint,
                sha256=self.audit.sha256(path.parent / filename))
            self.records[subject] = record
        manifest['cohort_id'] = hashlib.sha256(canonical(manifest).encode()).hexdigest()
        text_file(path, canonical(manifest))
        return self.audit.audit_cohort(self.root, self.bundle, lock)

    def fold(self, cohort, status='done'):
        path = self.root / 'results/decoding_dot_line_loso_discrete/sub1/sub1_s1_w1_dot_to_line_sliding_loso_scores_discrete.npz'
        status_path = path.with_name(path.stem.replace('_scores_', '_status_') + '.json')
        target, train = self.records['sub1'], self.records['sub2']
        target_indices, train_indices = np.array([2, 3]), np.array([0, 1])
        reason = 'target: single-class label' if status == 'skipped' else ''
        margins = np.tile(np.array([[-1.], [1.]]), (1, len(self.times)))
        score = np.ones(len(self.times))
        if status == 'skipped':
            margins[:] = np.nan
            score[:] = np.nan
        identity = dict(schema='dot-line-loso-fold-v1', category='discrete', sub='sub1', load_data='s1',
                        decode_type='w1', direction='dot_to_line', cohort_id=cohort['cohort_id'])
        saved = dict(identity, schema_version='dot-line-loso-fold-v1', analysis_kind='dot_line_loso_decoding',
                     lock='s1', decode_method='sliding', cohort_file=str(self.audit.cohort_path(self.root, 'discrete', 's1').resolve()),
                     cohort_subjects=np.array(self.subjects), model_config_json=canonical(cohort['model_config']),
                     preprocessing_json=canonical(cohort['preprocessing']),
                     input_sha256_json=canonical({s: cohort['subject_files'][s]['sha256'] for s in self.subjects}),
                     status=status, reason=reason, times=self.times, ch_names=self.channels,
                     target_y=target['y'][target_indices], target_indices=target_indices,
                     target_sessions=target['sessions'][target_indices], target_trial_keys=target['trial_keys'][target_indices],
                     train_subjects=np.array(['sub2']), train_indices=train_indices, train_y=train['y'][train_indices],
                     train_trial_keys=train['trial_keys'][train_indices], train_trial_subjects=np.array(['sub2', 'sub2']),
                     target_decision=margins, scores_test_mean=score)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **saved)
        text_file(status_path, canonical(dict(identity, status=status, reason=reason)))
        return path, status_path, saved

    def test_bundles_validate_frozen_queues_and_artifact_mutation(self):
        self.assertEqual(set(self.bundles), {'discrete', 'nondiscrete'})
        self.assertEqual(self.bundle['subjects'], self.subjects)
        text_file(self.bundle['folder'] / 'utils.py', '# edited frozen file\n')
        with self.assertRaisesRegex(self.audit.ResumeConflict, 'hash|SHA|changed'):
            self.audit.load_bundles(self.root, self.run)

    def test_reordered_or_incomplete_original_task_list_is_refused(self):
        path = self.run / 'fold_tasks.txt'
        lines = path.read_text().splitlines()
        text_file(path, '\n'.join(reversed(lines)) + '\n')
        with self.assertRaises(self.audit.ResumeConflict):
            self.audit.load_bundles(self.root, self.run)

    def test_discrete_only_original_run_is_accepted(self):
        for filename in ('prepare_tasks.txt', 'fold_tasks.txt'):
            path = self.run / filename
            selected = [line for line in path.read_text().splitlines() if 'nondiscrete' not in line]
            text_file(path, '\n'.join(selected) + '\n')
        self.assertEqual(set(self.audit.load_bundles(self.root, self.run)), {'discrete'})

    def test_valid_done_preserved_and_saved_auc_recomputed(self):
        cohort = self.cohort()
        path, _, saved = self.fold(cohort)
        self.assertEqual(self.audit.audit_fold(self.root, self.bundle, 's1', 'sub1', 'dot_to_line', cohort), 'done')
        saved['scores_test_mean'][:] = .5
        np.savez_compressed(path, **saved)
        with self.assertRaisesRegex(self.audit.ResumeConflict, 'AUC|score'):
            self.audit.audit_fold(self.root, self.bundle, 's1', 'sub1', 'dot_to_line', cohort)

    def test_legitimate_single_class_skip_preserved(self):
        cohort = self.cohort(single_class=True)
        self.fold(cohort, status='skipped')
        self.assertEqual(self.audit.audit_fold(self.root, self.bundle, 's1', 'sub1', 'dot_to_line', cohort), 'skipped')

    def test_failed_and_running_retry_even_with_old_npz(self):
        cohort = self.cohort()
        _, state_path, _ = self.fold(cohort)
        state = json.loads(state_path.read_text())
        for status in ('failed', 'running', 'pending'):
            state['status'] = status
            text_file(state_path, canonical(state))
            self.assertEqual(self.audit.audit_fold(self.root, self.bundle, 's1', 'sub1', 'dot_to_line', cohort), 'retry')

    def test_done_with_missing_or_wrong_cohort_npz_is_conflict(self):
        cohort = self.cohort()
        path, _, saved = self.fold(cohort)
        path.unlink()
        with self.assertRaises(self.audit.ResumeConflict):
            self.audit.audit_fold(self.root, self.bundle, 's1', 'sub1', 'dot_to_line', cohort)
        saved['cohort_id'] = 'f' * 64
        np.savez_compressed(path, **saved)
        with self.assertRaisesRegex(self.audit.ResumeConflict, 'cohort|metadata'):
            self.audit.audit_fold(self.root, self.bundle, 's1', 'sub1', 'dot_to_line', cohort)

    def test_missing_cohort_protects_success_but_unfinished_can_retry(self):
        self.assertIsNone(self.audit.audit_cohort(self.root, self.bundle, 's1'))
        self.assertEqual(self.audit.audit_fold(self.root, self.bundle, 's1', 'sub1', 'dot_to_line', None), 'retry')
        cohort = self.cohort()
        self.fold(cohort)
        self.audit.cohort_path(self.root, 'discrete', 's1').unlink()
        with self.assertRaisesRegex(self.audit.ResumeConflict, 'completed|success|done|cohort'):
            self.audit.audit_cohort(self.root, self.bundle, 's1')
        with self.assertRaises(self.audit.ResumeConflict):
            self.audit.audit_fold(self.root, self.bundle, 's1', 'sub1', 'dot_to_line', None)

    def test_corrupt_cohort_id_or_input_cache_is_conflict(self):
        cohort = self.cohort()
        path = self.audit.cohort_path(self.root, 'discrete', 's1')
        stored = json.loads(path.read_text())
        stored['ch_names'] = ['wrong']
        text_file(path, canonical(stored))
        with self.assertRaises(self.audit.ResumeConflict):
            self.audit.audit_cohort(self.root, self.bundle, 's1')
        text_file(path, canonical({k: v for k, v in cohort.items() if not k.startswith('_')}))
        cache = path.parent / cohort['subject_files']['sub1']['file']
        with cache.open('ab') as handle:
            handle.write(b'changed')
        with self.assertRaisesRegex(self.audit.ResumeConflict, 'hash|SHA|cache'):
            self.audit.audit_cohort(self.root, self.bundle, 's1')

    def test_success_trial_partition_cannot_change(self):
        cohort = self.cohort()
        path, _, saved = self.fold(cohort)
        saved['train_subjects'] = np.array(['sub1'])
        np.savez_compressed(path, **saved)
        with self.assertRaises(self.audit.ResumeConflict):
            self.audit.audit_fold(self.root, self.bundle, 's1', 'sub1', 'dot_to_line', cohort)


if __name__ == '__main__':
    unittest.main(verbosity=2)
