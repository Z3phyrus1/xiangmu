"""Single authoritative bank of profile-specific analysis settings.

This is an AST source bank, not an import-time runtime wrapper.
Render profile-specific standalone files before use.
Scientific definitions and intentionally different profile values are retained.
"""

import numpy as np
import os as os

fmin, fmax = (1, 30)

tmin_task1, tmax_task1 = (-1.2, 0.3)

tmin_task2, tmax_task2 = (-0.42, 0.3)

tmin_response = -0.5

tmax_response = 0.3

S1_BASELINE_WINDOW = (-1.2, 0.0)

PREPROCESSING_SCHEMA = 's1-common-mean-v2'

baseline_task1 = S1_BASELINE_WINDOW

baseline_response = S1_BASELINE_WINDOW

baseline_task2 = S1_BASELINE_WINDOW

LOCK_CONFIGS = {'s1': {'epoch_pattern': 'clean_epochs_task1_ICA_*.fif', 'baseline': baseline_response, 'crop': (-0.5, 0.3), 'resample_hz': 100, 'accuracy_column': 'acc1'}, 'r1': {'epoch_pattern': 'clean_epochs_response1_ICA_*.fif', 'baseline': baseline_response, 'crop': (-0.5, 0.3), 'resample_hz': 100, 'accuracy_column': 'acc1'}, 's2': {'epoch_pattern': 'clean_epochs_task2_ICA_*.fif', 'baseline': baseline_task2, 'crop': (-0.42, 0.3), 'resample_hz': 100, 'accuracy_column': 'acc2'}}

VALID_DECODE_TYPES = ('acc', 'acc1', 'acc2', 'w1', 'c')

VALID_DECODE_METHODS = ('sliding', 'generalization')

filter_args = dict(filter_length='auto', method='fir', phase='zero', fir_window='hamming', fir_design='firwin', n_jobs=-1, verbose=False)

ica_args = dict(n_components=0.99, random_state=12345, method='infomax', max_iter=int(3000.0))

autoreject_args = dict(n_interpolate=np.array([1, 4, 32]), consensus=np.linspace(0, 1.0, 11), cv=10, thresh_method='bayesian_optimization', n_jobs=-1, random_state=12345, verbose=1)

events_per_trial = 6

classifier_args = dict(Cs=np.logspace(-3, 3, 7), solver='liblinear', penalty='l1', cv=10, dual=False, class_weight='balanced', max_iter=3000, random_state=12345, n_jobs=1)

temporal_decoding_args = dict(n_jobs=1, scoring='roc_auc', verbose=False)

temporal_generalizing_args = dict(n_jobs=-1, scoring='roc_auc', verbose=False)

cv_args = dict(n_splits=25, test_size=0.2, random_state=12345)

event_id_line = {'line_right': 22, 'line_left': 21}

event_id_dot = {'dot_right': 12, 'dot_left': 11}

response_id = {'response_left': 1, 'response_right': 2}

CHANCE_LEVEL = 0.5

FIT_PAR_FILENAME = 'fit_par.txt'

FIT_PAR_MODEL = 'sub2'

CONFIDENCE_LABEL_SCHEMA = 'confidence-high-ge-w1-v2'

CONFIDENCE_LABEL_DEFINITION = 'abs1 >= sub2.w1'

CONFIDENCE_RULE = 'high=1 if abs1 >= w1; low=0 if abs1 < w1'

CONFIDENCE_HIGH_VALUE = 1

CONFIDENCE_LOW_VALUE = 0

ACCURACY_RULE_TASK1 = 'correct = acc1 == 1'

ACCURACY_RULE_TASK2 = 'correct = acc2 == 1'

DIRECTION_RULE = 'r1/r2: 0 = left, 1 = right'

DIRECTION_LEFT_VALUE = 0

DIRECTION_RIGHT_VALUE = 1

DIFFICULTY_THRESHOLD = 1.0

DIFFICULTY_RULE = 'hard = abs1 > 1'

DIFFICULTY_HARD_VALUE = 1

DIFFICULTY_EASY_VALUE = 0

DEFAULT_TEST_SIZE = 0.2

DEFAULT_N_SPLITS = 100

DEFAULT_RANDOM_STATE = 12345

DEFAULT_RESAMPLE_HZ = 100

DEFAULT_LOGREG_C = 1.0

DEFAULT_DECODING_N_JOBS = -1

STIM1_DECODING_TMIN = -0.42

STIM1_DECODING_TMAX = 0.3

DEFAULT_N_PERMUTATIONS = 1000

DEFAULT_ALPHA = 0.05

DEFAULT_MAX_ITER = 3000

DEFAULT_C_GRID = np.logspace(-3, 3, 7)

PROJECT_ROOT = os.path.join('..', '..', '..')

DATA_ROOT = os.path.join(PROJECT_ROOT, 'data')

CLEAN_EEG_ROOT = os.path.join(DATA_ROOT, 'clean_EEG')

BEHAVIOR_DIR = os.path.join(DATA_ROOT, 'behavior_for_behavior')

BEHAVIOR_FILENAME = 'data_wide_wmPred.txt'

DIRECTION_BEHAVIOR_FILENAME = 'data_wide_Prem.txt'

RESULTS_ROOT = os.path.join(PROJECT_ROOT, 'results')

FIGURES_ROOT = os.path.join(PROJECT_ROOT, 'figures')

PREPROCESSING_DETREND = None

EXPECTED_STIMULUS_DURATION = 0.3

EXPECTED_IDI = 0.42

MARKER_TIMING_TOLERANCE = 0.05

STIMULUS_OFFSET_CODES = None

ICA_FIT_MIN_HZ = 1.0

ICA_EOG_THRESHOLD = 0.3

ICA_MUSCLE_THRESHOLD = 0.9

ICA_EOG_CHANNELS = ('Fp1', 'Fp2')

ICA_DECIM = None

MANUAL_BADS = {}

MANUAL_ICA_EXCLUDE = {}

RUN_AUTOREJECT = True

MAKE_PREPROCESSING_PLOTS = True

DEFAULT_DECODING_N_JOBS__preprocessing = 4

fmin__statistical_analysis, fmax__statistical_analysis = (1, 40)

tmin_idi, tmax_idi = (0, 0.42)

tmin_response__statistical_analysis = 0.0

tmax_response__statistical_analysis = 0.24

baseline_response__statistical_analysis = (-1.2, -0)

baseline_task1__statistical_analysis = (-1.2, 0)

baseline_task2__statistical_analysis = (-1.2 - 0.42, -0.42)

baseline_belief = (-1.2, 0)

ica_args__statistical_analysis = dict(n_components=0.99, random_state=12345, method='infomax', max_iter=int(10.0))

decoding_args = dict(n_splits=3, random_state=12345, n_jobs=1, scoring='roc_auc')

CLEAN_EEG_ROOT__discrete = os.path.join(DATA_ROOT, 'clean_discrete')

CLEAN_EEG_ROOT__nondiscrete = os.path.join(DATA_ROOT, 'clean_nondiscrete')


# Profile order, public names, and standalone import/export bindings.
__module_profiles__ = {'scripts/py/common_settings.py': {'preamble': '"""\n'
                                               'Created on Wed Nov 19 19:23:40 2025\n'
                                               '\n'
                                               '@author: DELL\n'
                                               '"""\n'
                                               'import numpy as np\n'
                                               'import os as os\n',
                                   'definitions': [['fmin', ['fmin', 'fmax']],
                                                   ['tmin_task1', ['tmin_task1', 'tmax_task1']],
                                                   ['tmin_task2', ['tmin_task2', 'tmax_task2']],
                                                   ['tmin_response', ['tmin_response']],
                                                   ['tmax_response', ['tmax_response']],
                                                   ['S1_BASELINE_WINDOW', ['S1_BASELINE_WINDOW']],
                                                   ['PREPROCESSING_SCHEMA', ['PREPROCESSING_SCHEMA']],
                                                   ['baseline_task1', ['baseline_task1']],
                                                   ['baseline_response', ['baseline_response']],
                                                   ['baseline_task2', ['baseline_task2']],
                                                   ['LOCK_CONFIGS', ['LOCK_CONFIGS']],
                                                   ['VALID_DECODE_TYPES', ['VALID_DECODE_TYPES']],
                                                   ['VALID_DECODE_METHODS', ['VALID_DECODE_METHODS']],
                                                   ['filter_args', ['filter_args']],
                                                   ['ica_args', ['ica_args']],
                                                   ['autoreject_args', ['autoreject_args']],
                                                   ['events_per_trial', ['events_per_trial']],
                                                   ['classifier_args', ['classifier_args']],
                                                   ['temporal_decoding_args', ['temporal_decoding_args']],
                                                   ['temporal_generalizing_args',
                                                    ['temporal_generalizing_args']],
                                                   ['cv_args', ['cv_args']],
                                                   ['event_id_line', ['event_id_line']],
                                                   ['event_id_dot', ['event_id_dot']],
                                                   ['response_id', ['response_id']],
                                                   ['CHANCE_LEVEL', ['CHANCE_LEVEL']],
                                                   ['FIT_PAR_FILENAME', ['FIT_PAR_FILENAME']],
                                                   ['FIT_PAR_MODEL', ['FIT_PAR_MODEL']],
                                                   ['CONFIDENCE_LABEL_SCHEMA', ['CONFIDENCE_LABEL_SCHEMA']],
                                                   ['CONFIDENCE_LABEL_DEFINITION',
                                                    ['CONFIDENCE_LABEL_DEFINITION']],
                                                   ['CONFIDENCE_RULE', ['CONFIDENCE_RULE']],
                                                   ['CONFIDENCE_HIGH_VALUE', ['CONFIDENCE_HIGH_VALUE']],
                                                   ['CONFIDENCE_LOW_VALUE', ['CONFIDENCE_LOW_VALUE']],
                                                   ['ACCURACY_RULE_TASK1', ['ACCURACY_RULE_TASK1']],
                                                   ['ACCURACY_RULE_TASK2', ['ACCURACY_RULE_TASK2']],
                                                   ['DIRECTION_RULE', ['DIRECTION_RULE']],
                                                   ['DIRECTION_LEFT_VALUE', ['DIRECTION_LEFT_VALUE']],
                                                   ['DIRECTION_RIGHT_VALUE', ['DIRECTION_RIGHT_VALUE']],
                                                   ['DIFFICULTY_THRESHOLD', ['DIFFICULTY_THRESHOLD']],
                                                   ['DIFFICULTY_RULE', ['DIFFICULTY_RULE']],
                                                   ['DIFFICULTY_HARD_VALUE', ['DIFFICULTY_HARD_VALUE']],
                                                   ['DIFFICULTY_EASY_VALUE', ['DIFFICULTY_EASY_VALUE']],
                                                   ['DEFAULT_TEST_SIZE', ['DEFAULT_TEST_SIZE']],
                                                   ['DEFAULT_N_SPLITS', ['DEFAULT_N_SPLITS']],
                                                   ['DEFAULT_RANDOM_STATE', ['DEFAULT_RANDOM_STATE']],
                                                   ['DEFAULT_RESAMPLE_HZ', ['DEFAULT_RESAMPLE_HZ']],
                                                   ['DEFAULT_LOGREG_C', ['DEFAULT_LOGREG_C']],
                                                   ['DEFAULT_DECODING_N_JOBS', ['DEFAULT_DECODING_N_JOBS']],
                                                   ['STIM1_DECODING_TMIN', ['STIM1_DECODING_TMIN']],
                                                   ['STIM1_DECODING_TMAX', ['STIM1_DECODING_TMAX']],
                                                   ['DEFAULT_N_PERMUTATIONS', ['DEFAULT_N_PERMUTATIONS']],
                                                   ['DEFAULT_ALPHA', ['DEFAULT_ALPHA']],
                                                   ['DEFAULT_MAX_ITER', ['DEFAULT_MAX_ITER']],
                                                   ['DEFAULT_C_GRID', ['DEFAULT_C_GRID']],
                                                   ['PROJECT_ROOT', ['PROJECT_ROOT']],
                                                   ['DATA_ROOT', ['DATA_ROOT']],
                                                   ['CLEAN_EEG_ROOT', ['CLEAN_EEG_ROOT']],
                                                   ['BEHAVIOR_DIR', ['BEHAVIOR_DIR']],
                                                   ['BEHAVIOR_FILENAME', ['BEHAVIOR_FILENAME']],
                                                   ['DIRECTION_BEHAVIOR_FILENAME',
                                                    ['DIRECTION_BEHAVIOR_FILENAME']],
                                                   ['RESULTS_ROOT', ['RESULTS_ROOT']],
                                                   ['FIGURES_ROOT', ['FIGURES_ROOT']],
                                                   ['PREPROCESSING_DETREND', ['PREPROCESSING_DETREND']],
                                                   ['EXPECTED_STIMULUS_DURATION',
                                                    ['EXPECTED_STIMULUS_DURATION']],
                                                   ['EXPECTED_IDI', ['EXPECTED_IDI']],
                                                   ['MARKER_TIMING_TOLERANCE', ['MARKER_TIMING_TOLERANCE']],
                                                   ['STIMULUS_OFFSET_CODES', ['STIMULUS_OFFSET_CODES']],
                                                   ['ICA_FIT_MIN_HZ', ['ICA_FIT_MIN_HZ']],
                                                   ['ICA_EOG_THRESHOLD', ['ICA_EOG_THRESHOLD']],
                                                   ['ICA_MUSCLE_THRESHOLD', ['ICA_MUSCLE_THRESHOLD']],
                                                   ['ICA_EOG_CHANNELS', ['ICA_EOG_CHANNELS']],
                                                   ['ICA_DECIM', ['ICA_DECIM']],
                                                   ['MANUAL_BADS', ['MANUAL_BADS']],
                                                   ['MANUAL_ICA_EXCLUDE', ['MANUAL_ICA_EXCLUDE']],
                                                   ['RUN_AUTOREJECT', ['RUN_AUTOREJECT']],
                                                   ['MAKE_PREPROCESSING_PLOTS',
                                                    ['MAKE_PREPROCESSING_PLOTS']]]},
 'scripts/py/1.preprocessing/common_settings.py': {'preamble': '"""\n'
                                                               'Created on Wed Nov 19 19:23:40 2025\n'
                                                               '\n'
                                                               '@author: DELL\n'
                                                               '"""\n'
                                                               'import numpy as np\n'
                                                               'import os as os\n',
                                                   'definitions': [['fmin', ['fmin', 'fmax']],
                                                                   ['tmin_task1',
                                                                    ['tmin_task1', 'tmax_task1']],
                                                                   ['tmin_task2',
                                                                    ['tmin_task2', 'tmax_task2']],
                                                                   ['tmin_response', ['tmin_response']],
                                                                   ['tmax_response', ['tmax_response']],
                                                                   ['S1_BASELINE_WINDOW',
                                                                    ['S1_BASELINE_WINDOW']],
                                                                   ['PREPROCESSING_SCHEMA',
                                                                    ['PREPROCESSING_SCHEMA']],
                                                                   ['baseline_task1', ['baseline_task1']],
                                                                   ['baseline_response',
                                                                    ['baseline_response']],
                                                                   ['baseline_task2', ['baseline_task2']],
                                                                   ['LOCK_CONFIGS', ['LOCK_CONFIGS']],
                                                                   ['VALID_DECODE_TYPES',
                                                                    ['VALID_DECODE_TYPES']],
                                                                   ['VALID_DECODE_METHODS',
                                                                    ['VALID_DECODE_METHODS']],
                                                                   ['filter_args', ['filter_args']],
                                                                   ['ica_args', ['ica_args']],
                                                                   ['autoreject_args', ['autoreject_args']],
                                                                   ['events_per_trial', ['events_per_trial']],
                                                                   ['classifier_args', ['classifier_args']],
                                                                   ['temporal_decoding_args',
                                                                    ['temporal_decoding_args']],
                                                                   ['temporal_generalizing_args',
                                                                    ['temporal_generalizing_args']],
                                                                   ['cv_args', ['cv_args']],
                                                                   ['event_id_line', ['event_id_line']],
                                                                   ['event_id_dot', ['event_id_dot']],
                                                                   ['response_id', ['response_id']],
                                                                   ['CHANCE_LEVEL', ['CHANCE_LEVEL']],
                                                                   ['FIT_PAR_FILENAME', ['FIT_PAR_FILENAME']],
                                                                   ['FIT_PAR_MODEL', ['FIT_PAR_MODEL']],
                                                                   ['CONFIDENCE_LABEL_SCHEMA',
                                                                    ['CONFIDENCE_LABEL_SCHEMA']],
                                                                   ['CONFIDENCE_LABEL_DEFINITION',
                                                                    ['CONFIDENCE_LABEL_DEFINITION']],
                                                                   ['CONFIDENCE_RULE', ['CONFIDENCE_RULE']],
                                                                   ['CONFIDENCE_HIGH_VALUE',
                                                                    ['CONFIDENCE_HIGH_VALUE']],
                                                                   ['CONFIDENCE_LOW_VALUE',
                                                                    ['CONFIDENCE_LOW_VALUE']],
                                                                   ['ACCURACY_RULE_TASK1',
                                                                    ['ACCURACY_RULE_TASK1']],
                                                                   ['ACCURACY_RULE_TASK2',
                                                                    ['ACCURACY_RULE_TASK2']],
                                                                   ['DIRECTION_RULE', ['DIRECTION_RULE']],
                                                                   ['DIRECTION_LEFT_VALUE',
                                                                    ['DIRECTION_LEFT_VALUE']],
                                                                   ['DIRECTION_RIGHT_VALUE',
                                                                    ['DIRECTION_RIGHT_VALUE']],
                                                                   ['DIFFICULTY_THRESHOLD',
                                                                    ['DIFFICULTY_THRESHOLD']],
                                                                   ['DIFFICULTY_RULE', ['DIFFICULTY_RULE']],
                                                                   ['DIFFICULTY_HARD_VALUE',
                                                                    ['DIFFICULTY_HARD_VALUE']],
                                                                   ['DIFFICULTY_EASY_VALUE',
                                                                    ['DIFFICULTY_EASY_VALUE']],
                                                                   ['DEFAULT_TEST_SIZE',
                                                                    ['DEFAULT_TEST_SIZE']],
                                                                   ['DEFAULT_N_SPLITS', ['DEFAULT_N_SPLITS']],
                                                                   ['DEFAULT_RANDOM_STATE',
                                                                    ['DEFAULT_RANDOM_STATE']],
                                                                   ['DEFAULT_RESAMPLE_HZ',
                                                                    ['DEFAULT_RESAMPLE_HZ']],
                                                                   ['DEFAULT_LOGREG_C', ['DEFAULT_LOGREG_C']],
                                                                   ['DEFAULT_DECODING_N_JOBS__preprocessing',
                                                                    ['DEFAULT_DECODING_N_JOBS']],
                                                                   ['STIM1_DECODING_TMIN',
                                                                    ['STIM1_DECODING_TMIN']],
                                                                   ['STIM1_DECODING_TMAX',
                                                                    ['STIM1_DECODING_TMAX']],
                                                                   ['DEFAULT_N_PERMUTATIONS',
                                                                    ['DEFAULT_N_PERMUTATIONS']],
                                                                   ['DEFAULT_ALPHA', ['DEFAULT_ALPHA']],
                                                                   ['DEFAULT_MAX_ITER', ['DEFAULT_MAX_ITER']],
                                                                   ['DEFAULT_C_GRID', ['DEFAULT_C_GRID']],
                                                                   ['PROJECT_ROOT', ['PROJECT_ROOT']],
                                                                   ['DATA_ROOT', ['DATA_ROOT']],
                                                                   ['CLEAN_EEG_ROOT', ['CLEAN_EEG_ROOT']],
                                                                   ['BEHAVIOR_DIR', ['BEHAVIOR_DIR']],
                                                                   ['BEHAVIOR_FILENAME',
                                                                    ['BEHAVIOR_FILENAME']],
                                                                   ['DIRECTION_BEHAVIOR_FILENAME',
                                                                    ['DIRECTION_BEHAVIOR_FILENAME']],
                                                                   ['RESULTS_ROOT', ['RESULTS_ROOT']],
                                                                   ['FIGURES_ROOT', ['FIGURES_ROOT']],
                                                                   ['PREPROCESSING_DETREND',
                                                                    ['PREPROCESSING_DETREND']],
                                                                   ['EXPECTED_STIMULUS_DURATION',
                                                                    ['EXPECTED_STIMULUS_DURATION']],
                                                                   ['EXPECTED_IDI', ['EXPECTED_IDI']],
                                                                   ['MARKER_TIMING_TOLERANCE',
                                                                    ['MARKER_TIMING_TOLERANCE']],
                                                                   ['STIMULUS_OFFSET_CODES',
                                                                    ['STIMULUS_OFFSET_CODES']],
                                                                   ['ICA_FIT_MIN_HZ', ['ICA_FIT_MIN_HZ']],
                                                                   ['ICA_EOG_THRESHOLD',
                                                                    ['ICA_EOG_THRESHOLD']],
                                                                   ['ICA_MUSCLE_THRESHOLD',
                                                                    ['ICA_MUSCLE_THRESHOLD']],
                                                                   ['ICA_EOG_CHANNELS', ['ICA_EOG_CHANNELS']],
                                                                   ['ICA_DECIM', ['ICA_DECIM']],
                                                                   ['MANUAL_BADS', ['MANUAL_BADS']],
                                                                   ['MANUAL_ICA_EXCLUDE',
                                                                    ['MANUAL_ICA_EXCLUDE']],
                                                                   ['RUN_AUTOREJECT', ['RUN_AUTOREJECT']],
                                                                   ['MAKE_PREPROCESSING_PLOTS',
                                                                    ['MAKE_PREPROCESSING_PLOTS']]]},
 'scripts/py/2.statistical_analysis/common_settings.py': {'preamble': '"""\n'
                                                                      'Created on Wed Nov 19 19:23:40 2025\n'
                                                                      '\n'
                                                                      '@author: DELL\n'
                                                                      '"""\n'
                                                                      'import numpy as np\n'
                                                                      'import os as os\n',
                                                          'definitions': [['fmin__statistical_analysis',
                                                                           ['fmin', 'fmax']],
                                                                          ['tmin_task1',
                                                                           ['tmin_task1', 'tmax_task1']],
                                                                          ['tmin_task2',
                                                                           ['tmin_task2', 'tmax_task2']],
                                                                          ['tmin_idi',
                                                                           ['tmin_idi', 'tmax_idi']],
                                                                          ['tmin_response__statistical_analysis',
                                                                           ['tmin_response']],
                                                                          ['tmax_response__statistical_analysis',
                                                                           ['tmax_response']],
                                                                          ['baseline_response__statistical_analysis',
                                                                           ['baseline_response']],
                                                                          ['baseline_task1__statistical_analysis',
                                                                           ['baseline_task1']],
                                                                          ['baseline_task2__statistical_analysis',
                                                                           ['baseline_task2']],
                                                                          ['baseline_belief',
                                                                           ['baseline_belief']],
                                                                          ['filter_args', ['filter_args']],
                                                                          ['ica_args__statistical_analysis',
                                                                           ['ica_args']],
                                                                          ['autoreject_args',
                                                                           ['autoreject_args']],
                                                                          ['events_per_trial',
                                                                           ['events_per_trial']],
                                                                          ['decoding_args',
                                                                           ['decoding_args']],
                                                                          ['event_id_line',
                                                                           ['event_id_line']],
                                                                          ['event_id_dot', ['event_id_dot']],
                                                                          ['response_id', ['response_id']]]},
 'scripts/py/3.decoding/common_settings.py': {'preamble': '"""\n'
                                                          'Created on Wed Nov 19 19:23:40 2025\n'
                                                          '\n'
                                                          '@author: DELL\n'
                                                          '"""\n'
                                                          'import numpy as np\n'
                                                          'import os as os\n',
                                              'definitions': [['fmin', ['fmin', 'fmax']],
                                                              ['tmin_task1', ['tmin_task1', 'tmax_task1']],
                                                              ['tmin_task2', ['tmin_task2', 'tmax_task2']],
                                                              ['tmin_response', ['tmin_response']],
                                                              ['tmax_response', ['tmax_response']],
                                                              ['S1_BASELINE_WINDOW', ['S1_BASELINE_WINDOW']],
                                                              ['PREPROCESSING_SCHEMA',
                                                               ['PREPROCESSING_SCHEMA']],
                                                              ['baseline_task1', ['baseline_task1']],
                                                              ['baseline_response', ['baseline_response']],
                                                              ['baseline_task2', ['baseline_task2']],
                                                              ['LOCK_CONFIGS', ['LOCK_CONFIGS']],
                                                              ['VALID_DECODE_TYPES', ['VALID_DECODE_TYPES']],
                                                              ['VALID_DECODE_METHODS',
                                                               ['VALID_DECODE_METHODS']],
                                                              ['filter_args', ['filter_args']],
                                                              ['ica_args', ['ica_args']],
                                                              ['autoreject_args', ['autoreject_args']],
                                                              ['events_per_trial', ['events_per_trial']],
                                                              ['classifier_args', ['classifier_args']],
                                                              ['temporal_decoding_args',
                                                               ['temporal_decoding_args']],
                                                              ['temporal_generalizing_args',
                                                               ['temporal_generalizing_args']],
                                                              ['cv_args', ['cv_args']],
                                                              ['event_id_line', ['event_id_line']],
                                                              ['event_id_dot', ['event_id_dot']],
                                                              ['response_id', ['response_id']],
                                                              ['CHANCE_LEVEL', ['CHANCE_LEVEL']],
                                                              ['FIT_PAR_FILENAME', ['FIT_PAR_FILENAME']],
                                                              ['FIT_PAR_MODEL', ['FIT_PAR_MODEL']],
                                                              ['CONFIDENCE_LABEL_SCHEMA',
                                                               ['CONFIDENCE_LABEL_SCHEMA']],
                                                              ['CONFIDENCE_LABEL_DEFINITION',
                                                               ['CONFIDENCE_LABEL_DEFINITION']],
                                                              ['CONFIDENCE_RULE', ['CONFIDENCE_RULE']],
                                                              ['CONFIDENCE_HIGH_VALUE',
                                                               ['CONFIDENCE_HIGH_VALUE']],
                                                              ['CONFIDENCE_LOW_VALUE',
                                                               ['CONFIDENCE_LOW_VALUE']],
                                                              ['ACCURACY_RULE_TASK1',
                                                               ['ACCURACY_RULE_TASK1']],
                                                              ['ACCURACY_RULE_TASK2',
                                                               ['ACCURACY_RULE_TASK2']],
                                                              ['DIRECTION_RULE', ['DIRECTION_RULE']],
                                                              ['DIRECTION_LEFT_VALUE',
                                                               ['DIRECTION_LEFT_VALUE']],
                                                              ['DIRECTION_RIGHT_VALUE',
                                                               ['DIRECTION_RIGHT_VALUE']],
                                                              ['DIFFICULTY_THRESHOLD',
                                                               ['DIFFICULTY_THRESHOLD']],
                                                              ['DIFFICULTY_RULE', ['DIFFICULTY_RULE']],
                                                              ['DIFFICULTY_HARD_VALUE',
                                                               ['DIFFICULTY_HARD_VALUE']],
                                                              ['DIFFICULTY_EASY_VALUE',
                                                               ['DIFFICULTY_EASY_VALUE']],
                                                              ['DEFAULT_TEST_SIZE', ['DEFAULT_TEST_SIZE']],
                                                              ['DEFAULT_N_SPLITS', ['DEFAULT_N_SPLITS']],
                                                              ['DEFAULT_RANDOM_STATE',
                                                               ['DEFAULT_RANDOM_STATE']],
                                                              ['DEFAULT_RESAMPLE_HZ',
                                                               ['DEFAULT_RESAMPLE_HZ']],
                                                              ['DEFAULT_LOGREG_C', ['DEFAULT_LOGREG_C']],
                                                              ['DEFAULT_DECODING_N_JOBS__preprocessing',
                                                               ['DEFAULT_DECODING_N_JOBS']],
                                                              ['STIM1_DECODING_TMIN',
                                                               ['STIM1_DECODING_TMIN']],
                                                              ['STIM1_DECODING_TMAX',
                                                               ['STIM1_DECODING_TMAX']],
                                                              ['DEFAULT_N_PERMUTATIONS',
                                                               ['DEFAULT_N_PERMUTATIONS']],
                                                              ['DEFAULT_ALPHA', ['DEFAULT_ALPHA']],
                                                              ['DEFAULT_MAX_ITER', ['DEFAULT_MAX_ITER']],
                                                              ['DEFAULT_C_GRID', ['DEFAULT_C_GRID']],
                                                              ['PROJECT_ROOT', ['PROJECT_ROOT']],
                                                              ['DATA_ROOT', ['DATA_ROOT']],
                                                              ['CLEAN_EEG_ROOT', ['CLEAN_EEG_ROOT']],
                                                              ['BEHAVIOR_DIR', ['BEHAVIOR_DIR']],
                                                              ['BEHAVIOR_FILENAME', ['BEHAVIOR_FILENAME']],
                                                              ['DIRECTION_BEHAVIOR_FILENAME',
                                                               ['DIRECTION_BEHAVIOR_FILENAME']],
                                                              ['RESULTS_ROOT', ['RESULTS_ROOT']],
                                                              ['FIGURES_ROOT', ['FIGURES_ROOT']],
                                                              ['PREPROCESSING_DETREND',
                                                               ['PREPROCESSING_DETREND']],
                                                              ['EXPECTED_STIMULUS_DURATION',
                                                               ['EXPECTED_STIMULUS_DURATION']],
                                                              ['EXPECTED_IDI', ['EXPECTED_IDI']],
                                                              ['MARKER_TIMING_TOLERANCE',
                                                               ['MARKER_TIMING_TOLERANCE']],
                                                              ['STIMULUS_OFFSET_CODES',
                                                               ['STIMULUS_OFFSET_CODES']],
                                                              ['ICA_FIT_MIN_HZ', ['ICA_FIT_MIN_HZ']],
                                                              ['ICA_EOG_THRESHOLD', ['ICA_EOG_THRESHOLD']],
                                                              ['ICA_MUSCLE_THRESHOLD',
                                                               ['ICA_MUSCLE_THRESHOLD']],
                                                              ['ICA_EOG_CHANNELS', ['ICA_EOG_CHANNELS']],
                                                              ['ICA_DECIM', ['ICA_DECIM']],
                                                              ['MANUAL_BADS', ['MANUAL_BADS']],
                                                              ['MANUAL_ICA_EXCLUDE', ['MANUAL_ICA_EXCLUDE']],
                                                              ['RUN_AUTOREJECT', ['RUN_AUTOREJECT']],
                                                              ['MAKE_PREPROCESSING_PLOTS',
                                                               ['MAKE_PREPROCESSING_PLOTS']]]},
 'scripts/py/3.decoding(remote)/common_settings.py': {'preamble': '"""\n'
                                                                  'Created on Wed Nov 19 19:23:40 2025\n'
                                                                  '\n'
                                                                  '@author: DELL\n'
                                                                  '"""\n'
                                                                  'import numpy as np\n'
                                                                  'import os as os\n',
                                                      'definitions': [['fmin', ['fmin', 'fmax']],
                                                                      ['tmin_task1',
                                                                       ['tmin_task1', 'tmax_task1']],
                                                                      ['tmin_task2',
                                                                       ['tmin_task2', 'tmax_task2']],
                                                                      ['tmin_response', ['tmin_response']],
                                                                      ['tmax_response', ['tmax_response']],
                                                                      ['baseline_response__statistical_analysis',
                                                                       ['baseline_response']],
                                                                      ['baseline_task1__statistical_analysis',
                                                                       ['baseline_task1']],
                                                                      ['baseline_task2__statistical_analysis',
                                                                       ['baseline_task2']],
                                                                      ['filter_args', ['filter_args']],
                                                                      ['ica_args', ['ica_args']],
                                                                      ['autoreject_args',
                                                                       ['autoreject_args']],
                                                                      ['events_per_trial',
                                                                       ['events_per_trial']],
                                                                      ['classifier_args',
                                                                       ['classifier_args']],
                                                                      ['temporal_decoding_args',
                                                                       ['temporal_decoding_args']],
                                                                      ['temporal_generalizing_args',
                                                                       ['temporal_generalizing_args']],
                                                                      ['cv_args', ['cv_args']],
                                                                      ['event_id_line', ['event_id_line']],
                                                                      ['event_id_dot', ['event_id_dot']],
                                                                      ['response_id', ['response_id']],
                                                                      ['CHANCE_LEVEL', ['CHANCE_LEVEL']],
                                                                      ['FIT_PAR_FILENAME',
                                                                       ['FIT_PAR_FILENAME']],
                                                                      ['FIT_PAR_MODEL', ['FIT_PAR_MODEL']],
                                                                      ['CONFIDENCE_LABEL_SCHEMA',
                                                                       ['CONFIDENCE_LABEL_SCHEMA']],
                                                                      ['CONFIDENCE_LABEL_DEFINITION',
                                                                       ['CONFIDENCE_LABEL_DEFINITION']],
                                                                      ['CONFIDENCE_RULE',
                                                                       ['CONFIDENCE_RULE']],
                                                                      ['CONFIDENCE_HIGH_VALUE',
                                                                       ['CONFIDENCE_HIGH_VALUE']],
                                                                      ['CONFIDENCE_LOW_VALUE',
                                                                       ['CONFIDENCE_LOW_VALUE']],
                                                                      ['ACCURACY_RULE_TASK1',
                                                                       ['ACCURACY_RULE_TASK1']],
                                                                      ['ACCURACY_RULE_TASK2',
                                                                       ['ACCURACY_RULE_TASK2']],
                                                                      ['DIRECTION_RULE', ['DIRECTION_RULE']],
                                                                      ['DIRECTION_LEFT_VALUE',
                                                                       ['DIRECTION_LEFT_VALUE']],
                                                                      ['DIRECTION_RIGHT_VALUE',
                                                                       ['DIRECTION_RIGHT_VALUE']],
                                                                      ['DIFFICULTY_THRESHOLD',
                                                                       ['DIFFICULTY_THRESHOLD']],
                                                                      ['DIFFICULTY_RULE',
                                                                       ['DIFFICULTY_RULE']],
                                                                      ['DIFFICULTY_HARD_VALUE',
                                                                       ['DIFFICULTY_HARD_VALUE']],
                                                                      ['DIFFICULTY_EASY_VALUE',
                                                                       ['DIFFICULTY_EASY_VALUE']],
                                                                      ['DEFAULT_TEST_SIZE',
                                                                       ['DEFAULT_TEST_SIZE']],
                                                                      ['DEFAULT_N_SPLITS',
                                                                       ['DEFAULT_N_SPLITS']],
                                                                      ['DEFAULT_RANDOM_STATE',
                                                                       ['DEFAULT_RANDOM_STATE']],
                                                                      ['DEFAULT_RESAMPLE_HZ',
                                                                       ['DEFAULT_RESAMPLE_HZ']],
                                                                      ['DEFAULT_LOGREG_C',
                                                                       ['DEFAULT_LOGREG_C']],
                                                                      ['DEFAULT_DECODING_N_JOBS__preprocessing',
                                                                       ['DEFAULT_DECODING_N_JOBS']],
                                                                      ['STIM1_DECODING_TMIN',
                                                                       ['STIM1_DECODING_TMIN']],
                                                                      ['STIM1_DECODING_TMAX',
                                                                       ['STIM1_DECODING_TMAX']],
                                                                      ['DEFAULT_N_PERMUTATIONS',
                                                                       ['DEFAULT_N_PERMUTATIONS']],
                                                                      ['DEFAULT_ALPHA', ['DEFAULT_ALPHA']],
                                                                      ['DEFAULT_MAX_ITER',
                                                                       ['DEFAULT_MAX_ITER']],
                                                                      ['DEFAULT_C_GRID', ['DEFAULT_C_GRID']],
                                                                      ['PROJECT_ROOT', ['PROJECT_ROOT']],
                                                                      ['DATA_ROOT', ['DATA_ROOT']],
                                                                      ['CLEAN_EEG_ROOT', ['CLEAN_EEG_ROOT']],
                                                                      ['BEHAVIOR_DIR', ['BEHAVIOR_DIR']],
                                                                      ['BEHAVIOR_FILENAME',
                                                                       ['BEHAVIOR_FILENAME']],
                                                                      ['DIRECTION_BEHAVIOR_FILENAME',
                                                                       ['DIRECTION_BEHAVIOR_FILENAME']],
                                                                      ['RESULTS_ROOT', ['RESULTS_ROOT']],
                                                                      ['FIGURES_ROOT', ['FIGURES_ROOT']]]},
 'scripts/py/3.decoding_discrete/common_settings.py': {'preamble': '"""\n'
                                                                   'Created on Wed Nov 19 19:23:40 2025\n'
                                                                   '\n'
                                                                   '@author: DELL\n'
                                                                   '"""\n'
                                                                   'import numpy as np\n'
                                                                   'import os as os\n',
                                                       'definitions': [['fmin', ['fmin', 'fmax']],
                                                                       ['tmin_task1',
                                                                        ['tmin_task1', 'tmax_task1']],
                                                                       ['tmin_task2',
                                                                        ['tmin_task2', 'tmax_task2']],
                                                                       ['tmin_response', ['tmin_response']],
                                                                       ['tmax_response', ['tmax_response']],
                                                                       ['S1_BASELINE_WINDOW',
                                                                        ['S1_BASELINE_WINDOW']],
                                                                       ['PREPROCESSING_SCHEMA',
                                                                        ['PREPROCESSING_SCHEMA']],
                                                                       ['baseline_task1', ['baseline_task1']],
                                                                       ['baseline_response',
                                                                        ['baseline_response']],
                                                                       ['baseline_task2', ['baseline_task2']],
                                                                       ['LOCK_CONFIGS', ['LOCK_CONFIGS']],
                                                                       ['VALID_DECODE_TYPES',
                                                                        ['VALID_DECODE_TYPES']],
                                                                       ['VALID_DECODE_METHODS',
                                                                        ['VALID_DECODE_METHODS']],
                                                                       ['filter_args', ['filter_args']],
                                                                       ['ica_args', ['ica_args']],
                                                                       ['autoreject_args',
                                                                        ['autoreject_args']],
                                                                       ['events_per_trial',
                                                                        ['events_per_trial']],
                                                                       ['classifier_args',
                                                                        ['classifier_args']],
                                                                       ['temporal_decoding_args',
                                                                        ['temporal_decoding_args']],
                                                                       ['temporal_generalizing_args',
                                                                        ['temporal_generalizing_args']],
                                                                       ['cv_args', ['cv_args']],
                                                                       ['event_id_line', ['event_id_line']],
                                                                       ['event_id_dot', ['event_id_dot']],
                                                                       ['response_id', ['response_id']],
                                                                       ['CHANCE_LEVEL', ['CHANCE_LEVEL']],
                                                                       ['FIT_PAR_FILENAME',
                                                                        ['FIT_PAR_FILENAME']],
                                                                       ['FIT_PAR_MODEL', ['FIT_PAR_MODEL']],
                                                                       ['CONFIDENCE_LABEL_SCHEMA',
                                                                        ['CONFIDENCE_LABEL_SCHEMA']],
                                                                       ['CONFIDENCE_LABEL_DEFINITION',
                                                                        ['CONFIDENCE_LABEL_DEFINITION']],
                                                                       ['CONFIDENCE_RULE',
                                                                        ['CONFIDENCE_RULE']],
                                                                       ['CONFIDENCE_HIGH_VALUE',
                                                                        ['CONFIDENCE_HIGH_VALUE']],
                                                                       ['CONFIDENCE_LOW_VALUE',
                                                                        ['CONFIDENCE_LOW_VALUE']],
                                                                       ['ACCURACY_RULE_TASK1',
                                                                        ['ACCURACY_RULE_TASK1']],
                                                                       ['ACCURACY_RULE_TASK2',
                                                                        ['ACCURACY_RULE_TASK2']],
                                                                       ['DIRECTION_RULE', ['DIRECTION_RULE']],
                                                                       ['DIRECTION_LEFT_VALUE',
                                                                        ['DIRECTION_LEFT_VALUE']],
                                                                       ['DIRECTION_RIGHT_VALUE',
                                                                        ['DIRECTION_RIGHT_VALUE']],
                                                                       ['DIFFICULTY_THRESHOLD',
                                                                        ['DIFFICULTY_THRESHOLD']],
                                                                       ['DIFFICULTY_RULE',
                                                                        ['DIFFICULTY_RULE']],
                                                                       ['DIFFICULTY_HARD_VALUE',
                                                                        ['DIFFICULTY_HARD_VALUE']],
                                                                       ['DIFFICULTY_EASY_VALUE',
                                                                        ['DIFFICULTY_EASY_VALUE']],
                                                                       ['DEFAULT_TEST_SIZE',
                                                                        ['DEFAULT_TEST_SIZE']],
                                                                       ['DEFAULT_N_SPLITS',
                                                                        ['DEFAULT_N_SPLITS']],
                                                                       ['DEFAULT_RANDOM_STATE',
                                                                        ['DEFAULT_RANDOM_STATE']],
                                                                       ['DEFAULT_RESAMPLE_HZ',
                                                                        ['DEFAULT_RESAMPLE_HZ']],
                                                                       ['DEFAULT_LOGREG_C',
                                                                        ['DEFAULT_LOGREG_C']],
                                                                       ['DEFAULT_DECODING_N_JOBS__preprocessing',
                                                                        ['DEFAULT_DECODING_N_JOBS']],
                                                                       ['STIM1_DECODING_TMIN',
                                                                        ['STIM1_DECODING_TMIN']],
                                                                       ['STIM1_DECODING_TMAX',
                                                                        ['STIM1_DECODING_TMAX']],
                                                                       ['DEFAULT_N_PERMUTATIONS',
                                                                        ['DEFAULT_N_PERMUTATIONS']],
                                                                       ['DEFAULT_ALPHA', ['DEFAULT_ALPHA']],
                                                                       ['DEFAULT_MAX_ITER',
                                                                        ['DEFAULT_MAX_ITER']],
                                                                       ['DEFAULT_C_GRID', ['DEFAULT_C_GRID']],
                                                                       ['PROJECT_ROOT', ['PROJECT_ROOT']],
                                                                       ['DATA_ROOT', ['DATA_ROOT']],
                                                                       ['CLEAN_EEG_ROOT__discrete',
                                                                        ['CLEAN_EEG_ROOT']],
                                                                       ['BEHAVIOR_DIR', ['BEHAVIOR_DIR']],
                                                                       ['BEHAVIOR_FILENAME',
                                                                        ['BEHAVIOR_FILENAME']],
                                                                       ['DIRECTION_BEHAVIOR_FILENAME',
                                                                        ['DIRECTION_BEHAVIOR_FILENAME']],
                                                                       ['RESULTS_ROOT', ['RESULTS_ROOT']],
                                                                       ['FIGURES_ROOT', ['FIGURES_ROOT']],
                                                                       ['PREPROCESSING_DETREND',
                                                                        ['PREPROCESSING_DETREND']],
                                                                       ['EXPECTED_STIMULUS_DURATION',
                                                                        ['EXPECTED_STIMULUS_DURATION']],
                                                                       ['EXPECTED_IDI', ['EXPECTED_IDI']],
                                                                       ['MARKER_TIMING_TOLERANCE',
                                                                        ['MARKER_TIMING_TOLERANCE']],
                                                                       ['STIMULUS_OFFSET_CODES',
                                                                        ['STIMULUS_OFFSET_CODES']],
                                                                       ['ICA_FIT_MIN_HZ', ['ICA_FIT_MIN_HZ']],
                                                                       ['ICA_EOG_THRESHOLD',
                                                                        ['ICA_EOG_THRESHOLD']],
                                                                       ['ICA_MUSCLE_THRESHOLD',
                                                                        ['ICA_MUSCLE_THRESHOLD']],
                                                                       ['ICA_EOG_CHANNELS',
                                                                        ['ICA_EOG_CHANNELS']],
                                                                       ['ICA_DECIM', ['ICA_DECIM']],
                                                                       ['MANUAL_BADS', ['MANUAL_BADS']],
                                                                       ['MANUAL_ICA_EXCLUDE',
                                                                        ['MANUAL_ICA_EXCLUDE']],
                                                                       ['RUN_AUTOREJECT', ['RUN_AUTOREJECT']],
                                                                       ['MAKE_PREPROCESSING_PLOTS',
                                                                        ['MAKE_PREPROCESSING_PLOTS']]]},
 'scripts/py/3.decoding_nondiscrete/common_settings.py': {'preamble': '"""\n'
                                                                      'Created on Wed Nov 19 19:23:40 2025\n'
                                                                      '\n'
                                                                      '@author: DELL\n'
                                                                      '"""\n'
                                                                      'import numpy as np\n'
                                                                      'import os as os\n',
                                                          'definitions': [['fmin', ['fmin', 'fmax']],
                                                                          ['tmin_task1',
                                                                           ['tmin_task1', 'tmax_task1']],
                                                                          ['tmin_task2',
                                                                           ['tmin_task2', 'tmax_task2']],
                                                                          ['tmin_response',
                                                                           ['tmin_response']],
                                                                          ['tmax_response',
                                                                           ['tmax_response']],
                                                                          ['S1_BASELINE_WINDOW',
                                                                           ['S1_BASELINE_WINDOW']],
                                                                          ['PREPROCESSING_SCHEMA',
                                                                           ['PREPROCESSING_SCHEMA']],
                                                                          ['baseline_task1',
                                                                           ['baseline_task1']],
                                                                          ['baseline_response',
                                                                           ['baseline_response']],
                                                                          ['baseline_task2',
                                                                           ['baseline_task2']],
                                                                          ['LOCK_CONFIGS', ['LOCK_CONFIGS']],
                                                                          ['VALID_DECODE_TYPES',
                                                                           ['VALID_DECODE_TYPES']],
                                                                          ['VALID_DECODE_METHODS',
                                                                           ['VALID_DECODE_METHODS']],
                                                                          ['filter_args', ['filter_args']],
                                                                          ['ica_args', ['ica_args']],
                                                                          ['autoreject_args',
                                                                           ['autoreject_args']],
                                                                          ['events_per_trial',
                                                                           ['events_per_trial']],
                                                                          ['classifier_args',
                                                                           ['classifier_args']],
                                                                          ['temporal_decoding_args',
                                                                           ['temporal_decoding_args']],
                                                                          ['temporal_generalizing_args',
                                                                           ['temporal_generalizing_args']],
                                                                          ['cv_args', ['cv_args']],
                                                                          ['event_id_line',
                                                                           ['event_id_line']],
                                                                          ['event_id_dot', ['event_id_dot']],
                                                                          ['response_id', ['response_id']],
                                                                          ['CHANCE_LEVEL', ['CHANCE_LEVEL']],
                                                                          ['FIT_PAR_FILENAME',
                                                                           ['FIT_PAR_FILENAME']],
                                                                          ['FIT_PAR_MODEL',
                                                                           ['FIT_PAR_MODEL']],
                                                                          ['CONFIDENCE_LABEL_SCHEMA',
                                                                           ['CONFIDENCE_LABEL_SCHEMA']],
                                                                          ['CONFIDENCE_LABEL_DEFINITION',
                                                                           ['CONFIDENCE_LABEL_DEFINITION']],
                                                                          ['CONFIDENCE_RULE',
                                                                           ['CONFIDENCE_RULE']],
                                                                          ['CONFIDENCE_HIGH_VALUE',
                                                                           ['CONFIDENCE_HIGH_VALUE']],
                                                                          ['CONFIDENCE_LOW_VALUE',
                                                                           ['CONFIDENCE_LOW_VALUE']],
                                                                          ['ACCURACY_RULE_TASK1',
                                                                           ['ACCURACY_RULE_TASK1']],
                                                                          ['ACCURACY_RULE_TASK2',
                                                                           ['ACCURACY_RULE_TASK2']],
                                                                          ['DIRECTION_RULE',
                                                                           ['DIRECTION_RULE']],
                                                                          ['DIRECTION_LEFT_VALUE',
                                                                           ['DIRECTION_LEFT_VALUE']],
                                                                          ['DIRECTION_RIGHT_VALUE',
                                                                           ['DIRECTION_RIGHT_VALUE']],
                                                                          ['DIFFICULTY_THRESHOLD',
                                                                           ['DIFFICULTY_THRESHOLD']],
                                                                          ['DIFFICULTY_RULE',
                                                                           ['DIFFICULTY_RULE']],
                                                                          ['DIFFICULTY_HARD_VALUE',
                                                                           ['DIFFICULTY_HARD_VALUE']],
                                                                          ['DIFFICULTY_EASY_VALUE',
                                                                           ['DIFFICULTY_EASY_VALUE']],
                                                                          ['DEFAULT_TEST_SIZE',
                                                                           ['DEFAULT_TEST_SIZE']],
                                                                          ['DEFAULT_N_SPLITS',
                                                                           ['DEFAULT_N_SPLITS']],
                                                                          ['DEFAULT_RANDOM_STATE',
                                                                           ['DEFAULT_RANDOM_STATE']],
                                                                          ['DEFAULT_RESAMPLE_HZ',
                                                                           ['DEFAULT_RESAMPLE_HZ']],
                                                                          ['DEFAULT_LOGREG_C',
                                                                           ['DEFAULT_LOGREG_C']],
                                                                          ['DEFAULT_DECODING_N_JOBS__preprocessing',
                                                                           ['DEFAULT_DECODING_N_JOBS']],
                                                                          ['STIM1_DECODING_TMIN',
                                                                           ['STIM1_DECODING_TMIN']],
                                                                          ['STIM1_DECODING_TMAX',
                                                                           ['STIM1_DECODING_TMAX']],
                                                                          ['DEFAULT_N_PERMUTATIONS',
                                                                           ['DEFAULT_N_PERMUTATIONS']],
                                                                          ['DEFAULT_ALPHA',
                                                                           ['DEFAULT_ALPHA']],
                                                                          ['DEFAULT_MAX_ITER',
                                                                           ['DEFAULT_MAX_ITER']],
                                                                          ['DEFAULT_C_GRID',
                                                                           ['DEFAULT_C_GRID']],
                                                                          ['PROJECT_ROOT', ['PROJECT_ROOT']],
                                                                          ['DATA_ROOT', ['DATA_ROOT']],
                                                                          ['CLEAN_EEG_ROOT__nondiscrete',
                                                                           ['CLEAN_EEG_ROOT']],
                                                                          ['BEHAVIOR_DIR', ['BEHAVIOR_DIR']],
                                                                          ['BEHAVIOR_FILENAME',
                                                                           ['BEHAVIOR_FILENAME']],
                                                                          ['DIRECTION_BEHAVIOR_FILENAME',
                                                                           ['DIRECTION_BEHAVIOR_FILENAME']],
                                                                          ['RESULTS_ROOT', ['RESULTS_ROOT']],
                                                                          ['FIGURES_ROOT', ['FIGURES_ROOT']],
                                                                          ['PREPROCESSING_DETREND',
                                                                           ['PREPROCESSING_DETREND']],
                                                                          ['EXPECTED_STIMULUS_DURATION',
                                                                           ['EXPECTED_STIMULUS_DURATION']],
                                                                          ['EXPECTED_IDI', ['EXPECTED_IDI']],
                                                                          ['MARKER_TIMING_TOLERANCE',
                                                                           ['MARKER_TIMING_TOLERANCE']],
                                                                          ['STIMULUS_OFFSET_CODES',
                                                                           ['STIMULUS_OFFSET_CODES']],
                                                                          ['ICA_FIT_MIN_HZ',
                                                                           ['ICA_FIT_MIN_HZ']],
                                                                          ['ICA_EOG_THRESHOLD',
                                                                           ['ICA_EOG_THRESHOLD']],
                                                                          ['ICA_MUSCLE_THRESHOLD',
                                                                           ['ICA_MUSCLE_THRESHOLD']],
                                                                          ['ICA_EOG_CHANNELS',
                                                                           ['ICA_EOG_CHANNELS']],
                                                                          ['ICA_DECIM', ['ICA_DECIM']],
                                                                          ['MANUAL_BADS', ['MANUAL_BADS']],
                                                                          ['MANUAL_ICA_EXCLUDE',
                                                                           ['MANUAL_ICA_EXCLUDE']],
                                                                          ['RUN_AUTOREJECT',
                                                                           ['RUN_AUTOREJECT']],
                                                                          ['MAKE_PREPROCESSING_PLOTS',
                                                                           ['MAKE_PREPROCESSING_PLOTS']]]},
 'scripts/py/eeg_common_baseline_v2/common_settings.py': {'preamble': '"""\n'
                                                                      'Created on Wed Nov 19 19:23:40 2025\n'
                                                                      '\n'
                                                                      '@author: DELL\n'
                                                                      '"""\n'
                                                                      'import numpy as np\n'
                                                                      'import os as os\n',
                                                          'definitions': [['fmin', ['fmin', 'fmax']],
                                                                          ['tmin_task1',
                                                                           ['tmin_task1', 'tmax_task1']],
                                                                          ['tmin_task2',
                                                                           ['tmin_task2', 'tmax_task2']],
                                                                          ['tmin_response',
                                                                           ['tmin_response']],
                                                                          ['tmax_response',
                                                                           ['tmax_response']],
                                                                          ['S1_BASELINE_WINDOW',
                                                                           ['S1_BASELINE_WINDOW']],
                                                                          ['PREPROCESSING_SCHEMA',
                                                                           ['PREPROCESSING_SCHEMA']],
                                                                          ['baseline_task1',
                                                                           ['baseline_task1']],
                                                                          ['baseline_response',
                                                                           ['baseline_response']],
                                                                          ['baseline_task2',
                                                                           ['baseline_task2']],
                                                                          ['LOCK_CONFIGS', ['LOCK_CONFIGS']],
                                                                          ['VALID_DECODE_TYPES',
                                                                           ['VALID_DECODE_TYPES']],
                                                                          ['VALID_DECODE_METHODS',
                                                                           ['VALID_DECODE_METHODS']],
                                                                          ['filter_args', ['filter_args']],
                                                                          ['ica_args', ['ica_args']],
                                                                          ['autoreject_args',
                                                                           ['autoreject_args']],
                                                                          ['events_per_trial',
                                                                           ['events_per_trial']],
                                                                          ['classifier_args',
                                                                           ['classifier_args']],
                                                                          ['temporal_decoding_args',
                                                                           ['temporal_decoding_args']],
                                                                          ['temporal_generalizing_args',
                                                                           ['temporal_generalizing_args']],
                                                                          ['cv_args', ['cv_args']],
                                                                          ['event_id_line',
                                                                           ['event_id_line']],
                                                                          ['event_id_dot', ['event_id_dot']],
                                                                          ['response_id', ['response_id']],
                                                                          ['CHANCE_LEVEL', ['CHANCE_LEVEL']],
                                                                          ['FIT_PAR_FILENAME',
                                                                           ['FIT_PAR_FILENAME']],
                                                                          ['FIT_PAR_MODEL',
                                                                           ['FIT_PAR_MODEL']],
                                                                          ['CONFIDENCE_LABEL_SCHEMA',
                                                                           ['CONFIDENCE_LABEL_SCHEMA']],
                                                                          ['CONFIDENCE_LABEL_DEFINITION',
                                                                           ['CONFIDENCE_LABEL_DEFINITION']],
                                                                          ['CONFIDENCE_RULE',
                                                                           ['CONFIDENCE_RULE']],
                                                                          ['CONFIDENCE_HIGH_VALUE',
                                                                           ['CONFIDENCE_HIGH_VALUE']],
                                                                          ['CONFIDENCE_LOW_VALUE',
                                                                           ['CONFIDENCE_LOW_VALUE']],
                                                                          ['ACCURACY_RULE_TASK1',
                                                                           ['ACCURACY_RULE_TASK1']],
                                                                          ['ACCURACY_RULE_TASK2',
                                                                           ['ACCURACY_RULE_TASK2']],
                                                                          ['DIRECTION_RULE',
                                                                           ['DIRECTION_RULE']],
                                                                          ['DIRECTION_LEFT_VALUE',
                                                                           ['DIRECTION_LEFT_VALUE']],
                                                                          ['DIRECTION_RIGHT_VALUE',
                                                                           ['DIRECTION_RIGHT_VALUE']],
                                                                          ['DIFFICULTY_THRESHOLD',
                                                                           ['DIFFICULTY_THRESHOLD']],
                                                                          ['DIFFICULTY_RULE',
                                                                           ['DIFFICULTY_RULE']],
                                                                          ['DIFFICULTY_HARD_VALUE',
                                                                           ['DIFFICULTY_HARD_VALUE']],
                                                                          ['DIFFICULTY_EASY_VALUE',
                                                                           ['DIFFICULTY_EASY_VALUE']],
                                                                          ['DEFAULT_TEST_SIZE',
                                                                           ['DEFAULT_TEST_SIZE']],
                                                                          ['DEFAULT_N_SPLITS',
                                                                           ['DEFAULT_N_SPLITS']],
                                                                          ['DEFAULT_RANDOM_STATE',
                                                                           ['DEFAULT_RANDOM_STATE']],
                                                                          ['DEFAULT_RESAMPLE_HZ',
                                                                           ['DEFAULT_RESAMPLE_HZ']],
                                                                          ['DEFAULT_LOGREG_C',
                                                                           ['DEFAULT_LOGREG_C']],
                                                                          ['DEFAULT_DECODING_N_JOBS__preprocessing',
                                                                           ['DEFAULT_DECODING_N_JOBS']],
                                                                          ['STIM1_DECODING_TMIN',
                                                                           ['STIM1_DECODING_TMIN']],
                                                                          ['STIM1_DECODING_TMAX',
                                                                           ['STIM1_DECODING_TMAX']],
                                                                          ['DEFAULT_N_PERMUTATIONS',
                                                                           ['DEFAULT_N_PERMUTATIONS']],
                                                                          ['DEFAULT_ALPHA',
                                                                           ['DEFAULT_ALPHA']],
                                                                          ['DEFAULT_MAX_ITER',
                                                                           ['DEFAULT_MAX_ITER']],
                                                                          ['DEFAULT_C_GRID',
                                                                           ['DEFAULT_C_GRID']],
                                                                          ['PROJECT_ROOT', ['PROJECT_ROOT']],
                                                                          ['DATA_ROOT', ['DATA_ROOT']],
                                                                          ['CLEAN_EEG_ROOT',
                                                                           ['CLEAN_EEG_ROOT']],
                                                                          ['BEHAVIOR_DIR', ['BEHAVIOR_DIR']],
                                                                          ['BEHAVIOR_FILENAME',
                                                                           ['BEHAVIOR_FILENAME']],
                                                                          ['DIRECTION_BEHAVIOR_FILENAME',
                                                                           ['DIRECTION_BEHAVIOR_FILENAME']],
                                                                          ['RESULTS_ROOT', ['RESULTS_ROOT']],
                                                                          ['FIGURES_ROOT', ['FIGURES_ROOT']],
                                                                          ['PREPROCESSING_DETREND',
                                                                           ['PREPROCESSING_DETREND']],
                                                                          ['EXPECTED_STIMULUS_DURATION',
                                                                           ['EXPECTED_STIMULUS_DURATION']],
                                                                          ['EXPECTED_IDI', ['EXPECTED_IDI']],
                                                                          ['MARKER_TIMING_TOLERANCE',
                                                                           ['MARKER_TIMING_TOLERANCE']],
                                                                          ['STIMULUS_OFFSET_CODES',
                                                                           ['STIMULUS_OFFSET_CODES']],
                                                                          ['ICA_FIT_MIN_HZ',
                                                                           ['ICA_FIT_MIN_HZ']],
                                                                          ['ICA_EOG_THRESHOLD',
                                                                           ['ICA_EOG_THRESHOLD']],
                                                                          ['ICA_MUSCLE_THRESHOLD',
                                                                           ['ICA_MUSCLE_THRESHOLD']],
                                                                          ['ICA_EOG_CHANNELS',
                                                                           ['ICA_EOG_CHANNELS']],
                                                                          ['ICA_DECIM', ['ICA_DECIM']],
                                                                          ['MANUAL_BADS', ['MANUAL_BADS']],
                                                                          ['MANUAL_ICA_EXCLUDE',
                                                                           ['MANUAL_ICA_EXCLUDE']],
                                                                          ['RUN_AUTOREJECT',
                                                                           ['RUN_AUTOREJECT']],
                                                                          ['MAKE_PREPROCESSING_PLOTS',
                                                                           ['MAKE_PREPROCESSING_PLOTS']]]}}
