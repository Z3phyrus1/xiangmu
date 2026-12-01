# -*- coding: utf-8 -*-
"""
Created on Wed Nov 19 19:23:40 2025

@author: DELL
"""
from glob import glob
import numpy as np
import os as os
import mne
import utils as utils



fmin,fmax = 1,30
tmin_task1,tmax_task1 = -1.2,0.3
tmin_task2,tmax_task2 = -0.42,0.3 # 这里最后要用和task1一样的baseline
# tmin_idi,tmax_idi = 0,0.42
tmin_response = -0.5
tmax_response = 0.3

baseline_response = (-1.2, -0)  # 拼接后的 baseline（和 task2 一致）
baseline_task1 = (-1.2,0)
baseline_task2 = (-1.2-0.42, -0.42)
# baseline_belief = (-1.2, 0)
## filter parameters
filter_args = dict(filter_length    = 'auto',    # the filter length is chosen based on the size of the transition regions (6.6 times the reciprocal of the shortest transition band for fir_window=’hamming’ and fir_design=”firwin2”, and half that for “firwin”)
method           = 'fir',     # overlap-add FIR filtering
phase            = 'zero',    # the delay of this filter is compensated for
fir_window       = 'hamming', # The window to use in FIR design
fir_design       = 'firwin',  # a time-domain design technique that generally gives improved attenuation using fewer samples than “firwin2”
n_jobs           = -1,
verbose          = False,)

## ICA parameters
ica_args = dict(n_components = .99,
                random_state = 12345,
                method = 'infomax',
                max_iter = int(3e3),
                )

## autoreject parameters
autoreject_args = dict(
    n_interpolate = np.array([1,4,32]),
    consensus = np.linspace(0, 1.0, 11),
    cv = 10,
    thresh_method = 'bayesian_optimization',
    n_jobs = -1,
    random_state = 12345,
    verbose = 1,
    )
events_per_trial = 6

##decoding parameters
# Legacy/CV-based helpers. The optimized 3.0 sliding analysis uses
# DEFAULT_LOGREG_C below instead of nesting this CV at every time point.
classifier_args = dict(
    Cs=np.logspace(-3, 3, 7),
    solver='liblinear',
    penalty = 'l1',
    cv = 10,
    dual = False,
    class_weight = 'balanced',
    max_iter = 3000,
    random_state = 12345,
    n_jobs = 1,
    )
temporal_decoding_args = dict(
    n_jobs = 1,
    scoring = 'roc_auc',
    verbose = False,
    )
temporal_generalizing_args = dict(
    n_jobs = -1,
    scoring='roc_auc',
    verbose = False,
    )
cv_args = dict(
    n_splits = 25,
    test_size = 0.2,
    random_state = 12345
    )
# session_num+id=偶数：task1=线, task2=点
# session_num+id=奇数：task1=点, task2=线
event_id_line = {'line_right': 22, 'line_left': 21}
event_id_dot = {'dot_right': 12, 'dot_left': 11}

# Response 事件 ID
response_id = {
    'response_left': 1,
    'response_right': 2,
}
# ============================================================
# Project-level decoding rules
# ============================================================

CHANCE_LEVEL = 0.5

# fit_par rule
FIT_PAR_FILENAME = 'fit_par.txt'
FIT_PAR_MODEL = 'sub2'

# confidence rule
# 1 = high confidence, 0 = low confidence
CONFIDENCE_RULE = 'high confidence = w1 > abs1'
CONFIDENCE_HIGH_VALUE = 1
CONFIDENCE_LOW_VALUE = 0

# accuracy rule
ACCURACY_RULE_TASK1 = 'correct = acc1 == 1'
ACCURACY_RULE_TASK2 = 'correct = acc2 == 1'

# direction rule
# behavior columns: 0 = left, 1 = right
DIRECTION_RULE = 'r1/r2: 0 = left, 1 = right'
DIRECTION_LEFT_VALUE = 0
DIRECTION_RIGHT_VALUE = 1

# difficulty rule
# 1 = hard, 0 = easy
DIFFICULTY_THRESHOLD = 1.0
DIFFICULTY_RULE = 'hard = abs1 > 1'
DIFFICULTY_HARD_VALUE = 1
DIFFICULTY_EASY_VALUE = 0


# ============================================================
# Default decoding parameters
# ============================================================

DEFAULT_TEST_SIZE = 0.2
DEFAULT_N_SPLITS = 100
DEFAULT_RANDOM_STATE = 12345
DEFAULT_RESAMPLE_HZ = 100

# Fast sliding decoding: keep the outer CV, but do not nest LogisticRegressionCV
# inside every time point and outer split.
DEFAULT_LOGREG_C = 1.0
DEFAULT_DECODING_N_JOBS = 4

# Stimulus1 decoding window (baseline is applied before cropping)
STIM1_DECODING_TMIN = -0.42
STIM1_DECODING_TMAX = 0.3

# Retained for legacy/group-level scripts; optimized 3.0 single-subject sliding
# does not run a subject-level cluster permutation.
DEFAULT_N_PERMUTATIONS = 1000
DEFAULT_ALPHA = 0.05

DEFAULT_MAX_ITER = 3000
DEFAULT_C_GRID = np.logspace(-3, 3, 7)


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = os.path.join('..', '..', '..')

DATA_ROOT = os.path.join(PROJECT_ROOT, 'data')
CLEAN_EEG_ROOT = os.path.join(DATA_ROOT, 'clean_EEG')

BEHAVIOR_DIR = os.path.join(DATA_ROOT, 'behavior_for_behavior')
BEHAVIOR_FILENAME = 'data_wide_wmPred.txt'
DIRECTION_BEHAVIOR_FILENAME = 'data_wide_Prem.txt'
FIT_PAR_FILENAME = 'fit_par.txt'

RESULTS_ROOT = os.path.join(PROJECT_ROOT, 'results')
FIGURES_ROOT = os.path.join(PROJECT_ROOT, 'figures')