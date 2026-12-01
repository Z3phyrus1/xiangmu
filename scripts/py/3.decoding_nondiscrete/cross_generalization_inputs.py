"""Source-faithful inputs for paired, forward cross-lock generalization.

Every condition trains and tests the same trial-level target. EEG rejected at
either lock is removed through a unique v2 trial-key intersection; equal epoch
counts alone never establish a pairing. Existing same-lock adapters and sliding
entry points remain unchanged.
"""
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common_settings as CS
import temporal_inputs
import utils


CATEGORY = temporal_inputs.CATEGORY
LOCKS = ('s1', 'r1', 's2')
PAIRS = (('s1', 'r1'), ('s1', 's2'), ('r1', 's2'))
FAMILIES = ('standard', 'session_compare', 'confidence_conditioned',
            'confidence_distance', 'gateabs2', 'confidence_by_difficulty')
CLASSIFICATION_TARGETS = ('acc1', 'acc2', 'w1')
DISTANCE_TARGETS = ('abs1_minus_w1', 's1_minus_w1', 'abs2_minus_w1', 's2_minus_w1')
TARGETS = CLASSIFICATION_TARGETS + DISTANCE_TARGETS
InsufficientCondition = temporal_inputs.InsufficientCondition


def _choices(values, allowed, name, default):
    if values is None:
        return tuple(default)
    chosen = (values,) if isinstance(values, str) else tuple(values)
    if not chosen or len(set(chosen)) != len(chosen) or any(value not in allowed for value in chosen):
        raise ValueError('%s must contain unique choices from %s' % (name, allowed))
    return chosen


def condition_catalog(families=None, train_locks=None, test_locks=None, targets=None):
    """Return supported forward pairs, with standard's nine conditions by default.

    Explicit family selection keeps the original scientific exceptions: high/low
    confidence conditions decode acc1/acc2, and distance conditions use four
    continuous targets with Ridge/R2. Session comparison uses early/late only.
    """
    if families is not None and not isinstance(families, str):
        families = tuple(families)
        if not families:
            return []
    selected = _choices(families, FAMILIES, 'families', ('standard',))
    train = _choices(train_locks, LOCKS, 'train_locks', LOCKS)
    test = _choices(test_locks, LOCKS, 'test_locks', LOCKS)
    selected_targets = _choices(targets, TARGETS, 'targets', TARGETS)
    pairs = [(left, right) for left, right in PAIRS if left in train and right in test]
    if not pairs:
        raise ValueError('Select a forward cross-lock direction: s1->r1, s1->s2, or r1->s2')
    rows = []
    for family in selected:
        regression = family == 'confidence_distance'
        session = family == 'session_compare'
        family_targets = (DISTANCE_TARGETS if regression else ('acc1', 'acc2')
                          if family == 'confidence_conditioned' else CLASSIFICATION_TARGETS)
        subsets = (('low', 'high') if family == 'confidence_conditioned' else
                   ('all', 'easy', 'hard') if family == 'confidence_by_difficulty' else
                   ('abs2_gt1',) if family == 'gateabs2' else ('all',))
        stages = ('early', 'late') if session else ('all',)
        source_key = ('session' if session else 'distance' if regression else
                      'conditioned' if family == 'confidence_conditioned' else
                      'gate' if family == 'gateabs2' else 'standard')
        model = ('session_logreg' if session else 'ridge' if regression else
                 'nested_l1_logreg_cv' if family == 'gateabs2' else 'fixed_logreg')
        minimum = (0 if regression else 4 if session else
                   5 if family == 'confidence_conditioned' else 3 if family == 'gateabs2' else 2)
        for left, right in pairs:
            for target in family_targets:
                if target not in selected_targets:
                    continue
                for subset in subsets:
                    for stage in stages:
                        seed = 0
                        if family in ('confidence_conditioned', 'confidence_by_difficulty'):
                            seed = {'s1': 2000, 'r1': 0, 's2': 1000}[left]
                        if family == 'confidence_conditioned':
                            seed += (10000 if target == 'acc2' else 0) + (100 if subset == 'high' else 0)
                        if regression:
                            seed = dict(zip(DISTANCE_TARGETS, (0, 100, 1000, 1100)))[target]
                        rows.append(dict(
                            family=family, lock=left, train_lock=left, test_lock=right,
                            target=target, subset=subset, session_set=stage,
                            condition='%s_to_%s_%s_%s_%s' % (left, right, target, subset, stage),
                            seed_offset=seed, scoring='r2' if regression else 'roc_auc',
                            chance_level=0. if regression else .5, model_kind=model,
                            min_class_n=minimum, source=temporal_inputs._SOURCE_IDENTIFIERS[source_key],
                            label_definition=temporal_inputs._label_definition(target, family)))
    if not rows:
        raise ValueError('No requested target is defined for the selected cross-lock families')
    return rows


def _validate_spec(spec):
    if not isinstance(spec, dict) or spec.get('family') not in FAMILIES:
        raise ValueError('Unknown cross-lock condition family')
    if not any(all(spec.get(key) == value for key, value in row.items())
               for row in condition_catalog([spec['family']])):
        raise ValueError('Unknown or inconsistent cross-lock condition specification')


def _required_key_metadata(epochs, side):
    frame = epochs.metadata
    required = {'trial_key', 'trial_id', 'session', 'recording'}
    if frame is None or not required.issubset(frame):
        raise utils.TrialAlignmentError('%s epochs lack v2 trial/session/recording provenance' % side)
    keys = frame['trial_key']
    if keys.isna().any() or keys.astype(str).str.strip().eq('').any() or keys.duplicated().any():
        raise utils.TrialAlignmentError('%s epochs have missing or duplicate trial keys' % side)
    return keys.to_numpy(dtype=str)


def _equal_column(left, right, column, context):
    a = left[column].reset_index(drop=True)
    b = right[column].reset_index(drop=True)
    if not (a.eq(b) | (a.isna() & b.isna())).all():
        raise utils.TrialAlignmentError('%s mismatch for common trial keys: %s' % (context, column))


def _pair_bases(train, test):
    left, left_behavior, left_sessions, left_eeg_sessions, left_metadata = train
    right, right_behavior, right_sessions, right_eeg_sessions, right_metadata = test
    if left.ch_names != right.ch_names or left.get_channel_types() != right.get_channel_types():
        raise utils.TrialAlignmentError('Train/test channel names, order or channel types differ')
    if (not np.array_equal(left_sessions, right_sessions)
            or not np.array_equal(left_eeg_sessions, right_eeg_sessions)):
        raise utils.TrialAlignmentError('Train/test behavioral or EEG session selections differ')
    left_keys = _required_key_metadata(left, 'Train')
    right_keys = _required_key_metadata(right, 'Test')
    right_lookup = {key: index for index, key in enumerate(right_keys)}
    left_indices = np.asarray([i for i, key in enumerate(left_keys) if key in right_lookup], dtype=int)
    if not len(left_indices):
        raise InsufficientCondition('No common v2 trial keys remain between the requested locks')
    right_indices = np.asarray([right_lookup[left_keys[i]] for i in left_indices], dtype=int)
    joined_left = left[left_indices]
    joined_right = right[right_indices]
    behavior = left_behavior.iloc[left_indices].copy().reset_index(drop=True)
    other_behavior = right_behavior.iloc[right_indices].copy().reset_index(drop=True)
    if set(behavior.columns) != set(other_behavior.columns):
        raise utils.TrialAlignmentError('Train/test behavioral schemas differ for common trial keys')
    # The common wide behavior source has no block/trial columns. Pair its
    # original ordered rows using the saved v2 EEG identity instead; optional
    # behavior columns still have to agree in the comparison below.
    required_behavior = {'id', 'id_sess', '_temporal_trial_index',
                         '_eeg_session', '_epoch_trial_id', '_epoch_trial_key'}
    missing_behavior = sorted(required_behavior.difference(behavior.columns))
    if missing_behavior:
        raise utils.TrialAlignmentError(
            'Missing common-trial behavior identity/provenance columns: %s' % missing_behavior)
    for column in behavior.columns:
        # An epoch's position inside its own rejected-data array is not a
        # behavioral trial identity and need not agree across locks.
        if column not in ('_epoch_selection', '_epoch_index'):
            _equal_column(behavior, other_behavior, column, 'Behavior')
    for column in ('trial_key', 'trial_id', 'session', 'recording'):
        _equal_column(joined_left.metadata, joined_right.metadata, column, 'EEG provenance')
    left_set, right_set = set(left_keys), set(right_keys)
    left_unpaired = np.asarray([key for key in left_keys if key not in right_set], dtype=str)
    right_unpaired = np.asarray([key for key in right_keys if key not in left_set], dtype=str)
    metadata = dict(
        alignment_method='v2_unique_trial_key_intersection_before_behavioral_filter',
        n_trials_train_loaded=len(left), n_trials_test_loaded=len(right),
        n_trials_common=len(left_indices), train_unpaired_trial_keys=left_unpaired,
        test_unpaired_trial_keys=right_unpaired, n_train_unpaired=len(left_unpaired),
        n_test_unpaired=len(right_unpaired))
    return (joined_left, joined_right, behavior, left_sessions, left_eeg_sessions,
            left_metadata, right_metadata, metadata)


def load_condition(subject, spec, cache=None):
    """Pair common trials first, apply one shared filter, then form one target y."""
    if re.fullmatch(r'sub\d+', str(subject)) is None:
        raise ValueError('subject must have the form sub79')
    _validate_spec(spec)
    cache = {} if cache is None else cache
    train_spec = dict(spec, lock=spec['train_lock'])
    test_spec = dict(spec, lock=spec['test_lock'])
    paired = _pair_bases(temporal_inputs._load_base(subject, train_spec, cache),
                         temporal_inputs._load_base(subject, test_spec, cache))
    left, right, behavior, sessions, eeg_sessions, train_metadata, test_metadata, metadata = paired
    subset, target = spec['subset'], spec['target']
    mask = np.ones(len(behavior), dtype=bool)
    metadata['subset_definition'] = 'all common EEG-matched trials; no additional behavioral filter'
    if subset in ('low', 'high'):
        confidence = temporal_inputs._numeric(behavior, 'abs1') >= temporal_inputs._w1(subject, spec, cache)
        mask = confidence if subset == 'high' else ~confidence
        metadata['subset_definition'] = 'abs1 >= sub2.w1' if subset == 'high' else 'abs1 < sub2.w1'
    elif subset in ('easy', 'hard'):
        threshold = float(CS.DIFFICULTY_THRESHOLD)
        hard = temporal_inputs._numeric(behavior, 'abs1') > threshold
        mask = hard if subset == 'hard' else ~hard
        metadata.update(difficulty_threshold=threshold,
                        subset_definition='abs1 %s %g' % ('>' if subset == 'hard' else '<=', threshold))
    elif subset == 'abs2_gt1':
        threshold = float(temporal_inputs._source_module('gate').ABS2_FILTER_THRESHOLD)
        mask = temporal_inputs._numeric(behavior, 'abs2') > threshold
        metadata.update(abs2_filter_threshold=threshold, subset_definition='abs2 > %g' % threshold)
    if target == 'w1' or target.endswith('_minus_w1') or subset in ('low', 'high'):
        metadata['w1_source'] = ('fit_par first valid subject row (8.0)'
                                 if spec['family'] == 'session_compare'
                                 else 'fit_par model == %s' % CS.FIT_PAR_MODEL)
        metadata['sub2_w1'] = float(temporal_inputs._w1(subject, spec, cache))
    selected = np.flatnonzero(mask)
    if not len(selected):
        raise InsufficientCondition('No common trials remain for condition %s' % spec['condition'])
    left, right = left[selected], right[selected]
    behavior = behavior.iloc[selected].copy().reset_index(drop=True)
    if target in ('acc1', 'acc2'):
        labels = utils.get_behavior_accuracy_label(behavior, target)
    elif target == 'w1':
        labels = (temporal_inputs._numeric(behavior, 'abs1')
                  >= temporal_inputs._w1(subject, spec, cache)).astype(int)
    elif target in DISTANCE_TARGETS:
        column = target[:-len('_minus_w1')]
        values = (np.abs(temporal_inputs._numeric(behavior, 's2'))
                  if column == 'abs2' and column not in behavior
                  else temporal_inputs._numeric(behavior, column))
        labels = values - temporal_inputs._w1(subject, spec, cache)
    else:
        raise ValueError('Unsupported cross-lock target: %s' % target)
    if not np.isfinite(labels).all():
        raise RuntimeError('Requested labels are not finite')
    metadata['n_trials_after_subset'] = len(selected)
    return dict(train_epochs=left, test_epochs=right, epochs=left,
                labels=np.asarray(labels), behavior=behavior,
                trial_keys=behavior['_epoch_trial_key'].to_numpy(dtype=str),
                trial_indices=behavior['_temporal_trial_index'].to_numpy(dtype=int),
                behavior_sessions=sessions, eeg_sessions=eeg_sessions,
                train_metadata=train_metadata, test_metadata=test_metadata, metadata=metadata,
                label_definition=temporal_inputs._label_definition(target, spec['family']))


def make_estimator(spec, labels, random_state, test_size):
    """Return an unfitted estimator matching the corresponding sliding family."""
    _validate_spec(spec)
    kind = spec['model_kind']
    if kind == 'fixed_logreg':
        return utils.make_fixed_logreg_classifier(random_state=random_state,
            c_value=float(CS.DEFAULT_LOGREG_C), max_iter=int(CS.DEFAULT_MAX_ITER))
    if kind == 'session_logreg':
        return make_pipeline(StandardScaler(), LogisticRegression(
            solver='liblinear', max_iter=1000, random_state=random_state))
    if kind == 'ridge':
        return make_pipeline(StandardScaler(), Ridge(alpha=temporal_inputs._source_module('distance').RIDGE_ALPHA))
    if kind == 'nested_l1_logreg_cv':
        return temporal_inputs._source_module('gate').make_classifier(random_state, labels, test_size=test_size)
    raise ValueError('Unsupported cross-lock estimator: %s' % kind)
