"""Model-aligned channel patterns and held-out channel permutation dependence.

This module never writes files.  It uses the existing fixed-C, balanced L1
classifier, so baseline AUC can be checked against standard sliding decoding.
Full-data patterns describe the fitted spatial model.  Channel permutation
scores instead use models fitted only on each outer-CV training set.
"""
import warnings
import re

import numpy as np
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedShuffleSplit

import utils


SCHEMA_VERSION = "channel-attribution-v1"
MODEL_DESCRIPTION = (
    "StandardScaler + LogisticRegression(C=fixed, solver=liblinear, "
    "penalty=l1, class_weight=balanced); sample-covariance Haufe pattern; "
    "fixed-model held-out channel permutation ROC-AUC dependence"
)
CONFIDENCE_ORIENTATION_SCHEMA = 'channel-confidence-high-ge-w1-v2'


def _confidence_labels(values, name):
    labels = np.asarray(values)
    if (labels.ndim != 1 or not labels.size or labels.dtype.kind not in 'biuf'
            or not np.isfinite(labels).all() or not np.isin(labels, [0, 1]).all()):
        raise ValueError(name + ' must contain finite binary confidence labels')
    return labels.astype(int)


def orient_confidence_output(result, *, fit_label_definition, output_label_definition,
                             fit_labels, output_labels):
    """Represent a source-faithful fitted model with high-positive signed output.

    The caller first reproduces every saved source AUC fold/time cell using
    the actual source labels. For a legacy low-positive fit, negate all full-fit
    linear decision parameters and covariance patterns. This complements its
    decision score and label coordinate; no new CV split or AUC is fabricated.
    """
    if 'confidence_orientation_schema' in result:
        raise ValueError('Confidence output was already oriented')
    fit = _confidence_labels(fit_labels, 'fit_labels')
    output = _confidence_labels(output_labels, 'output_labels')
    polarity = utils.confidence_rule_polarity(fit_label_definition)
    if utils.confidence_rule_polarity(output_label_definition) != 'high_ge':
        raise ValueError('Confidence output must use high >= w1')
    multiplier = -1 if polarity == 'legacy_low_lt' else 1
    expected = 1-fit if multiplier == -1 else fit
    if not np.array_equal(output, expected):
        raise ValueError('Confidence output labels do not match the source complement')
    if not np.array_equal(np.asarray(result['classes']), [0, 1]):
        raise ValueError('Confidence source classes must be [0, 1]')
    converted = dict(result)
    for key in ('patterns', 'filters', 'standardized_filters', 'intercepts'):
        converted[key] = np.asarray(result[key], dtype=float) * multiplier
    converted.update(confidence_orientation_schema=CONFIDENCE_ORIENTATION_SCHEMA,
        fit_label_definition=str(fit_label_definition), output_label_definition=str(output_label_definition),
        label_definition=str(output_label_definition), fit_confidence_polarity=polarity,
        output_confidence_polarity='high_ge', signed_output_multiplier=multiplier,
        fit_positive_class=1, fit_positive_class_meaning='low' if multiplier == -1 else 'high',
        output_positive_class_meaning='high', positive_class='high', positive_class_value=1,
        negative_class='low', negative_class_value=0, fit_labels=fit.copy(), output_labels=output.copy())
    validate_confidence_output(converted)
    return converted


def validate_confidence_output(bundle):
    """Reject unconverted/unknown w1 signs; return per-subject fit provenance."""
    def scalar(key):
        if key not in bundle or np.asarray(bundle[key]).ndim != 0:
            raise ValueError('Missing scalar confidence orientation metadata: '+key)
        return np.asarray(bundle[key]).item()
    if scalar('confidence_orientation_schema') != CONFIDENCE_ORIENTATION_SCHEMA:
        raise ValueError('Unknown confidence output orientation schema')
    fit_rule, output_rule = scalar('fit_label_definition'), scalar('output_label_definition')
    polarity = utils.confidence_rule_polarity(fit_rule)
    expected_fit_rule = output_rule.replace('>=', '<', 1) if polarity == 'legacy_low_lt' else output_rule
    normalize = lambda text: re.sub(r'\s+', '', str(text)).lower()
    if normalize(fit_rule) != normalize(expected_fit_rule):
        raise ValueError('Confidence fit/output rule or actual w1 threshold differs')
    if (utils.confidence_rule_polarity(output_rule) != 'high_ge'
            or scalar('label_definition') != output_rule
            or scalar('output_confidence_polarity') != 'high_ge'
            or scalar('output_positive_class_meaning') != 'high'
            or scalar('positive_class') != 'high' or scalar('positive_class_value') != 1
            or scalar('negative_class') != 'low' or scalar('negative_class_value') != 0):
        raise ValueError('Confidence signed output must consistently represent high >= w1')
    multiplier = scalar('signed_output_multiplier')
    expected = -1 if polarity == 'legacy_low_lt' else 1
    if (isinstance(multiplier, bool) or multiplier != expected
            or scalar('fit_confidence_polarity') != polarity
            or scalar('fit_positive_class') != 1
            or scalar('fit_positive_class_meaning') != ('low' if expected == -1 else 'high')):
        raise ValueError('Confidence fit orientation/multiplier is inconsistent')
    fit = _confidence_labels(bundle['fit_labels'], 'fit_labels')
    output = _confidence_labels(bundle['output_labels'], 'output_labels')
    if (len(fit) != scalar('n_trials') or not np.array_equal(output, 1-fit if expected == -1 else fit)
            or not np.array_equal(np.asarray(bundle['classes']), [0, 1])):
        raise ValueError('Confidence fit/output labels conflict with orientation')
    return {key: scalar(key) for key in ('confidence_orientation_schema', 'fit_label_definition',
        'output_label_definition', 'fit_confidence_polarity', 'output_confidence_polarity',
        'fit_positive_class_meaning', 'output_positive_class_meaning', 'signed_output_multiplier')}


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError("%s must be a positive integer" % name)
    return int(value)


def _binary_auc_many(y_positive, scores):
    """Tie-aware ROC-AUC over all columns, with trials on the first axis."""
    positive = np.asarray(y_positive, dtype=bool)
    n_positive = int(positive.sum())
    n_negative = len(positive) - n_positive
    if n_positive == 0 or n_negative == 0:
        raise ValueError("Every held-out set must contain both classes")
    ranks = rankdata(scores, method="average", axis=0)
    return (ranks[positive].sum(axis=0) - n_positive * (n_positive + 1) / 2.) / (
        n_positive * n_negative)


def _permuted_decision_scores(X_test, decision_scores, filters, channel, permutation):
    """Linear decision scores after shuffling one complete channel trajectory.

    A one-dimensional permutation returns (trial, time).  A stack of repeat
    permutations returns (trial, repeat, time).  Sensor values are never changed
    in place.  The frozen classifier is algebraically identical to asking its
    pipeline for decision_function on the corresponding shuffled data.
    """
    permutation = np.asarray(permutation)
    original = X_test[:, channel, :]
    if permutation.ndim == 1:
        replacement = X_test[permutation, channel, :]
        return decision_scores + (replacement - original) * filters[channel]
    if permutation.ndim == 2:
        replacement = X_test[permutation, channel, :].transpose(1, 0, 2)
        return decision_scores[:, None, :] + (
            replacement - original[:, None, :]) * filters[channel][None, None, :]
    raise ValueError("permutation must be a vector or a repeat-by-trial matrix")


def _fit_model(X, y, random_state, c_value, max_iter):
    model = utils.make_fixed_logreg_classifier(
        random_state=random_state, c_value=c_value, max_iter=max_iter)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y)
    count = 0
    # Keep warnings visible while also recording an exact convergence count.
    for item in caught:
        count += int(issubclass(item.category, ConvergenceWarning))
        warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
    scaler, classifier = model.steps[0][1], model.steps[-1][1]
    standardized_filter = np.asarray(classifier.coef_[0], dtype=float)
    sensor_filter = standardized_filter / scaler.scale_
    intercept = float(classifier.intercept_[0] - scaler.mean_ @ sensor_filter)
    return (model, sensor_filter, standardized_filter, intercept,
            int(np.max(classifier.n_iter_)), count)


def compute_channel_attribution(
    X, y, times, ch_names, *, n_splits=100, test_size=.2,
    random_state=12345, n_repeats=20, c_value=1., max_iter=3000,
    progress=None,
):
    """Return NPZ-safe arrays for spatial expression and model dependence.

    X is (trial, channel, selected_time).  Every outer split uses the same
    StratifiedShuffleSplit and classifier settings as standard sliding decoding.
    A channel is permuted across held-out trials only; its whole selected-time
    trajectory uses one shared permutation per repeat.  The classifier is not
    refitted after permutation.  Repeats and CV splits are Monte Carlo estimates,
    not independent subjects.  No channel-level significance test is performed.

    ``patterns`` equals sample Cov(X) @ raw filter at each time.  In particular,
    scaler means are not added to the pattern.  Positive decision scores and
    coefficient signs refer to ``classes[1]``.
    """
    n_splits = _positive_integer(n_splits, "n_splits")
    n_repeats = _positive_integer(n_repeats, "n_repeats")
    max_iter = _positive_integer(max_iter, "max_iter")
    if isinstance(random_state, (bool, np.bool_)) or not isinstance(random_state, (int, np.integer)):
        raise ValueError("random_state must be an integer seed")
    random_state = int(random_state)
    if not 0 <= random_state <= np.iinfo(np.uint32).max:
        raise ValueError("random_state must be in the uint32 seed range")
    try:
        c_value = float(c_value)
        test_size = float(test_size)
    except (TypeError, ValueError):
        raise ValueError("c_value and test_size must be numeric")
    if not np.isfinite(c_value) or c_value <= 0:
        raise ValueError("c_value must be positive and finite")
    if not np.isfinite(test_size) or not 0 < test_size < 1:
        raise ValueError("test_size must be a fraction strictly between zero and one")
    if progress is not None and not callable(progress):
        raise ValueError("progress must be callable")

    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    times = np.asarray(times, dtype=float)
    ch_names = np.asarray(ch_names)
    if X.ndim != 3 or min(X.shape) < 1 or X.shape[0] < 4:
        raise ValueError("X must be a nonempty (trial, channel, time) array with at least four trials")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite values")
    if y.ndim != 1 or len(y) != X.shape[0]:
        raise ValueError("y must contain one binary label per trial")
    if y.dtype.kind == "O":
        if all(isinstance(label, str) for label in y):
            y = y.astype(str)
        else:
            raise ValueError("labels must be numeric or strings, without objects or missing values")
    if y.dtype.kind not in "biufUS" or (y.dtype.kind in "biuf" and not np.isfinite(y).all()):
        raise ValueError("labels must be finite numeric values or strings")
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) != 2 or counts.min() < 2:
        raise ValueError("binary labels must contain at least two trials in each class")
    if times.ndim != 1 or len(times) != X.shape[2] or not np.isfinite(times).all():
        raise ValueError("times must be a finite vector matching the X time axis")
    if np.any(np.diff(times) <= 0):
        raise ValueError("times must be unique and strictly increasing")
    if ch_names.ndim != 1 or len(ch_names) != X.shape[1]:
        raise ValueError("ch_names must match the X channel axis")
    if ch_names.dtype.kind not in "USO" or any(not isinstance(name, (str, np.str_)) for name in ch_names):
        raise ValueError("channel names must be strings")
    ch_names = ch_names.astype(str)
    if any(not name.strip() for name in ch_names) or len(np.unique(ch_names)) != len(ch_names):
        raise ValueError("channel names must be nonempty and unique")

    # Validate the complete split plan before starting any model fits.
    splitter = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=random_state)
    splits = list(splitter.split(X, y))
    for train, test in splits:
        if len(np.unique(y[train])) != 2 or len(np.unique(y[test])) != 2:
            raise ValueError("every train and held-out split must contain both classes")

    n_trials, n_channels, n_times = X.shape
    patterns = np.empty((n_channels, n_times), dtype=float)
    filters = np.empty_like(patterns)
    standardized_filters = np.empty_like(patterns)
    intercepts = np.empty(n_times, dtype=float)
    full_fit_n_iter = np.empty(n_times, dtype=int)
    full_fit_convergence_count = np.zeros(n_times, dtype=int)
    for t in range(n_times):
        model, sensor_filter, standardized_filter, intercept, n_iter, warning_count = _fit_model(
            X[:, :, t], y, random_state, c_value, max_iter)
        centered = X[:, :, t] - X[:, :, t].mean(axis=0)
        covariance = centered.T @ centered / (n_trials - 1)
        patterns[:, t] = covariance @ sensor_filter
        filters[:, t] = sensor_filter
        standardized_filters[:, t] = standardized_filter
        intercepts[t] = intercept
        full_fit_n_iter[t] = n_iter
        full_fit_convergence_count[t] = warning_count

    baseline_auc = np.empty((n_splits, n_times), dtype=float)
    permuted_auc = np.empty((n_splits, n_channels, n_times), dtype=float)
    cv_n_iter = np.empty((n_splits, n_times), dtype=int)
    cv_convergence_count = np.zeros((n_splits, n_times), dtype=int)
    # Independent from the splitter's RandomState, reproducible for every split.
    permutation_seeds = np.random.RandomState(
        (random_state + 104729) % (2 ** 32)).randint(0, 2 ** 32 - 1, size=n_splits, dtype=np.uint32)
    for split_index, (train, test) in enumerate(splits):
        X_test = X[test]
        decisions = np.empty((len(test), n_times), dtype=float)
        cv_filters = np.empty((n_channels, n_times), dtype=float)
        for t in range(n_times):
            model, sensor_filter, _, intercept, n_iter, warning_count = _fit_model(
                X[train, :, t], y[train], random_state, c_value, max_iter)
            cv_filters[:, t] = sensor_filter
            # Use the actual pipeline for baseline scores, avoiding numerical
            # cancellation from raw-unit intercept conversion.
            decisions[:, t] = model.decision_function(X_test[:, :, t])
            cv_n_iter[split_index, t] = n_iter
            cv_convergence_count[split_index, t] = warning_count
        y_positive = y[test] == classes[1]
        baseline_auc[split_index] = _binary_auc_many(y_positive, decisions)
        rng = np.random.RandomState(int(permutation_seeds[split_index]))
        for channel in range(n_channels):
            permutations = np.stack([rng.permutation(len(test)) for _ in range(n_repeats)])
            shuffled_decisions = _permuted_decision_scores(
                X_test, decisions, cv_filters, channel, permutations)
            permuted_auc[split_index, channel] = _binary_auc_many(
                y_positive, shuffled_decisions).mean(axis=0)
        if progress is not None:
            progress(split_index + 1, n_splits)

    return dict(
        schema_version=SCHEMA_VERSION, model_description=MODEL_DESCRIPTION,
        patterns=patterns, filters=filters, standardized_filters=standardized_filters,
        intercepts=intercepts, classes=classes, positive_class=classes[1],
        times=times.copy(), ch_names=ch_names.copy(), n_trials=n_trials,
        baseline_auc=baseline_auc, permuted_auc=permuted_auc,
        delta_auc=baseline_auc[:, None, :] - permuted_auc,
        n_repeats=n_repeats, n_splits=n_splits, test_size=test_size,
        random_state=random_state, c_value=c_value, max_iter=max_iter,
        permutation_seeds=permutation_seeds,
        permutation_unit="heldout_trial_whole_channel_trajectory",
        pattern_definition="sample_covariance(X) @ raw_filter",
        filter_definition="standardized_coefficient / scaler_scale",
        full_fit_n_iter=full_fit_n_iter, cv_n_iter=cv_n_iter,
        full_fit_convergence_warning_counts=full_fit_convergence_count,
        cv_convergence_warning_counts=cv_convergence_count,
        convergence_warning_count=int(full_fit_convergence_count.sum() + cv_convergence_count.sum()),
    )
