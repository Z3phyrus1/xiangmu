"""Condition and input adapters for the active same-lock decoding analyses.

Each condition owns its requested label validation. EEG is paired to the full
within-session behavior by saved v2 trial IDs before any behavioral subset is
applied. ``trial_indices`` address that full behavior table, including trials
that were subsequently excluded from the EEG or the requested subset.
"""
import importlib.util
from pathlib import Path
import re

import mne
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common_settings as CS
import utils
from analysis_layout import SOURCE_FILES as _SOURCE_FILES

CATEGORY = "nondiscrete"
FAMILIES = ("standard", "sliding_all", "confidence_by_difficulty", "session_compare",
            "session_legacy", "confidence_conditioned", "confidence_distance", "gateabs2")
_MODULES = {}
_SOURCE_IDENTIFIERS = {
    "standard": "3.0.server_single_subject_decoding_all.py",
    "session": "8.0.server_single_subject_decoding_session_compare.py",
    "conditioned": "10.0.single_subject_confidence_conditioned_auc.py",
    "distance": "17.0.server_single_subject_sliding_confidence_distance.py",
    "gate": "19.0.decoding_sliding_gateabs2.py",
}


class InsufficientCondition(ValueError):
    """A valid selection has no trials and can be audited as skipped."""


def _source_module(name):
    """Import source helpers once, without running their command-line entrypoints."""
    if name not in _MODULES:
        path = Path(__file__).resolve().parent / _SOURCE_FILES[name]
        module_spec = importlib.util.spec_from_file_location(
            "temporal_source_%s_%s" % (CATEGORY, name), str(path))
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        _MODULES[name] = module
    return _MODULES[name]


def _label_definition(target, family=None):
    if family in ("session_compare", "session_legacy") and target in ("w1", "confidence2"):
        column = "abs2" if target == "confidence2" else "abs1"
        return column + " >= fit_par first valid subject w1"
    if target == "w1":
        return "abs1 >= sub2.w1"
    if target == "confidence2":
        return "abs2 >= sub2.w1"
    if target.endswith("_minus_w1"):
        return target[:-len("_minus_w1")] + " - sub2.w1"
    if target in ("r1", "r2"):
        return target + ": left=0, right=1"
    return target


def condition_catalog(families=None):
    """Return fresh specifications for every active condition in the selection."""
    chosen = FAMILIES if families is None else tuple(families)
    if isinstance(families, str) or len(set(chosen)) != len(chosen):
        raise ValueError("families must be a sequence of distinct family names")
    unknown = set(chosen).difference(FAMILIES)
    if unknown:
        raise ValueError("Unknown temporal families: %s" % sorted(unknown))
    rows = []

    def add(family, lock, target, subset="all", stage="all", seed=0):
        session_family = family in ("session_compare", "session_legacy")
        regression = family == "confidence_distance"
        source_key = ("session" if session_family else "distance" if regression else
                      "conditioned" if family == "confidence_conditioned" else
                      "gate" if family == "gateabs2" else "standard")
        model = ("session_logreg" if session_family else "ridge" if regression else
                 "nested_l1_logreg_cv" if family == "gateabs2" else "fixed_logreg")
        min_class_n = (0 if regression else 4 if session_family else
                       5 if family == "confidence_conditioned" else
                       3 if family == "gateabs2" else 2)
        rows.append(dict(family=family, lock=lock, target=target, subset=subset,
                         session_set=stage, condition="%s_%s_%s_%s" % (lock, target, subset, stage),
                         seed_offset=seed, scoring="r2" if regression else "roc_auc",
                         chance_level=0. if regression else .5, model_kind=model,
                         min_class_n=min_class_n, source=_SOURCE_IDENTIFIERS[source_key],
                         label_definition=_label_definition(target, family)))

    for family in chosen:
        if family == "standard":
            for lock in ("s1", "r1", "s2"):
                for target in ("acc1", "acc2", "w1"):
                    add(family, lock, target)
        elif family == "sliding_all":
            for lock, offset in (("s1", 2000), ("r1", 0), ("s2", 1000)):
                for target in ("acc1", "acc2", "w1", "r2" if lock == "s2" else "r1"):
                    add(family, lock, target, seed=offset)
                for subset in ("correct_acc1", "correct_acc2"):
                    add(family, lock, "w1", subset, seed=offset)
        elif family == "confidence_by_difficulty":
            for lock, offset in (("r1", 0), ("s2", 1000)):
                for subset in ("all", "easy", "hard"):
                    add(family, lock, "w1", subset, seed=offset)
        elif family == "session_compare":
            for stage in ("early", "late"):
                for lock in ("s1", "r1", "s2"):
                    for target in ("acc1", "acc2", "w1"):
                        add(family, lock, target, stage=stage)
        elif family == "session_legacy":
            for stage in ("early", "late"):
                for lock, accuracy, confidence in (("r1", "acc1", "w1"), ("s2", "acc2", "confidence2")):
                    add(family, lock, accuracy, stage=stage)
                    for subset in ("all", "correct_" + accuracy):
                        add(family, lock, confidence, subset, stage)
        elif family == "confidence_conditioned":
            for lock, offset in (("s1", 2000), ("r1", 0), ("s2", 1000)):
                for index, target in enumerate(("acc1", "acc2")):
                    for subset, extra in (("low", 0), ("high", 100)):
                        add(family, lock, target, subset, seed=offset + index * 10000 + extra)
        elif family == "confidence_distance":
            for lock, target, offset in (("r1", "abs1_minus_w1", 0), ("r1", "s1_minus_w1", 100),
                                         ("s2", "abs2_minus_w1", 1000), ("s2", "s2_minus_w1", 1100)):
                add(family, lock, target, seed=offset)
        elif family == "gateabs2":
            for lock in ("s1", "r1", "s2"):
                for target in ("acc1", "acc2", "w1"):
                    add(family, lock, target, "abs2_gt1")
    return rows


def _cached(cache, key, loader):
    if key not in cache:
        # Failed label/file reads must not poison other conditions.
        cache[key] = loader()
    return cache[key]


def _validate_spec(spec):
    if not isinstance(spec, dict) or spec.get("family") not in FAMILIES:
        raise ValueError("Unknown temporal condition family")
    if not any(all(spec.get(key) == value for key, value in row.items())
               for row in condition_catalog([spec["family"]])):
        raise ValueError("Unknown or inconsistent temporal condition specification")


def _numeric(frame, column):
    if column not in frame:
        raise RuntimeError("Missing requested behavior column: %s" % column)
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise RuntimeError("Nonfinite or invalid requested behavior column: %s" % column)
    return values


def _common_behavior(subject, cache):
    path = Path(CS.BEHAVIOR_DIR) / CS.BEHAVIOR_FILENAME
    frame = _cached(cache, ("behavior", str(path)), lambda: utils.read_behavior(path))
    sessions = utils.get_behavior_sessions_for_subject(frame, int(subject[3:]))
    behavior = utils.get_behavior_blocks_by_sessions(frame, int(subject[3:]), sessions)
    behavior["_temporal_trial_index"] = np.arange(len(behavior), dtype=int)
    blocks = [behavior.loc[behavior.id_sess.astype(str).eq(str(s))].copy() for s in sessions]
    return blocks, sessions, utils.behavior_sessions_to_eeg_sessions(sessions)


def _session_behavior(subject, spec, cache):
    source = _source_module("session")
    path = Path(source.BEHAVIOR_PATH)
    frame = _cached(cache, ("data_nu", str(path)), lambda: source.read_data_nu(path))
    sessions, eeg_sessions = source.session_set_to_sessions(spec["session_set"])
    selected = frame.loc[frame.id.eq(int(subject[3:])) & frame.session.isin(sessions)]
    key_columns = ["id", "session", "id_sess", "block", "trial"]
    if selected.duplicated(key_columns + ["decision"]).any():
        raise utils.TrialAlignmentError("Duplicate behavior decision rows")
    # Request no labels at pivot time: validation belongs to this condition's
    # final subset, so an unavailable other target cannot remove trials.
    behavior = source.data_nu_to_wide_trials(frame, subject, sessions, required_columns=())
    full_keys = frame.loc[frame.id.eq(int(subject[3:])) & frame.decision.isin([1, 2]), key_columns]
    full_keys = full_keys.drop_duplicates().sort_values(["session", "block", "trial"]).reset_index(drop=True)
    full_keys["_temporal_trial_index"] = np.arange(len(full_keys), dtype=int)
    behavior = behavior.merge(full_keys, on=key_columns, how="left", validate="one_to_one", sort=False)
    blocks = [behavior.loc[behavior.session.eq(s)].copy() for s in sessions]
    return blocks, sessions, eeg_sessions


def _validate_provenance(subject, spec, epochs, behavior):
    md = epochs.metadata
    if len(epochs) != len(behavior) or md is None:
        raise utils.TrialAlignmentError("Epoch/behavior pairing is incomplete")
    if "lock" in md and not md.lock.eq(spec["lock"]).all():
        raise utils.TrialAlignmentError("Wrong EEG lock metadata for %s" % spec["lock"])
    if "subject" in md and not md.subject.eq(subject).all():
        raise utils.TrialAlignmentError("EEG/behavior subject mismatch")
    if "session" in md:
        expected = behavior["_eeg_session"].str.replace("sess", "", regex=False).astype(int)
        if not np.array_equal(pd.to_numeric(md.session, errors="coerce"), expected):
            raise utils.TrialAlignmentError("EEG/behavior session metadata mismatch")
    if "recording" not in md or md.recording.isna().any():
        raise utils.TrialAlignmentError("Missing EEG recording provenance")
    keys = md.trial_key
    if keys.isna().any() or keys.astype(str).str.strip().eq("").any() or keys.duplicated().any():
        raise utils.TrialAlignmentError("Missing or duplicate EEG trial keys")
    if not np.array_equal(keys.astype(str), behavior["_epoch_trial_key"]):
        raise utils.TrialAlignmentError("EEG/behavior trial keys differ")


def _validate_source_windows(subject_dir, request, eeg_sessions):
    """Check native FIF bounds without loading samples or applying a baseline.

    MNE resampling may remove the final endpoint when rounding the output sample
    count. Coverage must therefore be established on each original recording,
    before the source reader performs its unchanged crop/resample operations.
    """
    window = np.asarray(request["crop"], dtype=float)
    if window.shape != (2,) or not np.isfinite(window).all() or window[0] >= window[1]:
        raise utils.TrialAlignmentError("Invalid requested EEG crop window")
    candidates = list(Path(subject_dir).glob(request["epoch_pattern"]))
    max_tolerance = 0.
    for session in eeg_sessions:
        files = [path for path in candidates if utils.file_has_exact_session(str(path), session)]
        if len(files) != 1:
            raise utils.TrialAlignmentError(
                "%s: expected one %s, got %d" % (session, request["epoch_pattern"], len(files)))
        header = mne.read_epochs(str(files[0]), preload=False, verbose=False)
        tolerance = .51 / float(header.info["sfreq"])
        max_tolerance = max(max_tolerance, tolerance)
        if window[0] < header.tmin - tolerance or window[1] > header.tmax + tolerance:
            raise utils.TrialAlignmentError(
                "%s: requested window %s outside native epoch window [%s, %s]"
                % (session, window, header.tmin, header.tmax))
    return max_tolerance


def _load_base(subject, spec, cache):
    session_family = spec["family"] in ("session_compare", "session_legacy")
    if session_family:
        source = _source_module("session")
        root = Path(source.EEG_ROOT)
        behavior_path = Path(source.BEHAVIOR_PATH)
    else:
        root = Path(CS.CLEAN_EEG_ROOT)
        behavior_path = Path(CS.BEHAVIOR_DIR) / CS.BEHAVIOR_FILENAME
    request = dict(CS.LOCK_CONFIGS[spec["lock"]])
    if spec["family"] == "session_legacy":
        source = _source_module("session")
        request.update(baseline=source.DEFAULT_BASELINE,
                       crop=(source.DEFAULT_CROP_TMIN, source.DEFAULT_CROP_TMAX),
                       resample_hz=source.DEFAULT_RESAMPLE_HZ)
    key = ("epochs", subject, str(root), str(behavior_path), spec["lock"],
           spec["session_set"], repr(request), session_family)

    def load():
        blocks, sessions, eeg_sessions = (_session_behavior(subject, spec, cache) if session_family
                                         else _common_behavior(subject, cache))
        crop_tolerance = _validate_source_windows(root / subject, request, eeg_sessions)
        try:
            epochs, behavior = utils.read_selected_session_epochs(root / subject, request, blocks, eeg_sessions)
        except ValueError as error:
            raise utils.TrialAlignmentError("Incompatible EEG windows/provenance: %s" % error) from error
        _validate_provenance(subject, spec, epochs, behavior)
        return epochs, behavior, np.asarray(sessions), np.asarray(eeg_sessions, dtype=str), crop_tolerance

    epochs, behavior, sessions, eeg_sessions, crop_tolerance = _cached(cache, key, load)
    metadata = dict(baseline=np.asarray([] if request["baseline"] is None else request["baseline"], dtype=float),
                    baseline_applied=request["baseline"] is not None,
                    crop=np.asarray(request["crop"], dtype=float), crop_tolerance_s=float(crop_tolerance),
                    resample_hz=float(request["resample_hz"]),
                    preprocessing_schema=CS.PREPROCESSING_SCHEMA, source=spec["source"],
                    behavior_source=str(behavior_path))
    return epochs.copy(), behavior.copy(), sessions.copy(), eeg_sessions.copy(), metadata


def _w1(subject, spec, cache):
    if spec["family"] in ("session_compare", "session_legacy"):
        source = _source_module("session")
        path = Path(source.FIT_PAR_PATH)
        value = _cached(cache, ("session_w1", subject, str(path)),
                        lambda: source.get_subject_w1(source.read_fit_par(path), subject))
    else:
        path = Path(CS.BEHAVIOR_DIR) / CS.FIT_PAR_FILENAME
        value = _cached(cache, ("w1", subject, str(path), CS.FIT_PAR_MODEL),
                        lambda: utils.get_subject_w1(utils.read_fit_par(path), int(subject[3:]), CS.FIT_PAR_MODEL))
    if not np.isfinite(value):
        raise RuntimeError("Requested w1 must be finite")
    return float(value)


def _direction(subject, frame, target, cache):
    path = Path(CS.BEHAVIOR_DIR) / CS.DIRECTION_BEHAVIOR_FILENAME
    if not path.exists():
        return utils.get_behavior_binary_label(frame, target)
    direction = _cached(cache, ("direction", str(path)), lambda: utils.read_behavior(path))
    direction = direction.loc[pd.to_numeric(direction.id, errors="coerce").eq(int(subject[3:]))].copy()
    keys = ["id_sess", "block", "trial"]
    if not set(keys + [target]).issubset(direction) or not set(keys).issubset(frame):
        raise utils.TrialAlignmentError("Direction source requires session/block/trial keys and requested label")
    left = frame[keys].copy()
    for table in (left, direction):
        table["id_sess"] = table["id_sess"].astype(str)
        for column in ("block", "trial"):
            table[column] = pd.to_numeric(table[column], errors="raise")
    if direction.duplicated(keys).any() or left.duplicated(keys).any():
        raise utils.TrialAlignmentError("Duplicate direction trial keys")
    joined = left.merge(direction[keys + [target]], on=keys, how="left", sort=False,
                        validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise utils.TrialAlignmentError("Direction source is missing EEG-matched trial keys")
    return utils.get_behavior_binary_label(joined, target)


def load_condition(subject, spec, cache=None):
    """Load one condition, preserving its labels, subsets, source, and preprocessing."""
    if re.fullmatch(r"sub\d+", str(subject)) is None:
        raise ValueError("subject must have the form sub79")
    _validate_spec(spec)
    cache = {} if cache is None else cache
    epochs, behavior, sessions, eeg_sessions, metadata = _load_base(subject, spec, cache)
    subset, target = spec["subset"], spec["target"]
    metadata["subset_definition"] = "all EEG-matched trials; no additional behavioral filter"
    mask = np.ones(len(behavior), dtype=bool)
    if subset.startswith("correct_"):
        column = subset[len("correct_"):]
        mask = utils.get_behavior_accuracy_label(behavior, column).astype(bool)
        metadata["subset_definition"] = column + " == 1"
    elif subset in ("low", "high"):
        confidence = (_numeric(behavior, "abs1") >= _w1(subject, spec, cache))
        mask = confidence if subset == "high" else ~confidence
        metadata["subset_definition"] = "abs1 >= sub2.w1" if subset == "high" else "abs1 < sub2.w1"
    elif subset in ("easy", "hard"):
        threshold = float(CS.DIFFICULTY_THRESHOLD)
        hard = _numeric(behavior, "abs1") > threshold
        mask = hard if subset == "hard" else ~hard
        metadata["difficulty_threshold"] = threshold
        metadata["subset_definition"] = "abs1 %s %g" % (">" if subset == "hard" else "<=", threshold)
    elif subset == "abs2_gt1":
        threshold = float(_source_module("gate").ABS2_FILTER_THRESHOLD)
        mask = _numeric(behavior, "abs2") > threshold
        metadata["abs2_filter_threshold"] = threshold
        metadata["subset_definition"] = "abs2 > %g" % threshold
    if target in ("w1", "confidence2") or target.endswith("_minus_w1") or subset in ("low", "high"):
        metadata["w1_source"] = ("fit_par first valid subject row (8.0)"
                                 if spec["family"] in ("session_compare", "session_legacy")
                                 else "fit_par model == %s" % CS.FIT_PAR_MODEL)
    selected = np.flatnonzero(mask)
    if not len(selected):
        raise InsufficientCondition("No trials remain for condition %s" % spec["condition"])
    epochs = epochs[selected]
    behavior = behavior.iloc[selected].copy().reset_index(drop=True)
    if target in ("acc1", "acc2"):
        labels = utils.get_behavior_accuracy_label(behavior, target)
    elif target in ("r1", "r2"):
        labels = _direction(subject, behavior, target, cache)
    elif target in ("w1", "confidence2"):
        column = "abs2" if target == "confidence2" else "abs1"
        labels = (_numeric(behavior, column) >= _w1(subject, spec, cache)).astype(int)
    elif target.endswith("_minus_w1"):
        column = target[:-len("_minus_w1")]
        values = (np.abs(_numeric(behavior, "s2")) if column == "abs2" and column not in behavior
                  else _numeric(behavior, column))
        labels = values - _w1(subject, spec, cache)
    else:
        raise ValueError("Unknown temporal target: %s" % target)
    if not np.isfinite(labels).all():
        raise RuntimeError("Requested labels are not finite")
    return dict(epochs=epochs, labels=np.asarray(labels),
                trial_indices=behavior["_temporal_trial_index"].to_numpy(dtype=int),
                trial_keys=behavior["_epoch_trial_key"].to_numpy(dtype=str), behavior=behavior,
                behavior_sessions=sessions, eeg_sessions=eeg_sessions,
                label_definition=_label_definition(target, spec["family"]), metadata=metadata)


def make_estimator(spec, labels, random_state, test_size):
    """Build the unfitted source estimator; outer-CV callers clone this pipeline."""
    _validate_spec(spec)
    kind = spec["model_kind"]
    if kind == "fixed_logreg":
        return utils.make_fixed_logreg_classifier(random_state=random_state,
            c_value=float(CS.DEFAULT_LOGREG_C), max_iter=int(CS.DEFAULT_MAX_ITER))
    if kind == "session_logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(
            solver="liblinear", max_iter=1000, random_state=random_state))
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=_source_module("distance").RIDGE_ALPHA))
    if kind == "nested_l1_logreg_cv":
        return _source_module("gate").make_classifier(random_state, labels, test_size=test_size)
    raise ValueError("Unknown temporal model kind: %s" % kind)
