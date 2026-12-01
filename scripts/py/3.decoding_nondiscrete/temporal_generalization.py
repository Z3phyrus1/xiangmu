"""Cross-validated same-lock temporal generalization and auditable persistence."""
import hashlib
import json
from pathlib import Path
import re
import tempfile
from time import perf_counter
import traceback
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from mne.decoding import GeneralizingEstimator
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import ShuffleSplit, StratifiedShuffleSplit

import common_settings as CS
import temporal_inputs as inputs

CATEGORY = "nondiscrete"
SCHEMA = "same-lock-temporal-generalization-v1"


class InsufficientData(ValueError):
    """A valid requested condition cannot support the specified CV analysis."""


def _validate_options(n_splits, test_size, n_jobs):
    if (isinstance(n_splits, bool) or not isinstance(n_splits, (int, np.integer))
            or n_splits < 1):
        raise ValueError("n_splits must be a positive integer")
    if (isinstance(n_jobs, bool) or not isinstance(n_jobs, (int, np.integer)) or n_jobs < 1):
        raise ValueError("n_jobs must be a positive integer")
    if not isinstance(test_size, (int, float, np.integer, np.floating)) or not np.isfinite(test_size) or not 0 < test_size < 1:
        raise ValueError("test_size must be between zero and one")


def _validate_input(X, y, times, scoring, n_splits, test_size, n_jobs, min_class_n):
    _validate_options(n_splits, test_size, n_jobs)
    X, y, times = np.asarray(X, dtype=float), np.asarray(y), np.asarray(times, dtype=float)
    if X.ndim != 3 or min(X.shape) < 1:
        raise ValueError("X must have nonempty trial, channel and time dimensions")
    if y.ndim != 1 or X.shape[0] != len(y):
        raise ValueError("One label is required per EEG trial")
    if times.ndim != 1 or X.shape[2] != len(times):
        raise ValueError("Time axis does not match the EEG samples")
    if not np.isfinite(X).all() or not np.isfinite(y).all() or not np.isfinite(times).all():
        raise ValueError("EEG, labels and time axes must be finite")
    if not np.all(np.diff(times) > 0):
        raise ValueError("Time axis must be strictly increasing")
    if scoring == "roc_auc":
        if not np.isin(y, [0, 1]).all():
            raise ValueError("ROC-AUC labels must use the original binary 0/1 coding")
        values, counts = np.unique(y, return_counts=True)
        if len(values) < 2 or counts.min() < min_class_n:
            raise InsufficientData("Insufficient class counts: %s; minimum=%d" %
                                   (dict(zip(values.tolist(), counts.tolist())), min_class_n))
        y = y.astype(int)
    elif scoring == "r2":
        if len(y) < 10 or len(np.unique(y)) < 3 or np.std(y) == 0:
            raise InsufficientData("Regression needs at least 10 trials and 3 distinct targets")
        y = y.astype(float)
    else:
        raise ValueError("Only source ROC-AUC classification and R2 regression are supported")
    return X, y, times


def _outer_splits(X, y, scoring, n_splits, test_size, random_state):
    cv_class = StratifiedShuffleSplit if scoring == "roc_auc" else ShuffleSplit
    cv = cv_class(n_splits=n_splits, test_size=test_size, random_state=random_state)
    try:
        splits = list(cv.split(X, y))
    except ValueError as error:
        raise InsufficientData("Cannot construct outer CV: %s" % error) from error
    for train, test in splits:
        if np.intersect1d(train, test).size:
            raise ValueError("Training and test trials overlap")
        if scoring == "roc_auc" and (np.unique(y[train]).size < 2 or np.unique(y[test]).size < 2):
            raise InsufficientData("Both outer training and test sets must contain both classes")
        if scoring == "r2" and (len(test) < 2 or np.std(y[test]) == 0 or np.std(y[train]) == 0):
            raise InsufficientData("R2 requires nonconstant targets in each outer split")
    return cv_class.__name__, splits


def run_temporal_decoding(X, y, times, estimator, n_splits=100, test_size=0.2,
                         random_state=12345, scoring="roc_auc", n_jobs=1,
                         min_class_n=2, condition_name="temporal generalization"):
    """Fit training-time models inside each outer split; test every held-out time."""
    X, y, times = _validate_input(X, y, times, scoring, n_splits, test_size, n_jobs, min_class_n)
    cv_kind, splits = _outer_splits(X, y, scoring, n_splits, test_size, random_state)
    scores = []
    start = perf_counter()
    print("[TG START] %s; trials=%d channels=%d times=%d splits=%d scoring=%s" %
          (condition_name, X.shape[0], X.shape[1], X.shape[2], n_splits, scoring), flush=True)
    for number, (train, test) in enumerate(splits, 1):
        before = perf_counter()
        print("[CV %d/%d] %s FIT; train=%d test=%d" %
              (number, n_splits, condition_name, len(train), len(test)), flush=True)
        decoder = GeneralizingEstimator(clone(estimator), scoring=scoring, n_jobs=n_jobs, verbose=False)
        decoder.fit(X[train], y[train])
        print("[CV %d/%d] SCORE; fit_seconds=%.1f" % (number, n_splits, perf_counter() - before), flush=True)
        matrix = np.asarray(decoder.score(X[test], y[test]), dtype=float)
        if matrix.shape != (len(times), len(times)) or not np.isfinite(matrix).all():
            raise ValueError("Invalid temporal-generalization score matrix")
        scores.append(matrix)
        elapsed = perf_counter() - start
        print("[CV %d/%d] DONE; elapsed_seconds=%.1f estimated_remaining_seconds=%.1f" %
              (number, n_splits, elapsed, elapsed / number * (n_splits - number)), flush=True)
    scores = np.stack(scores)
    return dict(scores_raw=scores, scores_mean=scores.mean(axis=0),
                scores_sem=(scores.std(axis=0, ddof=1) / np.sqrt(len(scores))
                            if len(scores) > 1 else np.zeros_like(scores[0])),
                train_times=times.copy(), test_times=times.copy(),
                train_indices=np.stack([pair[0] for pair in splits]),
                test_indices=np.stack([pair[1] for pair in splits]), cv_kind=cv_kind,
                diagonal_mean=np.diag(scores.mean(axis=0)))


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return "%s.%s" % (type(value).__module__, type(value).__name__)


def model_metadata(estimator, model_kind):
    """Retain source model parameters, with adaptive inner-fold count audited separately."""
    config, actual_inner_cv = [], None
    for name, step in estimator.steps:
        params = step.get_params(deep=False).copy()
        params.pop("random_state", None)  # Stored explicitly with the outer-CV seed.
        if model_kind == "nested_l1_logreg_cv" and "cv" in params:
            actual_inner_cv = int(params["cv"])
            params["cv"] = "adaptive_minority_training_count"
        config.append(dict(name=name, estimator=type(step).__module__ + "." + type(step).__name__,
                           parameters=_jsonable(params)))
    return json.dumps({"steps": config}, sort_keys=True, separators=(",", ":")), actual_inner_cv


def _input_fingerprint(X, y, times, keys):
    digest = hashlib.sha256()
    for array in (np.asarray(X, dtype=float), np.asarray(y, dtype=float), np.asarray(times, dtype=float)):
        array = np.ascontiguousarray(array)
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    digest.update(json.dumps(np.asarray(keys, dtype=str).tolist(), ensure_ascii=False).encode("utf-8"))
    return digest.hexdigest()


def atomic_save_npz(path, payload):
    """Replace both success and failure records atomically, without pickle objects."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {key: np.asarray(value) for key, value in payload.items()}
    objects = [key for key, array in arrays.items() if array.dtype.hasobject]
    if objects:
        raise ValueError("Object arrays are forbidden in result files: %s" % objects)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=str(path.parent), suffix=".npz", delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, **arrays)
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _identity(subject, spec):
    return {"schema": SCHEMA, "category": CATEGORY, "subject": subject,
            **{key: spec[key] for key in ("family", "condition", "lock", "target", "subset",
                                         "session_set", "scoring", "chance_level", "source", "model_kind")}}


def result_path(root, subject, spec):
    for value in (subject, spec["family"], spec["condition"]):
        if re.fullmatch(r"[A-Za-z0-9_]+", str(value)) is None:
            raise ValueError("Unsafe result identity: %r" % value)
    return Path(root) / subject / spec["family"] / (
        "%s_%s_temporal_generalization_%s.npz" % (subject, spec["condition"], CATEGORY))


def _prepare(subject, spec, loaded, n_splits, test_size, random_state, n_jobs):
    epochs, y = loaded["epochs"], np.asarray(loaded["labels"])
    if len(y) == 0:
        raise InsufficientData("No trials remain after selecting this condition")
    X, y, times = _validate_input(epochs.get_data(copy=False), y, epochs.times, spec["scoring"],
                                 n_splits, test_size, n_jobs, spec["min_class_n"])
    keys = np.asarray(loaded["trial_keys"], dtype=str)
    trial_indices = np.asarray(loaded["trial_indices"])
    if (keys.shape != y.shape or trial_indices.shape != y.shape or len(loaded["behavior"]) != len(y)
            or len(np.unique(keys)) != len(y) or np.any(np.char.strip(keys) == "")
            or trial_indices.dtype.kind not in "iu" or np.any(trial_indices < 0)
            or len(np.unique(trial_indices)) != len(y)):
        raise ValueError("Trial keys, original indices and behavior must identify every trial uniquely")
    estimator = inputs.make_estimator(spec, y, random_state, test_size)
    model_json, actual_inner_cv = model_metadata(estimator, spec["model_kind"])
    supplied = loaded.get("metadata", {})
    baseline = supplied.get("baseline", CS.S1_BASELINE_WINDOW)
    metadata = dict(_identity(subject, spec),
        label_definition=loaded["label_definition"],
        preprocessing_schema=supplied.get("preprocessing_schema", CS.PREPROCESSING_SCHEMA),
        baseline=np.asarray([] if baseline is None else baseline, dtype=float),
        baseline_applied=bool(supplied.get("baseline_applied", baseline is not None)),
        crop=np.asarray(supplied.get("crop", CS.LOCK_CONFIGS[spec["lock"]]["crop"]), dtype=float),
        resample_hz=float(supplied.get("resample_hz", CS.DEFAULT_RESAMPLE_HZ)),
        n_splits=n_splits, test_size=test_size, random_state=random_state, n_jobs=n_jobs,
        model_json=model_json, cv_kind="ShuffleSplit" if spec["scoring"] == "r2" else "StratifiedShuffleSplit",
        input_fingerprint=_input_fingerprint(X, y, times, keys), n_trials=len(y),
        labels=y, trial_keys=keys, trial_indices=trial_indices,
        behavior_sessions=np.asarray(loaded["behavior_sessions"], dtype=str),
        eeg_sessions=np.asarray(loaded["eeg_sessions"], dtype=str),
        input_metadata_json=json.dumps(_jsonable(supplied), sort_keys=True, ensure_ascii=False))
    metadata["subset_definition"] = supplied.get("subset_definition", spec["subset"])
    for key in ("difficulty_threshold", "abs2_filter_threshold", "crop_tolerance_s"):
        if key in supplied:
            metadata[key] = supplied[key]
    if actual_inner_cv is not None:
        metadata["actual_inner_cv"] = actual_inner_cv
    return X, y, times, estimator, metadata


def reusable_result(path, expected, times):
    if not Path(path).is_file():
        return False
    try:
        with Path(path).open("rb") as stream, np.load(stream, allow_pickle=False) as saved:
            if saved["status"].item() != "done":
                return False
            for key, value in expected.items():
                if key == "n_jobs":  # Parallelism does not change the analysis definition.
                    continue
                if key not in saved or not np.array_equal(saved[key], np.asarray(value)):
                    return False
            n = int(expected["n_splits"])
            raw = np.asarray(saved["scores_raw"], dtype=float)
            mean = np.asarray(saved["scores_mean"], dtype=float)
            if (raw.shape != (n, len(times), len(times)) or not np.isfinite(raw).all()
                    or not np.array_equal(saved["train_times"], times)
                    or not np.array_equal(saved["test_times"], times)
                    or mean.shape != (len(times), len(times)) or not np.isfinite(mean).all()
                    or not np.allclose(mean, raw.mean(axis=0), rtol=1e-7, atol=1e-10)):
                return False
            if expected["scoring"] == "roc_auc" and (np.any(raw < 0) or np.any(raw > 1)):
                return False
            sem = np.asarray(saved["scores_sem"], dtype=float)
            expected_sem = raw.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(raw[0])
            if (sem.shape != (len(times), len(times)) or not np.isfinite(sem).all()
                    or not np.allclose(sem, expected_sem, rtol=1e-7, atol=1e-10)):
                return False
            _, splits = _outer_splits(np.empty((len(expected["labels"]), 0)), expected["labels"],
                                     expected["scoring"], n, expected["test_size"], expected["random_state"])
            return (np.array_equal(saved["train_indices"], np.stack([pair[0] for pair in splits]))
                    and np.array_equal(saved["test_indices"], np.stack([pair[1] for pair in splits])))
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return False


def invalidate_result(path, figure, payload):
    """Keep a failure record and remove only this condition's obsolete artifacts."""
    atomic_save_npz(path, payload)
    for artifact in (Path(path).with_suffix(".csv"), Path(figure)):
        if artifact.is_file():
            artifact.unlink()


def plot_matrix(matrix, train_times, test_times, title, path, chance_level):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    span = max(0.05, float(np.max(np.abs(matrix - chance_level))))
    norm = TwoSlopeNorm(vmin=chance_level - span, vcenter=chance_level, vmax=chance_level + span)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    try:
        surface = ax.pcolormesh(test_times, train_times, matrix, shading="nearest", cmap="RdBu_r", norm=norm)
        ax.set(xlabel="Test time (s)", ylabel="Train time (s)", title=title)
        ax.axvline(0, color="black", linewidth=0.7, linestyle="--")
        ax.axhline(0, color="black", linewidth=0.7, linestyle="--")
        fig.colorbar(surface, ax=ax, label="R2" if chance_level == 0 else "ROC-AUC")
        fig.tight_layout()
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)


def run_subject(subject, families=None, conditions=None, result_root=None, figure_root=None,
                n_splits=None, test_size=None, random_state=None, n_jobs=1, overwrite=False):
    """Run independent conditions, retaining valid matches and invalidating failed reruns."""
    if re.fullmatch(r"sub\d+", str(subject)) is None:
        raise ValueError("subject must have the form sub79")
    specs = inputs.condition_catalog(families)
    if conditions is not None:
        if isinstance(conditions, str):
            conditions = [conditions]
        unknown = set(conditions).difference(spec["condition"] for spec in specs)
        if unknown:
            raise ValueError("Unknown requested conditions: %s" % sorted(unknown))
        specs = [spec for spec in specs if spec["condition"] in conditions]
    if not specs:
        raise ValueError("No temporal-generalization conditions selected")
    result_root = Path(result_root or Path(CS.RESULTS_ROOT) / ("cross_task_generalization_" + CATEGORY))
    figure_root = Path(figure_root or Path(CS.FIGURES_ROOT) / ("cross_task_generalization_" + CATEGORY))
    n_splits = CS.DEFAULT_N_SPLITS if n_splits is None else n_splits
    test_size = CS.DEFAULT_TEST_SIZE if test_size is None else test_size
    base_seed = CS.DEFAULT_RANDOM_STATE if random_state is None else random_state
    _validate_options(n_splits, test_size, n_jobs)
    if (isinstance(base_seed, bool) or not isinstance(base_seed, (int, np.integer))
            or base_seed < 0 or base_seed + max(spec["seed_offset"] for spec in specs) >= 2 ** 32):
        raise ValueError("random_state plus condition offsets must fit an unsigned 32-bit seed")
    cache, records = {}, []
    counts = dict(done=0, reused=0, skipped=0, error=0, outputs=[])
    for spec in specs:
        path = result_path(result_root, subject, spec)
        figure = figure_root / subject / spec["family"] / (path.stem + ".png")
        seed = base_seed + spec["seed_offset"]
        print("[LOAD] %s %s/%s" % (subject, spec["family"], spec["condition"]), flush=True)
        before = perf_counter()
        try:
            loaded = inputs.load_condition(subject, spec, cache=cache)
            X, y, times, estimator, metadata = _prepare(subject, spec, loaded, n_splits, test_size, seed, n_jobs)
            if not overwrite and reusable_result(path, metadata, times):
                print("[REUSE] %s" % path, flush=True)
                status, message = "reused", "Existing result matches data, labels, model and CV"
            else:
                # Mark this request pending before fitting, so interruptions cannot leave an old success.
                invalidate_result(path, figure, dict(_identity(subject, spec), status="error", message="Run interrupted before completion"))
                result = run_temporal_decoding(X, y, times, estimator,
                    n_splits=n_splits, test_size=test_size, random_state=seed,
                    scoring=spec["scoring"], n_jobs=n_jobs, min_class_n=spec["min_class_n"],
                    condition_name="%s %s/%s" % (subject, spec["family"], spec["condition"]))
                behavior = loaded["behavior"].copy()
                behavior["temporal_label"] = y
                behavior["temporal_trial_index"] = metadata["trial_indices"]
                behavior["temporal_trial_key"] = metadata["trial_keys"]
                behavior.to_csv(path.with_suffix(".csv"), index=False, encoding="utf-8-sig")
                plot_matrix(result["scores_mean"], times, times,
                            "%s %s %s" % (subject, spec["family"], spec["condition"]),
                            figure, spec["chance_level"])
                atomic_save_npz(path, dict(metadata, **result, status="done", message="success"))
                status, message = "done", "success"
                print("[SAVE] %s; seconds=%.1f" % (path, perf_counter() - before), flush=True)
        except (InsufficientData, getattr(inputs, "InsufficientCondition", InsufficientData)) as error:
            status, message = "skipped", str(error)
            invalidate_result(path, figure, dict(_identity(subject, spec), status=status, message=message))
            print("[SKIP] %s: %s" % (spec["condition"], message), flush=True)
        except KeyboardInterrupt:
            invalidate_result(path, figure, dict(_identity(subject, spec), status="error",
                                                message="Interrupted by KeyboardInterrupt"))
            raise
        except Exception as error:
            status, message = "error", repr(error)
            invalidate_result(path, figure, dict(_identity(subject, spec), status=status, message=message))
            print("[ERROR] %s: %s\n%s" % (spec["condition"], message, traceback.format_exc()), flush=True)
        counts[status] += 1
        counts["outputs"].append(str(path))
        records.append(dict(subject=subject, family=spec["family"], condition=spec["condition"],
                            status=status, message=message, seconds=perf_counter() - before, file=str(path)))
    frame = pd.DataFrame(records)
    for family, rows in frame.groupby("family", sort=False):
        folder = result_root / subject / family
        folder.mkdir(parents=True, exist_ok=True)
        rows.to_csv(folder / ("%s_%s_temporal_status_%s.csv" % (subject, family, CATEGORY)),
                    index=False, encoding="utf-8-sig")
    print("FINISHED subject=%s done=%d reused=%d skipped=%d error=%d" %
          (subject, counts["done"], counts["reused"], counts["skipped"], counts["error"]), flush=True)
    return counts
