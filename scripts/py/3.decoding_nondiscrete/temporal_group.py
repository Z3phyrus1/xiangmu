"""Strict subject-level, same-lock temporal generalization group statistics.

Each subject contributes one CV-averaged matrix. Correction covers the 2D time
grid within each test, not across conditions. Imports never create directories.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from mne.stats import combine_adjacency, permutation_cluster_1samp_test

import common_settings as CS
import utils

CATEGORY = "nondiscrete"
SCHEMA = "same-lock-temporal-generalization-v1"
INPUT_ROOT = Path(CS.RESULTS_ROOT) / ("cross_task_generalization_" + CATEGORY)
RESULT_ROOT = Path(CS.RESULTS_ROOT) / ("group_cross_task_generalization_" + CATEGORY)
FIGURE_ROOT = Path(CS.FIGURES_ROOT) / ("group_cross_task_generalization_" + CATEGORY)
IDENTITY_KEYS = ("family", "condition", "lock", "target", "subset", "session_set")
MATCH_KEYS = IDENTITY_KEYS + ("category", "scoring", "chance_level", "label_definition",
    "source", "model_kind", "model_json", "preprocessing_schema", "baseline", "crop",
    "baseline_applied", "resample_hz", "n_splits", "test_size", "random_state", "cv_kind")
EXCLUSION_COLUMNS = ("subject", "file", "status", "reason")
OPTIONAL_MATCH_KEYS = ("subset_definition", "difficulty_threshold", "abs2_filter_threshold")


def _sort_subject(value):
    return tuple((0, int(part)) if part.isdigit() else (1, part)
                 for part in re.split(r"(\d+)", str(value)))


def _scalar(bundle, key):
    if key not in bundle:
        raise ValueError("Missing required field: " + key)
    value = np.asarray(bundle[key])
    if value.ndim != 0:
        raise ValueError(key + " must be a scalar")
    return value.item()


def _finite_array(bundle, key):
    value = np.asarray(bundle[key], dtype=float)
    if not np.isfinite(value).all():
        raise ValueError(key + " contains nonfinite values")
    return value


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _equal(left, right):
    return np.array_equal(np.asarray(left), np.asarray(right))


def _validate_stat_options(n_permutations, n_jobs, random_state, min_subjects=2):
    for name, value, minimum in (("n_permutations", n_permutations, 2),
                                  ("n_jobs", n_jobs, 1), ("min_subjects", min_subjects, 2),
                                  ("random_state", random_state, 0)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError("%s must be an integer >= %d" % (name, minimum))
    if random_state >= 2 ** 32:
        raise ValueError("random_state must be below 2**32")


def _label_equal(left, right, target):
    if target == "w1":
        return utils.confidence_auc_partition_rule(left) == utils.confidence_auc_partition_rule(right)
    return _equal(left, right)


def _validate_confidence_subset(metadata, spec):
    if spec.get("subset") in ("high", "low"):
        expected = "abs1 >= sub2.w1" if spec["subset"] == "high" else "abs1 < sub2.w1"
        if metadata.get("subset_definition") != expected:
            raise ValueError("Legacy or missing confidence subset direction: explicitly remap conditions or rerun")
    if spec.get("target") == "confidence2" and not str(metadata.get("label_definition", "")).startswith("abs2 >= "):
        raise ValueError("Legacy confidence2 labels require rerunning the explicit abs2 target")


def _metadata_differences(left, right, paired=False):
    ignored = {"condition", "subset", "session_set", "random_state", "label_definition"} if paired else set()
    if paired:
        ignored.add("subset_definition")
    return [key for key in MATCH_KEYS + OPTIONAL_MATCH_KEYS
            if key not in ignored and not (_label_equal(left.get(key), right.get(key), left.get("target"))
                if key == "label_definition" else _equal(left.get(key), right.get(key)))]


def _subject_names(input_root, subjects):
    if subjects is None:
        return sorted([path.name for path in input_root.iterdir() if path.is_dir() and not path.name.startswith(".")], key=_sort_subject) if input_root.is_dir() else []
    values = [subjects] if isinstance(subjects, str) else list(subjects)
    if len(set(values)) != len(values):
        raise ValueError("Duplicate subject selections would double-count observations")
    if any(not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) for name in values):
        raise ValueError("Subjects must be unique safe folder names")
    return sorted(values, key=_sort_subject)


def _inventory(input_root):
    """Index identities globally so copies cannot silently count twice."""
    identities = {}
    if input_root.is_dir():
        for path in sorted(input_root.rglob("*.npz")):
            try:
                with path.open("rb") as stream, np.load(stream, allow_pickle=False) as saved:
                    identity = tuple(str(_scalar(saved, key)) for key in ("subject", "family", "condition"))
                identities.setdefault(identity, []).append(path)
            except Exception:
                continue  # Invalid canonical files are still read and audited below.
    return identities


def _read_subject(path, subject, spec):
    with path.open("rb") as stream, np.load(stream, allow_pickle=False) as saved:
        if _scalar(saved, "schema") != SCHEMA:
            raise ValueError("Unsupported temporal generalization schema")
        if _scalar(saved, "category") != CATEGORY:
            raise ValueError("Category does not match " + CATEGORY)
        if _scalar(saved, "subject") != subject:
            raise ValueError("Subject identity does not match expected folder")
        for key in IDENTITY_KEYS:
            if _scalar(saved, key) != spec[key]:
                raise ValueError("Condition identity mismatch: " + key)
        status = str(_scalar(saved, "status"))
        if status != "done":
            if status not in ("skipped", "error"):
                raise ValueError("Unsupported status: " + status)
            reason = str(_scalar(saved, "reason")) if "reason" in saved else str(_scalar(saved, "message"))
            return None, None, None, status, reason
        missing = [key for key in ("scores_raw", "scores_mean", "scores_sem", "labels", "trial_keys",
                   "trial_indices", "train_indices", "test_indices", "train_times", "test_times") if key not in saved]
        if missing:
            raise ValueError("Missing required arrays: " + ", ".join(missing))
        metadata = {key: _scalar(saved, key) for key in MATCH_KEYS if key not in ("baseline", "crop", "baseline_applied")}
        metadata.update({key: _scalar(saved, key) for key in OPTIONAL_MATCH_KEYS if key in saved})
        _validate_confidence_subset(metadata, spec)
        for key in ("difficulty_threshold", "abs2_filter_threshold"):
            if key in metadata and not np.isfinite(metadata[key]):
                raise ValueError("Nonfinite filter threshold: " + key)
        metadata["baseline"] = _finite_array(saved, "baseline")
        metadata["crop"] = _finite_array(saved, "crop")
        baseline = metadata["baseline"]
        metadata["baseline_applied"] = bool(_scalar(saved, "baseline_applied")) if "baseline_applied" in saved else baseline.size > 0
        if baseline.shape not in ((0,), (2,)) or (baseline.size and baseline[0] >= baseline[1]):
            raise ValueError("Invalid baseline window")
        if metadata["baseline_applied"] != bool(baseline.size):
            raise ValueError("baseline_applied is inconsistent with baseline")
        crop = metadata["crop"]
        if crop.shape != (2,) or crop[0] >= crop[1]:
            raise ValueError("Invalid crop window")
        for key in ("scoring", "chance_level", "label_definition", "model_kind", "source"):
            if key in spec and not (_label_equal(metadata[key], spec[key], spec.get("target"))
                    if key == "label_definition" else _equal(metadata[key], spec[key])):
                raise ValueError("Expected target/configuration mismatch: " + key)
        if metadata["scoring"] not in ("roc_auc", "r2"):
            raise ValueError("Unsupported scoring")
        if not np.isfinite(metadata["chance_level"]) or metadata["chance_level"] != (.5 if metadata["scoring"] == "roc_auc" else 0.):
            raise ValueError("Invalid chance level for scoring")
        if not str(metadata["preprocessing_schema"]).strip() or not str(metadata["label_definition"]).strip():
            raise ValueError("Empty preprocessing or label definition")
        parsed_model = json.loads(metadata["model_json"])
        if not isinstance(parsed_model, dict) or not parsed_model:
            raise ValueError("model_json must describe estimator parameters")
        metadata["model_json"] = _json(parsed_model)
        n_splits = metadata["n_splits"]
        if not isinstance(n_splits, (int, np.integer)) or n_splits < 1:
            raise ValueError("Invalid n_splits")
        if not isinstance(metadata["random_state"], (int, np.integer)):
            raise ValueError("Invalid random_state")
        if not np.isfinite(metadata["resample_hz"]) or metadata["resample_hz"] <= 0 or not 0 < metadata["test_size"] < 1:
            raise ValueError("Invalid sampling or split configuration")
        if metadata["cv_kind"] != ("StratifiedShuffleSplit" if metadata["scoring"] == "roc_auc" else "ShuffleSplit"):
            raise ValueError("CV kind is inconsistent with scoring")
        times = {key: _finite_array(saved, key) for key in ("train_times", "test_times")}
        for key, axis in times.items():
            if axis.ndim != 1 or axis.size < 1 or np.any(np.diff(axis) <= 0):
                raise ValueError(key + " must be a finite increasing time axis")
        if not np.array_equal(times["train_times"], times["test_times"]):
            raise ValueError("Same-lock training and testing time axes differ")
        shape = (times["train_times"].size, times["test_times"].size)
        # MNE crops to the native sample grid before resampling. For example,
        # -0.42 s becomes -108/256 s, so the actual saved axis can extend just
        # beyond the nominal crop. Native precision is individual metadata;
        # aggregation still requires exactly matching actual time axes below.
        crop_tolerance = (float(_scalar(saved, "crop_tolerance_s")) if "crop_tolerance_s" in saved
                          else .51 / metadata["resample_hz"])
        if not np.isfinite(crop_tolerance) or crop_tolerance < 0:
            raise ValueError("crop_tolerance_s must be finite and nonnegative")
        if (times["train_times"][0] < crop[0] - crop_tolerance - 1e-12
                or times["train_times"][-1] > crop[1] + crop_tolerance + 1e-12):
            raise ValueError("Time axis falls outside saved crop")
        mean, raw, sem = [_finite_array(saved, key) for key in ("scores_mean", "scores_raw", "scores_sem")]
        if mean.shape != shape or sem.shape != shape or raw.shape != (n_splits,) + shape:
            raise ValueError("Score shape does not match CV count and training/testing axes")
        if metadata["scoring"] == "roc_auc" and (np.any(raw < 0) or np.any(raw > 1)):
            raise ValueError("AUC scores must lie in [0, 1]")
        expected_sem = raw.std(axis=0, ddof=1) / np.sqrt(n_splits) if n_splits > 1 else np.zeros(shape)
        if not np.allclose(raw.mean(axis=0), mean, rtol=1e-7, atol=1e-10) or not np.allclose(sem, expected_sem, rtol=1e-7, atol=1e-10):
            raise ValueError("Saved CV mean/SEM do not agree with raw scores")
        labels = _finite_array(saved, "labels")
        if labels.ndim != 1 or not labels.size:
            raise ValueError("Invalid target labels")
        if metadata["scoring"] == "roc_auc" and not np.array_equal(np.unique(labels), [0., 1.]):
            raise ValueError("AUC target labels must contain both binary classes")
        if metadata["scoring"] == "r2" and np.unique(labels).size < 2:
            raise ValueError("Regression target must have nonzero variance")
        n_trials = labels.size
        if "n_trials" in saved and _scalar(saved, "n_trials") != n_trials:
            raise ValueError("n_trials does not match labels")
        keys = np.asarray(saved["trial_keys"])
        original_indices = np.asarray(saved["trial_indices"])
        if keys.shape != labels.shape or keys.dtype.kind not in "US" or len(np.unique(keys)) != n_trials or np.any(np.char.str_len(keys) == 0):
            raise ValueError("Trial keys must be unique nonempty strings matching labels")
        if original_indices.shape != labels.shape or original_indices.dtype.kind not in "iu" or np.any(original_indices < 0) or np.unique(original_indices).size != n_trials:
            raise ValueError("Invalid selected original trial indices")
        train, test = [np.asarray(saved[key]) for key in ("train_indices", "test_indices")]
        for name, indices in (("train_indices", train), ("test_indices", test)):
            if indices.ndim != 2 or indices.shape[0] != n_splits or indices.shape[1] < 1 or indices.dtype.kind not in "iu" or np.any(indices < 0) or np.any(indices >= n_trials):
                raise ValueError(name + " must be relative selected-trial indices for every split")
        if test.shape[1] != int(np.ceil(metadata["test_size"] * n_trials)):
            raise ValueError("test_indices count differs from test_size")
        for train_row, test_row in zip(train, test):
            if len(np.unique(train_row)) != len(train_row) or len(np.unique(test_row)) != len(test_row) or np.intersect1d(train_row, test_row).size or len(train_row) + len(test_row) != n_trials:
                raise ValueError("CV training/testing indices overlap or fail to partition selected trials")
            if metadata["scoring"] == "roc_auc" and (np.unique(labels[train_row]).size != 2 or np.unique(labels[test_row]).size != 2):
                raise ValueError("CV split is missing a target class")
    return mean, times, metadata, "done", ""


def collect_condition(input_root, spec, subjects=None, _index=None):
    """Collect validated subject means, retaining every missing/rejected subject."""
    input_root = Path(input_root)
    selected = _subject_names(input_root, subjects)
    index = _inventory(input_root) if _index is None else _index
    means, included, excluded, reference, times = [], [], [], None, None
    provenance = []
    for subject in selected:
        expected = input_root / subject / spec["family"] / ("%s_%s_temporal_generalization_%s.npz" % (subject, spec["condition"], CATEGORY))
        paths = set(index.get((subject, spec["family"], spec["condition"]), []))
        if expected.is_file():
            paths.add(expected)
        if not paths:
            excluded.append(dict(subject=subject, file=str(expected), status="missing", reason="Missing expected condition file"))
            continue
        if len(paths) > 1:
            excluded.append(dict(subject=subject, file=";".join(str(path) for path in sorted(paths)), status="error", reason="Duplicate NPZ identity; all copies excluded"))
            continue
        path = next(iter(paths))
        try:
            if path.parent != expected.parent or path.name != expected.name:
                raise ValueError("NPZ identity is outside its canonical subject/family filename")
            mean, candidate_times, metadata, status, reason = _read_subject(path, subject, spec)
            if status != "done":
                excluded.append(dict(subject=subject, file=str(path), status=status, reason=reason))
                continue
            if reference is not None:
                differences = _metadata_differences(reference, metadata)
                if differences or any(not _equal(times[key], candidate_times[key]) for key in times):
                    raise ValueError("Group reference metadata/time mismatch: " + ", ".join(differences or ["time axes"]))
            else:
                reference, times = metadata, candidate_times
            means.append(mean)
            included.append(subject)
            rule = metadata["label_definition"]
            polarity = utils.confidence_rule_polarity(rule) if spec["target"] == "w1" else None
            provenance.append(dict(subject=subject, file=str(path.resolve()), label_definition=rule,
                                   confidence_polarity=polarity,
                                   positive_class=("high" if polarity == "high_ge" else "low") if polarity else None))
        except Exception as error:
            excluded.append(dict(subject=subject, file=str(path), status="error", reason=str(error)))
    if not selected:
        excluded.append(dict(subject="", file=str(input_root), status="missing", reason="No subject folders or selected subjects in input root"))
    return dict(subjects=included, matrices=np.stack(means) if means else np.empty((0, 0, 0)),
                times=times or dict(train_times=np.array([]), test_times=np.array([])),
                metadata=reference, excluded=excluded, spec=dict(spec), provenance=provenance)


def build_paired_contrasts(specs):
    """Derive high-low, late-early and hard-easy tests from catalog semantics."""
    rules = {"confidence_conditioned": ("subset", "high", "low"),
             "session_compare": ("session_set", "late", "early"),
             "session_legacy": ("session_set", "late", "early"),
             "confidence_by_difficulty": ("subset", "hard", "easy")}
    buckets = {}
    for spec in specs:
        if spec["family"] not in rules:
            continue
        field, positive, negative = rules[spec["family"]]
        if spec[field] not in (positive, negative):
            continue
        key = tuple(spec[name] for name in IDENTITY_KEYS if name not in ("condition", field))
        bucket = buckets.setdefault(key, {})
        if spec[field] in bucket:
            raise ValueError("Duplicate semantic contrast arm")
        bucket[spec[field]] = spec
    contrasts = []
    for key, bucket in buckets.items():
        field, positive, negative = rules[key[0]]
        if positive in bucket and negative in bucket:
            left, right = bucket[positive], bucket[negative]
            condition = "{lock}_{target}_{subset}_{session_set}".format(**dict(left, **{field: positive + "_minus_" + negative}))
            contrasts.append(dict(family=key[0], condition=condition, positive=left, negative=right))
    return contrasts


def collect_contrast(positive, negative, condition):
    """Pair by subject identity and subtract the second arm from the first."""
    left_meta, right_meta = positive["metadata"], negative["metadata"]
    if left_meta is not None and right_meta is not None:
        differences = _metadata_differences(left_meta, right_meta, paired=True)
        if differences or any(not _equal(positive["times"][key], negative["times"][key]) for key in positive["times"]):
            raise ValueError("Incompatible paired metadata/model/time axes: " + ", ".join(differences or ["time axes"]))
    left = {subject: matrix for subject, matrix in zip(positive["subjects"], positive["matrices"])}
    right = {subject: matrix for subject, matrix in zip(negative["subjects"], negative["matrices"])}
    if len(left) != len(positive["subjects"]) or len(right) != len(negative["subjects"]):
        raise ValueError("Duplicate subjects in paired contrast")
    included = sorted(set(left).intersection(right), key=_sort_subject)
    excluded = []
    for arm, group in (("positive", positive), ("negative", negative)):
        for row in group["excluded"]:
            excluded.append(dict(row, reason=arm + " arm: " + row["reason"]))
    already_excluded = {row["subject"] for row in excluded}
    for subject in sorted(set(left).symmetric_difference(right), key=_sort_subject):
        if subject not in already_excluded:
            excluded.append(dict(subject=subject, file="", status="unpaired", reason="Subject lacks one valid contrast arm"))
    metadata = dict(left_meta or right_meta or {})
    metadata.update(condition=condition, chance_level=0., contrast="positive-minus-negative",
                    positive_condition=positive["spec"]["condition"], negative_condition=negative["spec"]["condition"])
    spec = dict(positive["spec"], condition=condition, chance_level=0.)
    return dict(subjects=included, matrices=np.stack([left[subject] - right[subject] for subject in included]) if included else np.empty((0, 0, 0)),
                times=positive["times"] if left_meta is not None else negative["times"], metadata=metadata,
                excluded=excluded, spec=spec)


def run_cluster_test(matrices, chance_level, tail=1, n_permutations=1000, alpha=.05,
                     cluster_forming_p=.05, random_state=12345, n_jobs=1):
    """One-sample permutation test on subjects with 2D nearest-neighbor adjacency."""
    _validate_stat_options(n_permutations, n_jobs, random_state)
    matrices = np.asarray(matrices, dtype=float)
    if matrices.ndim != 3 or matrices.shape[0] < 2 or not all(matrices.shape[1:]) or not np.isfinite(matrices).all():
        raise ValueError("Cluster input must be finite [subjects, training, testing], with >=2 subjects")
    if tail not in (0, 1, -1) or not 0 < alpha < 1 or not 0 < cluster_forming_p < 1 or n_permutations < 2 or not np.isfinite(chance_level):
        raise ValueError("Invalid permutation configuration")
    centered = matrices - chance_level
    shape = matrices.shape[1:]
    threshold = float(student_t.ppf(1 - cluster_forming_p / (2 if tail == 0 else 1), matrices.shape[0] - 1))
    if tail == -1:
        threshold *= -1
    empty = dict(t_obs=np.zeros(shape), clusters=[], cluster_p_values=np.array([]),
                 significant_mask=np.zeros(shape, dtype=bool), h0=np.array([]), threshold=threshold, tail=tail)
    if not np.any(centered):
        return empty
    if np.any((centered.std(axis=0, ddof=1) == 0) & (centered.mean(axis=0) != 0)):
        raise ValueError("Nonzero constant subject effects give undefined/infinite t statistics")
    def finite_t(values):
        numerator = values.mean(axis=0)
        denominator = values.std(axis=0, ddof=1) / np.sqrt(values.shape[0])
        statistic = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)
        # A sign flip can create identical nonzero effects even when the observed
        # data have variance. Preserve that extreme null mass conservatively;
        # cap per-cell magnitude so summing the entire grid cannot overflow.
        constant = (denominator == 0) & (numerator != 0)
        statistic[constant] = np.sign(numerator[constant]) * (np.finfo(float).max / (4 * numerator.size))
        return statistic
    observed, clusters, probabilities, h0 = permutation_cluster_1samp_test(
        centered.reshape(centered.shape[0], -1), adjacency=combine_adjacency(*shape),
        threshold=threshold, tail=tail, n_permutations=n_permutations,
        stat_fun=finite_t, out_type="indices", seed=random_state, n_jobs=n_jobs, verbose=False)
    observed = observed.reshape(shape)
    if not np.isfinite(observed).all() or not np.isfinite(probabilities).all() or not np.isfinite(h0).all():
        raise ValueError("Permutation test produced nonfinite results")
    masks = []
    significant = np.zeros(shape, dtype=bool)
    for cluster, probability in zip(clusters, probabilities):
        mask = np.zeros(np.prod(shape), dtype=bool)
        mask[np.asarray(cluster[0], dtype=int)] = True
        mask = mask.reshape(shape)
        masks.append(mask)
        if probability < alpha:
            significant |= mask
    return dict(t_obs=observed, clusters=masks, cluster_p_values=np.asarray(probabilities),
                significant_mask=significant, h0=np.asarray(h0), threshold=threshold, tail=tail)


def plot_matrix(mean, train_times, test_times, significant_mask, title, scoring="roc_auc", chance_level=.5):
    """Plot rows as training time, columns as testing time, without transposing."""
    mean = np.asarray(mean)
    if mean.shape != (len(train_times), len(test_times)) or np.asarray(significant_mask).shape != mean.shape:
        raise ValueError("Plot matrix shape must match both time axes")
    fig, ax = plt.subplots(figsize=(7.5, 6))
    mesh = ax.pcolormesh(test_times, train_times, mean, shading="nearest", cmap="RdBu_r")
    if np.any(significant_mask):
        def edges(times):
            times = np.asarray(times)
            if len(times) == 1:
                return np.array([times[0] - .5, times[0] + .5])
            middle = (times[1:] + times[:-1]) / 2
            return np.r_[2 * times[0] - middle[0], middle, 2 * times[-1] - middle[-1]]
        x_edges, y_edges = edges(test_times), edges(train_times)
        mask = np.asarray(significant_mask, dtype=bool)
        segments = []
        # Draw the actual cell perimeter, including masks touching any edge or
        # covering the entire matrix; contour(.5) misses a uniform true mask.
        for row, column in np.argwhere(mask):
            x0, x1 = x_edges[column:column + 2]
            y0, y1 = y_edges[row:row + 2]
            if row == 0 or not mask[row - 1, column]:
                segments.append([(x0, y0), (x1, y0)])
            if row == mask.shape[0] - 1 or not mask[row + 1, column]:
                segments.append([(x0, y1), (x1, y1)])
            if column == 0 or not mask[row, column - 1]:
                segments.append([(x0, y0), (x0, y1)])
            if column == mask.shape[1] - 1 or not mask[row, column + 1]:
                segments.append([(x1, y0), (x1, y1)])
        ax.add_collection(LineCollection(segments, colors="black", linewidths=1.2))
    ax.axhline(0, color="grey", linestyle="--", linewidth=.7)
    ax.axvline(0, color="grey", linestyle="--", linewidth=.7)
    ax.set(xlabel="Testing time (s)", ylabel="Training time (s)", title=title)
    fig.colorbar(mesh, ax=ax, label=("Score difference" if chance_level == 0 and scoring == "roc_auc" else scoring))
    fig.tight_layout()
    return fig


def _write_csv(path, rows, columns):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _plain_metadata(metadata):
    return {key: value.tolist() if isinstance(value, np.ndarray) else value.item() if isinstance(value, np.generic) else value for key, value in (metadata or {}).items()}


def _save_analysis(group, output_root, figure_root, *, min_subjects, n_permutations,
                   n_jobs, alpha, cluster_forming_p, random_state, tail):
    spec = group["spec"]
    directory = Path(output_root) / spec["family"] / spec["condition"]
    directory.mkdir(parents=True, exist_ok=True)
    _write_csv(directory / ("subjects_" + CATEGORY + ".csv"), [dict(subject=subject) for subject in group["subjects"]], ("subject",))
    _write_csv(directory / ("excluded_" + CATEGORY + ".csv"), group["excluded"], EXCLUSION_COLUMNS)
    n_subjects = len(group["subjects"])
    summary = dict(family=spec["family"], condition=spec["condition"], n_subjects=n_subjects,
                   n_excluded=len(group["excluded"]), n_errors=sum(row["status"] == "error" for row in group["excluded"]),
                   tail=tail, status="done", error="", n_clusters=0, n_significant_clusters=0)
    shape = tuple(group["matrices"].shape[1:])
    statistics = dict(t_obs=np.zeros(shape), clusters=[], cluster_p_values=np.array([]),
                      significant_mask=np.zeros(shape, bool), h0=np.array([]), threshold=np.nan, tail=tail)
    if group.get("analysis_error"):
        summary.update(status="error", error=group["analysis_error"])
    elif not n_subjects:
        summary["status"] = "no_valid_data"
    elif n_subjects < min_subjects:
        summary["status"] = "insufficient_subjects"
    else:
        try:
            statistics = run_cluster_test(group["matrices"], spec["chance_level"], tail=tail,
                n_permutations=n_permutations, n_jobs=n_jobs, alpha=alpha,
                cluster_forming_p=cluster_forming_p, random_state=random_state)
            summary.update(n_clusters=len(statistics["clusters"]), n_significant_clusters=int(np.sum(statistics["cluster_p_values"] < alpha)))
        except Exception as error:
            summary.update(status="error", error=str(error))
    mean = group["matrices"].mean(axis=0) if n_subjects else np.empty(shape)
    sem = group["matrices"].std(axis=0, ddof=1) / np.sqrt(n_subjects) if n_subjects > 1 else np.zeros(shape)
    np.savez_compressed(directory / (spec["condition"] + "_group_temporal_generalization_" + CATEGORY + ".npz"),
        schema="group-temporal-generalization-cluster-v1", category=CATEGORY, status=summary["status"],
        subjects=np.asarray(group["subjects"], dtype=str), subject_means=group["matrices"],
        scores_mean=mean, scores_sem=sem, metadata_json=_json(_plain_metadata(group["metadata"])),
        subject_provenance_json=np.asarray([_json(row) for row in group.get("provenance", [])], dtype=str),
        **group["times"], t_obs=statistics["t_obs"], cluster_p_values=statistics["cluster_p_values"],
        cluster_masks=np.stack(statistics["clusters"]) if statistics["clusters"] else np.empty((0,) + shape, bool),
        significant_mask=statistics["significant_mask"], h0=statistics["h0"], tail=tail,
        threshold=statistics["threshold"], alpha=alpha, cluster_forming_p=cluster_forming_p,
        n_permutations=n_permutations, random_state=random_state, chance_level=spec["chance_level"])
    cluster_rows = []
    for index, (mask, probability) in enumerate(zip(statistics["clusters"], statistics["cluster_p_values"])):
        for train, test in np.argwhere(mask):
            cluster_rows.append(dict(cluster_index=index, cluster_p=float(probability), significant=bool(probability < alpha),
                train_index=int(train), test_index=int(test), train_time=float(group["times"]["train_times"][train]),
                test_time=float(group["times"]["test_times"][test]), t_obs=float(statistics["t_obs"][train, test])))
    _write_csv(directory / ("cluster_coordinates_" + CATEGORY + ".csv"), cluster_rows,
        ("cluster_index", "cluster_p", "significant", "train_index", "test_index", "train_time", "test_time", "t_obs"))
    figure_directory = Path(figure_root) / spec["family"]
    figure_path = figure_directory / (spec["condition"] + "_" + CATEGORY + ".png")
    cells_path = directory / ("cells_" + CATEGORY + ".csv")
    if not n_subjects or summary["status"] == "error":
        # Only these two condition-specific artifacts can otherwise survive a
        # failed/empty rerun and appear to belong to the newly written NPZ.
        cells_path.unlink(missing_ok=True)
        figure_path.unlink(missing_ok=True)
    else:
        cell_rows = [dict(train_index=int(train), test_index=int(test), train_time=float(group["times"]["train_times"][train]),
            test_time=float(group["times"]["test_times"][test]), mean=float(mean[train, test]), sem=float(sem[train, test]),
            t_obs=float(statistics["t_obs"][train, test]), significant=bool(statistics["significant_mask"][train, test]))
            for train, test in np.ndindex(shape)]
        _write_csv(cells_path, cell_rows,
            ("train_index", "test_index", "train_time", "test_time", "mean", "sem", "t_obs", "significant"))
        figure_directory.mkdir(parents=True, exist_ok=True)
        fig = plot_matrix(mean, group["times"]["train_times"], group["times"]["test_times"], statistics["significant_mask"],
                          "%s: %s (n=%d; %s)" % (spec["family"], spec["condition"], n_subjects, summary["status"]), spec["scoring"], spec["chance_level"])
        fig.savefig(figure_path, dpi=180)
        plt.close(fig)
    return summary


def run_group(input_root=INPUT_ROOT, output_root=RESULT_ROOT, figure_root=FIGURE_ROOT,
              specs=None, families=None, subjects=None, n_permutations=None, min_subjects=3,
              n_jobs=1, alpha=.05, cluster_forming_p=.05, random_state=12345, paired=True,
              summary_name=None):
    """Persist every requested test, including absent data and failed tests.

    Exit 1 denotes errors or no valid input for a requested test. A legitimate
    nonempty group below min_subjects is recorded and does not itself fail.
    """
    n_permutations = getattr(CS, "DEFAULT_N_PERMUTATIONS", 1000) if n_permutations is None else n_permutations
    _validate_stat_options(n_permutations, n_jobs, random_state, min_subjects)
    if summary_name is not None and re.fullmatch(r"[A-Za-z0-9_]+", summary_name) is None:
        raise ValueError("Invalid group summary name")
    if specs is None:
        from temporal_inputs import condition_catalog
        specs = condition_catalog(families)
    specs = list(specs)
    if len({(spec["family"], spec["condition"]) for spec in specs}) != len(specs):
        raise ValueError("Duplicate selected condition identities")
    if n_permutations < 2 or not 0 < alpha < 1 or not 0 < cluster_forming_p < 1:
        raise ValueError("Invalid statistical configuration")
    input_root = Path(input_root)
    selected = _subject_names(input_root, subjects)
    index = _inventory(input_root)
    groups, summaries = {}, []
    options = dict(min_subjects=min_subjects, n_permutations=n_permutations, n_jobs=n_jobs,
                   alpha=alpha, cluster_forming_p=cluster_forming_p, random_state=random_state)
    for spec in specs:
        group = collect_condition(input_root, spec, subjects=selected, _index=index)
        groups[(spec["family"], spec["condition"])] = group
        summaries.append(_save_analysis(group, output_root, figure_root, tail=1, **options))
    if paired:
        for contrast in build_paired_contrasts(specs):
            positive = groups[(contrast["family"], contrast["positive"]["condition"])]
            negative = groups[(contrast["family"], contrast["negative"]["condition"])]
            try:
                group = collect_contrast(positive, negative, contrast["condition"])
                summaries.append(_save_analysis(group, output_root, figure_root, tail=0, **options))
            except Exception as error:
                group = dict(positive, subjects=[], matrices=np.empty((0, 0, 0)),
                    spec=dict(positive["spec"], condition=contrast["condition"], chance_level=0.),
                    metadata=dict(positive["metadata"] or {}, condition=contrast["condition"], chance_level=0.),
                    analysis_error=str(error),
                    excluded=positive["excluded"] + negative["excluded"] + [dict(subject="", file="", status="error", reason=str(error))])
                summary = _save_analysis(group, output_root, figure_root, tail=0, **options)
                summaries.append(summary)
    Path(output_root).mkdir(parents=True, exist_ok=True)
    summary_stem = "summary" + ("_" + summary_name if summary_name else "")
    _write_csv(Path(output_root) / (summary_stem + "_" + CATEGORY + ".csv"), summaries,
        ("family", "condition", "status", "n_subjects", "n_excluded", "n_errors", "tail", "n_clusters", "n_significant_clusters", "error"))
    failed = not summaries or any(row["status"] in ("error", "no_valid_data") or row["n_errors"] for row in summaries)
    return dict(summary=summaries, exit_code=int(failed))


def build_arg_parser(default_families=None, allowed_families=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=RESULT_ROOT)
    parser.add_argument("--figure-root", type=Path, default=FIGURE_ROOT)
    parser.add_argument("--families", nargs="+", choices=allowed_families, default=default_families)
    parser.add_argument("--subjects", nargs="+")
    parser.add_argument("--n-permutations", type=int, default=getattr(CS, "DEFAULT_N_PERMUTATIONS", 1000))
    parser.add_argument("--min-subjects", type=int, default=3)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--random-state", type=int, default=getattr(CS, "DEFAULT_RANDOM_STATE", 12345))
    parser.add_argument("--alpha", type=float, default=.05)
    parser.add_argument("--cluster-forming-p", type=float, default=.05)
    parser.add_argument("--no-paired", action="store_true", help="Skip paired contrasts; default includes all semantic pairs")
    return parser


def main(argv=None, *, default_families=None, allowed_families=None, summary_name=None):
    args = build_arg_parser(default_families, allowed_families).parse_args(argv)
    result = run_group(args.input_root, args.output_root, args.figure_root, families=args.families,
        subjects=args.subjects, n_permutations=args.n_permutations, min_subjects=args.min_subjects,
        n_jobs=args.n_jobs, alpha=args.alpha, cluster_forming_p=args.cluster_forming_p,
        random_state=args.random_state, paired=not args.no_paired, summary_name=summary_name)
    for row in result["summary"]:
        print("[%s] %s/%s: n=%d" % (row["status"], row["family"], row["condition"], row["n_subjects"]))
    return result["exit_code"]
