"""Plot held-out S2 Haufe patterns for S1 or R1 confidence decoders."""

import argparse
import importlib.util
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedShuffleSplit


CATEGORIES = ("discrete",)
HERE = Path(__file__).resolve().parent
OUTPUT_NAME = "confidence_haufe_three_stage"
LABEL_RULE = "abs1 >= sub2.w1"
S1_WINDOW_MS = (150, 300)
R1_WINDOW_MS = (-500, 300)


def load_core(category):
    if category != "discrete":
        raise ValueError("Haufe group analysis requires the discrete cohort")
    path = HERE / ("3.decoding_" + category) / "40.0.single_subject_confidence_pfi_stages.py"
    spec = importlib.util.spec_from_file_location("_haufe_pfi_" + category, path)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    return core


def heldout_stage_maps(x_test, y_test, means, scales, coefficients, intercepts, polarity=1):
    """Compute three stage maps and a test-time × train-time ROC AUC matrix."""
    x_test = np.ascontiguousarray(x_test)
    y_test = np.asarray(y_test) == 1
    n_high = y_test.sum()
    n_low = len(y_test) - n_high
    if not n_high or not n_low:
        raise ValueError("ROC AUC requires both labels in the held-out trials")
    weights = polarity * coefficients / scales
    centered = x_test - x_test.mean(axis=1, keepdims=True)
    # Cov(X_test) @ w_train, evaluated as Cov(X_test, X_test @ w_train).
    cells = centered.transpose(0, 2, 1) @ (centered @ weights.T) / (len(y_test) - 1)
    maps = cells.reshape(3, 10, x_test.shape[2], len(weights)).mean(axis=(1, 3))
    scores = np.stack([
        polarity * (((x_test - mean) / scale) @ coef + intercept)
        for mean, scale, coef, intercept in zip(means, scales, coefficients, intercepts)
    ], axis=-1)
    # Mann–Whitney form of ROC AUC, with average ranks for tied scores.
    ranks = rankdata(scores, axis=1)
    auc = (ranks[:, y_test, :].sum(axis=1) - n_high * (n_high + 1) / 2) / (n_high * n_low)
    return maps, auc


def compute_subject(core, data, archive):
    """Use test EEG for the covariance and test labels for the AUC."""
    rule = str(archive["label_definition"])
    polarity = {"abs1>=sub2.w1": 1, "abs1<sub2.w1": -1}.get(re.sub(r"\s+", "", rule))
    if polarity is None:
        raise ValueError(f"Unknown source fit label rule: {rule}")

    s1 = np.asarray(data["X_s1"], dtype=float)
    s2 = np.asarray(data["X_s2"], dtype=float)
    labels = np.asarray(data["y"])
    fit_labels = np.asarray(archive["labels"])
    expected = labels if polarity == 1 else 1 - labels
    if (labels.ndim != 1 or not np.isin(labels, [0, 1]).all()
            or not np.array_equal(fit_labels, expected)):
        raise ValueError("Saved fit labels do not match the current w1 labels")
    for key in ("trial_keys", "trial_indices", "ch_names"):
        if not np.array_equal(archive[key], data[key]):
            raise ValueError(f"Saved {key} do not match the loaded EEG")
    provenance = core._hash(
        s1, s2, fit_labels, np.asarray(archive["trial_keys"]),
        np.asarray(archive["ch_names"]), data["s1_times"], data["s2_times"],
    )
    if provenance != str(archive["input_sha256"]):
        raise ValueError("EEG, labels or time axes differ from the saved input fingerprint")
    if (str(archive["preprocessing_json"]) != data["preprocessing_json"]
            or not np.allclose(archive["ch_pos"], data["ch_pos"], atol=1e-6, rtol=0)):
        raise ValueError("Saved preprocessing or channel positions do not match")
    old_threshold = json.loads(str(archive["metadata_json"])).get("sub2_w1")
    loaded_threshold = json.loads(data["metadata_json"]).get("sub2_w1")
    if old_threshold != loaded_threshold:
        raise ValueError("Saved sub2.w1 does not match the current threshold")
    source = core._time_indices(data["s1_times"], core.SOURCE_TICKS, "S1")
    target = core._time_indices(data["s2_times"], core.TARGET_TICKS, "S2")
    for name, expected_axis in (
        ("source_times", data["s1_times"][source]),
        ("source_window", np.asarray(S1_WINDOW_MS) / 1000.),
        ("target_times", data["s2_times"][target]),
        ("target_windows", core.WINDOWS),
    ):
        if not np.array_equal(archive[name], expected_axis):
            raise ValueError(f"Unexpected {name}")

    train, test = np.asarray(archive["train_indices"]), np.asarray(archive["test_indices"])
    n_splits = int(archive["n_splits"])
    n_channels = s2.shape[1]
    if (train.ndim != 2 or test.ndim != 2
            or train.dtype.kind not in "iu" or test.dtype.kind not in "iu"
            or len(train) != n_splits or len(test) != n_splits or not n_splits
            or train.shape[1] + test.shape[1] != len(labels)
            or test.shape[1] != int(np.ceil(float(archive["test_size"]) * len(labels)))
            or test.shape[1] < 2):
        raise ValueError("Invalid source/held-out CV indices")
    split_shape = (n_splits, len(source))
    saved = {}
    for key, shape in (
        ("scaler_means", (*split_shape, n_channels)),
        ("scaler_scales", (*split_shape, n_channels)),
        ("coefficients", (*split_shape, n_channels)),
        ("intercepts", split_shape),
        ("baseline_auc", (*split_shape, len(target))),
    ):
        array = np.asarray(archive[key], dtype=float)
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"Invalid saved {key}")
        saved[key] = array
    if np.any(saved["scaler_scales"] <= 0):
        raise ValueError("Invalid S1 scaling factors")

    pattern_sums = np.zeros((3, n_channels))
    auc_sums = np.zeros(3)
    for fold, (tr, te) in enumerate(zip(train, test)):
        if not np.array_equal(np.sort(np.r_[tr, te]), np.arange(len(labels))):
            raise ValueError(f"Split {fold + 1} has overlapping or missing trials")
        if np.unique(labels[tr]).size != 2:
            raise ValueError(f"Split {fold + 1} needs both labels in training")
        # Axes are S2 time × held-out trials × EEG channels.
        x_test = s2[te][:, :, target].transpose(2, 0, 1)
        maps, auc = heldout_stage_maps(
            x_test, labels[te], saved["scaler_means"][fold], saved["scaler_scales"][fold],
            saved["coefficients"][fold], saved["intercepts"][fold], polarity,
        )
        if not np.allclose(auc.T, saved["baseline_auc"][fold], atol=1e-12, rtol=0):
            raise ValueError(f"Reconstructed ROC AUC differs from 40.0 in split {fold + 1}")
        pattern_sums += maps
        auc_sums += auc.reshape(3, 10, len(source)).mean(axis=(1, 2))

    return dict(patterns=pattern_sums / n_splits, stage_roc_auc=auc_sums / n_splits,
                source_label_rule=rule, source_input_sha256=provenance)


def fit_r1_subject(core, project, subject, window_ms):
    """Fit the standard cross-lock decoder at selected R1 times without PFI."""
    with core._input_modules(project) as adapter:
        spec, = adapter.condition_catalog(["standard"], ["r1"], ["s2"], ["w1"])
        try:
            data = adapter.load_condition(subject, spec)
        except adapter.InsufficientCondition as exc:
            raise core.InsufficientData(str(exc)) from exc
        labels = np.asarray(data["labels"])
        if data["label_definition"] != LABEL_RULE:
            raise ValueError("Expected the standard high-positive w1 target")
        n_splits = adapter.CS.DEFAULT_N_SPLITS
        test_size = adapter.CS.DEFAULT_TEST_SIZE
        seed = adapter.CS.DEFAULT_RANDOM_STATE + spec["seed_offset"]
        model = adapter.make_estimator(spec, labels, seed, test_size)

    left, right = data["train_epochs"], data["test_epochs"]
    names = np.asarray(left.ch_names)
    positions = np.array([ch["loc"][:3] for ch in left.info["chs"]])
    source_ticks = np.arange(window_ms[0] // 10, window_ms[1] // 10)
    source = core._time_indices(left.times, source_ticks, "R1")
    target = core._time_indices(right.times, core.TARGET_TICKS, "S2")
    x_r1 = np.asarray(left.get_data(), dtype=float)[:, :, source]
    x_s2 = np.asarray(right.get_data(), dtype=float)[:, :, target]
    if (labels.shape != (len(x_r1),) or not np.isin(labels, [0, 1]).all()
            or not np.isfinite(x_r1).all() or not np.isfinite(x_s2).all()):
        raise ValueError("Non-finite EEG or invalid trial labels")
    cv = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=seed)
    try:
        splits = list(cv.split(np.arange(len(labels)), labels))
    except ValueError as exc:
        raise core.InsufficientData(str(exc)) from exc
    if any(np.unique(labels[tr]).size != 2 or np.unique(labels[te]).size != 2
           for tr, te in splits):
        raise core.InsufficientData("Both w1 labels are required in every train/test split")

    pattern_sums = np.zeros((3, len(names)))
    auc_sums = np.zeros(3)
    for tr, te in splits:
        parameters = []
        for source_index in range(len(source)):
            model.fit(x_r1[tr, :, source_index], labels[tr])
            scaler, classifier = model[0], model[-1]
            parameters.append((scaler.mean_, scaler.scale_, classifier.coef_[0],
                               classifier.intercept_[0]))
        means, scales, coefficients, intercepts = (np.asarray(values) for values in zip(*parameters))
        maps, auc = heldout_stage_maps(x_s2[te].transpose(2, 0, 1), labels[te],
                                       means, scales, coefficients, intercepts)
        pattern_sums += maps
        auc_sums += auc.reshape(3, 10, len(source)).mean(axis=(1, 2))

    provenance = core._hash(x_r1, x_s2, labels, data["trial_keys"], names,
                            left.times[source], right.times[target])
    preprocessing = {side: {key: data[side + "_metadata"].get(key) for key in
                     ("baseline", "baseline_applied", "crop", "resample_hz", "preprocessing_schema")}
                     for side in ("train", "test")}
    config = (core.json_text(model[-1].get_params()), core.json_text(preprocessing),
              str(n_splits), str(test_size))
    item = dict(patterns=pattern_sums / n_splits, stage_roc_auc=auc_sums / n_splits,
                source_label_rule=LABEL_RULE, source_input_sha256=provenance)
    return item, config, names, positions


def cohort_sources(core, project, subjects, train_lock="s1"):
    if train_lock == "r1":
        eeg_root = project / "data" / ("clean_" + core.CATEGORY)
        if not subjects:
            subjects = sorted(
                (p.name for p in eeg_root.glob("sub*")
                 if p.is_dir() and re.fullmatch(r"sub\d+", p.name)),
                key=lambda sub: int(sub[3:]),
            )
            if not subjects:
                raise FileNotFoundError(f"No EEG subject directories found in {eeg_root}")
        return [(sub, eeg_root / sub) for sub in subjects if (eeg_root / sub).is_dir()]
    result_root = project / "results" / ("confidence_pfi_three_stage_" + core.CATEGORY)
    if subjects:
        return [(sub, core.subject_path(result_root, sub)) for sub in subjects
                if core.subject_path(result_root, sub).is_file()]
    manifest = (project / "scripts" / "py" /
                ("bash_confidence_pfi_stages_stage1_" + core.CATEGORY) / "subjects.json")
    if manifest.is_file():
        info = json.loads(manifest.read_text(encoding="utf-8"))
        subjects = info["subjects"]
        if (info.get("schema") != "pfi-stage-jobs-v1" or info.get("category") != core.CATEGORY
                or not subjects or len(set(subjects)) != len(subjects)
                or not all(re.fullmatch(r"sub\d+", sub) for sub in subjects)):
            raise ValueError(f"Invalid PFI cohort manifest: {manifest}")
    else:
        subjects = sorted(
            (p.name for p in result_root.glob("sub*")
             if re.fullmatch(r"sub\d+", p.name) and core.subject_path(result_root, p.name).is_file()),
            key=lambda sub: int(sub[3:]),
        )
        print(f"[COHORT] {core.CATEGORY}: discovered {len(subjects)} existing archives in {result_root}")
    if not subjects:
        raise FileNotFoundError(f"No 40.0 subject archives found in {result_root}")
    return [(sub, core.subject_path(result_root, sub)) for sub in subjects]


def plot_group(groups, channel_names, positions, figure_dir,
               train_lock="s1", source_window_ms=S1_WINDOW_MS):
    info = mne.create_info(channel_names.tolist(), 100., "eeg")
    montage = mne.channels.make_dig_montage(
        ch_pos=dict(zip(channel_names, positions)), coord_frame="head")
    info.set_montage(montage)
    means = {category: group["patterns"].mean(axis=0) for category, group in groups.items()}
    if set(means) != {"discrete"}:
        raise ValueError("Supply the discrete cohort for the group figure")
    maps = means
    limit = max(np.max(np.abs(values)) for values in maps.values()) or 1.
    fig, axes = plt.subplots(3, len(maps), squeeze=False,
                             figsize=(max(5, 3.8 * len(maps)), 10), constrained_layout=True)
    start, stop = source_window_ms
    fig.suptitle(
        f"Haufe patterns of {train_lock.upper()} {start} to {stop} ms models on held-out S2 trials",
        fontsize=13,
    )
    try:
        for col, (category, values) in enumerate(maps.items()):
            for stage in range(3):
                ax = axes[stage, col]
                image, _ = mne.viz.plot_topomap(
                    values[stage], info, axes=ax, show=False,
                    cmap="RdBu_r", vlim=(-limit, limit), contours=0,
                )
                title = f"{category} | S2 {100 * stage}–{100 * (stage + 1)} ms"
                if category in groups:
                    auc = groups[category]["stage_roc_auc"][:, stage]
                    summary = f"{auc.mean():.3f}"
                    if len(auc) > 1:
                        summary += f" ± {auc.std(ddof=1):.3f}"
                    title += f"\nHeld-out ROC AUC = {summary} (n={len(auc)})"
                ax.set_title(title, fontsize=10, pad=8)
        colorbar = fig.colorbar(image, ax=axes.ravel().tolist(), orientation="horizontal",
                                shrink=.64, pad=.03, aspect=35)
        colorbar.set_label("Haufe pattern (EEG × decision score; equal-weight subject means)")
        figure_dir.mkdir(parents=True, exist_ok=True)
        for suffix in (".png", ".pdf"):
            path = figure_dir / ("confidence_haufe_stage_comparison" + suffix)
            fig.savefig(path, dpi=240)
            print(f"[SAVE] {path}")
    finally:
        plt.close(fig)
    return maps


def read_s1_subject(core, project, subject, path):
    with np.load(path, allow_pickle=False) as archive:
        for key, expected in dict(category=core.CATEGORY, subject=subject,
                                  schema=core.SCHEMA).items():
            if str(archive[key]) != expected:
                raise ValueError(f"Incorrect {key}")
        status = str(archive["status"])
        if status == "skipped":
            raise core.InsufficientData(str(archive.get("reason", "")))
        if status != "done":
            raise ValueError(f"Source status is {status}")
        for key, expected in dict(train_lock="s1", test_lock="s2", target="w1",
                                  windows_stop_exclusive=True).items():
            if archive[key].item() != expected:
                raise ValueError(f"Incorrect {key}")
        data = core.load_subject_data(subject, project_root=project)
        item = compute_subject(core, data, archive)
        config = tuple(str(archive[key]) for key in (
            "model_config_json", "preprocessing_json", "n_splits", "test_size"))
    return item, config, data["ch_names"], data["ch_pos"]


def run_direction(project, category_selection, subjects, train_lock, source_window_ms):
    if category_selection != "discrete":
        raise ValueError("Only the discrete cohort is analyzed")
    categories = CATEGORIES
    output = Path(OUTPUT_NAME)
    if train_lock == "r1":
        start, stop = source_window_ms
        output /= ("r1_to_s2" if source_window_ms == R1_WINDOW_MS
                   else f"r1_to_s2_{start}_{stop}ms")
    if subjects:
        output /= "discrete_preview"
    result_dir = project / "results" / output
    figure_dir = project / "figures" / output

    groups, rows, auc_rows = {}, [], []
    reference = None
    selected = set()
    for category in categories:
        core = load_core(category)
        sources = cohort_sources(core, project, subjects, train_lock)
        items = []
        for subject, path in sources:
            selected.add(subject)
            row = dict(category=category, subject=subject, source_file=str(path))
            print(f"[READ] {train_lock.upper()} → S2: {category}/{subject}", flush=True)
            try:
                if train_lock == "s1":
                    item, config, names, positions = read_s1_subject(core, project, subject, path)
                else:
                    item, config, names, positions = fit_r1_subject(core, project, subject, source_window_ms)
            except core.InsufficientData as exc:
                rows.append(dict(row, status="skipped", reason=str(exc)))
                print(f"[SKIP] {category}/{subject}: {exc}")
                continue
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{path}: {exc}") from exc
            if reference is None:
                reference = config, names, positions
            elif (config != reference[0] or not np.array_equal(names, reference[1])
                  or not np.allclose(positions, reference[2], atol=1e-6, rtol=0)):
                raise ValueError(f"{path}: inconsistent model, preprocessing or channel configuration")
            items.append(dict(subject=subject, **item))
            rows.append(dict(row, status="included", reason="",
                             source_label_rule=item["source_label_rule"],
                             source_input_sha256=item["source_input_sha256"]))
            for stage, value in enumerate(item["stage_roc_auc"]):
                auc_rows.append(dict(category=category, subject=subject, start_ms=100 * stage,
                                     end_ms=100 * (stage + 1), roc_auc=value))
        if items:
            groups[category] = dict(
                subjects=np.asarray([item["subject"] for item in items]),
                patterns=np.stack([item["patterns"] for item in items]),
                stage_roc_auc=np.stack([item["stage_roc_auc"] for item in items]),
            )
        elif not subjects:
            raise ValueError(f"No usable subjects for {train_lock.upper()} → S2 in {category}")
    missing = sorted(set(subjects or ()) - selected)
    if missing:
        source_name = "40.0 archives" if train_lock == "s1" else "EEG directories"
        raise FileNotFoundError(f"No {source_name} for " + ", ".join(missing))
    if not groups:
        raise ValueError("No usable subjects in this selection")

    _, names, positions = reference
    maps = plot_group(groups, names, positions, figure_dir, train_lock, source_window_ms)
    result_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(result_dir / "subjects.csv", index=False)
    pd.DataFrame(auc_rows).to_csv(result_dir / "subject_stage_roc_auc.csv", index=False)
    payload = dict(schema="heldout-s2-haufe-v1", label_definition=LABEL_RULE,
                   train_lock=train_lock, test_lock="s2", windows_stop_exclusive=True,
                   ch_names=names, ch_pos=positions, target_windows=core.WINDOWS,
                   source_window=np.asarray(source_window_ms, dtype=float) / 1000.)
    for category, group in groups.items():
        payload.update({f"{category}_{key}": value for key, value in group.items()})
        payload[f"{category}_mean_patterns"] = maps[category]
    core.atomic_save(result_dir / "comparison.npz", payload)
    print(f"[SAVE] {result_dir / 'comparison.npz'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=HERE.parents[1], type=Path)
    parser.add_argument("--category", choices=CATEGORIES, default="discrete")
    parser.add_argument("--subject", nargs="+", help="Optional subset for a preview run")
    parser.add_argument("--train-lock", choices=("s1", "r1"), nargs="+", default=("s1",),
                        help="Select one or both source locks. Default: s1.")
    parser.add_argument("--r1-window-ms", type=int, nargs=2, metavar=("START", "STOP"),
                        help="Half-open R1 source window in ms. Default: -500 300.")
    args = parser.parse_args(argv)
    if args.subject and (
        len(set(args.subject)) != len(args.subject)
        or not all(re.fullmatch(r"sub\d+", name) for name in args.subject)
    ):
        parser.error("Use unique subject names such as sub18")
    if len(set(args.train_lock)) != len(args.train_lock):
        parser.error("Use unique source locks")
    r1_window = tuple(args.r1_window_ms or R1_WINDOW_MS)
    start, stop = r1_window
    if args.r1_window_ms and "r1" not in args.train_lock:
        parser.error("--r1-window-ms requires --train-lock r1")
    if start % 10 or stop % 10 or not -500 <= start < stop <= 300:
        parser.error("The R1 window must use 10 ms boundaries within -500 to 300 ms")
    for lock in args.train_lock:
        run_direction(args.project_root.resolve(), args.category, args.subject, lock,
                      S1_WINDOW_MS if lock == "s1" else r1_window)


if __name__ == "__main__":
    main()
