#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create group-average EEG Haufe-pattern topomaps for a significant cluster.

Without explicit time bounds it reads significant clusters and subjects from the matching successful
4.0 group analysis. ``--tmin`` and ``--tmax`` together override that selection.
Within each externally confirmed cluster, the script plots the group-average
Haufe pattern every 10 ms by default,
using real fitted time samples only and one common symmetric color scale.

Input and output directories default to this category's project-relative roots.
``--input-root``, ``--figure-dir`` and ``--result-dir`` override those defaults.
For standard high-positive w1 patterns, a two-sided max-|t| sign-flip test
corrects over every channel and fitted time sample. White/black markers identify
channels significant and positive/negative at every sample in the selected interval.

Example (automatic intervals from the corresponding 4.0 result)
-------
python 31.0.group_pattern_topomaps.py \
    --load-data r1 --decode-type acc1 --decode-method sliding

Default roots: results/decoding_idsess_discrete (input),
figures/decoding_pattern_topomaps_discrete (PNG), and
results/decoding_pattern_topomaps_discrete (CSV/NPZ).
Default outputs are separated by lock, target, method, pattern and time interval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from glob import glob
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

import common_settings as CS
import utils


STEP_MS = 10.0
SCHEMATIC_HEAD_SCALE = .52
PATTERN_SCHEMA = 'centered-haufe-fixed-logreg-v2'
PATTERN_TRANSFORM = 'sample_covariance_X_times_sensor_filter_no_mean'
PATTERN_FIT_SCOPE = 'all_trials_per_timepoint'

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
INPUT_ROOT = PROJECT_ROOT / "results" / "decoding_idsess_discrete"
FIGURE_ROOT = PROJECT_ROOT / "figures" / "decoding_pattern_topomaps_discrete"
RESULT_ROOT = PROJECT_ROOT / "results" / "decoding_pattern_topomaps_discrete"
GROUP_ROOT = PROJECT_ROOT / "results" / "group_sliding_permutation_cluster_discrete"
CATEGORY = "discrete"

load_data = "s1"
decode_type = "w1"
decode_method = "sliding"


def validate_pattern_bundle(patterns, times, ch_names, ch_pos=None):
    """Validate one subject's pattern matrix and metadata."""
    patterns = np.asarray(patterns, dtype=float)
    times = np.asarray(times, dtype=float)
    ch_names = np.asarray(ch_names, dtype=str)

    if patterns.ndim != 2:
        raise ValueError(
            f"patterns must be 2D (channels, times), got {patterns.shape}"
        )
    if times.ndim != 1:
        raise ValueError(f"times must be 1D, got {times.shape}")
    if ch_names.ndim != 1:
        raise ValueError(f"ch_names must be 1D, got {ch_names.shape}")
    if patterns.shape[0] != len(ch_names):
        raise ValueError(
            "pattern channel count does not match ch_names: "
            f"{patterns.shape[0]} != {len(ch_names)}"
        )
    if patterns.shape[1] != len(times):
        raise ValueError(
            "pattern time count does not match times: "
            f"{patterns.shape[1]} != {len(times)}"
        )
    if len(np.unique(ch_names)) != len(ch_names):
        raise ValueError("ch_names contains duplicates")
    if not np.all(np.isfinite(patterns)):
        raise ValueError("patterns contain NaN or inf")
    if not np.all(np.isfinite(times)):
        raise ValueError("times contain NaN or inf")
    if np.any(np.diff(times) <= 0):
        raise ValueError("times must be strictly increasing")

    if ch_pos is not None:
        ch_pos = np.asarray(ch_pos, dtype=float)
        if ch_pos.shape != (len(ch_names), 3):
            raise ValueError(
                "ch_pos must have shape (n_channels, 3), got "
                f"{ch_pos.shape}"
            )
        if not np.all(np.isfinite(ch_pos)):
            raise ValueError("ch_pos contains NaN or inf")


def average_pattern_in_interval(patterns, times, tmin, tmax):
    """Average a channels-by-times pattern matrix over an inclusive interval."""
    patterns = np.asarray(patterns, dtype=float)
    times = np.asarray(times, dtype=float)
    validate_pattern_bundle(
        patterns,
        times,
        np.asarray([f"ch{idx}" for idx in range(patterns.shape[0])]),
    )

    if not np.isfinite(tmin) or not np.isfinite(tmax):
        raise ValueError("tmin and tmax must be finite")
    if tmin > tmax:
        raise ValueError(f"tmin must be <= tmax, got {tmin} > {tmax}")

    mask = (times >= tmin) & (times <= tmax)
    if not np.any(mask):
        raise ValueError(
            f"interval [{tmin:.6f}, {tmax:.6f}] contains no samples; "
            f"available range is [{times[0]:.6f}, {times[-1]:.6f}]"
        )
    return patterns[:, mask].mean(axis=1)


def select_time_indices(times, tmin, tmax, step_ms=10.0):
    """Select real samples at approximately ``step_ms`` spacing in an interval.

    The first available sample inside the inclusive interval is the anchor. Each
    subsequent target is mapped to the nearest real sample. This avoids creating
    interpolated pattern values and keeps the output tied to fitted time points.
    """
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size == 0:
        raise ValueError("times must be a non-empty 1D array")
    if not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
        raise ValueError("times must be finite and strictly increasing")
    if not np.isfinite(tmin) or not np.isfinite(tmax) or tmin > tmax:
        raise ValueError("tmin and tmax must be finite with tmin <= tmax")
    if not np.isfinite(step_ms) or step_ms <= 0:
        raise ValueError("step_ms must be a positive finite number")

    eps = max(1e-12, np.finfo(float).eps * 100)
    interval_idx = np.flatnonzero((times >= tmin - eps) & (times <= tmax + eps))
    if interval_idx.size == 0:
        raise ValueError(
            f"interval [{tmin:.6f}, {tmax:.6f}] contains no samples; "
            f"available range is [{times[0]:.6f}, {times[-1]:.6f}]"
        )

    if interval_idx.size == 1:
        return interval_idx, times[interval_idx]

    step_s = float(step_ms) / 1000.0
    interval_times = times[interval_idx]
    native_dt = float(np.median(np.diff(times)))
    tolerance = max(native_dt * 0.51, 1e-9)

    start = float(interval_times[0])
    stop = float(interval_times[-1])
    targets = np.arange(start, stop + step_s * 0.25, step_s)

    selected = []
    for target in targets:
        local = int(np.argmin(np.abs(interval_times - target)))
        idx = int(interval_idx[local])
        if abs(float(times[idx]) - float(target)) <= tolerance:
            if not selected or selected[-1] != idx:
                selected.append(idx)

    if not selected:
        selected = [int(interval_idx[0])]

    selected_idx = np.asarray(selected, dtype=int)
    return selected_idx, times[selected_idx]


def compute_time_resolved_group_patterns(bundles, time_indices, sign_align=False):
    """Aggregate subject Haufe patterns at selected fitted time points."""
    if not bundles:
        raise ValueError("bundles is empty")

    time_indices = np.asarray(time_indices, dtype=int)
    if time_indices.ndim != 1 or time_indices.size == 0:
        raise ValueError("time_indices must be a non-empty 1D array")

    subject_patterns = np.stack(
        [np.asarray(bundle["patterns"], dtype=float)[:, time_indices] for bundle in bundles],
        axis=0,
    )
    if not np.all(np.isfinite(subject_patterns)):
        raise ValueError("selected subject patterns contain NaN or inf")

    n_subjects, _, n_times = subject_patterns.shape
    signs = np.ones((n_subjects, n_times), dtype=float)

    if sign_align:
        aligned = subject_patterns.copy()
        for time_i in range(n_times):
            aligned[:, :, time_i], signs[:, time_i] = align_pattern_signs(
                aligned[:, :, time_i]
            )
        subject_patterns = aligned

    group_mean = subject_patterns.mean(axis=0)
    if n_subjects > 1:
        group_sem = subject_patterns.std(axis=0, ddof=1) / np.sqrt(n_subjects)
    else:
        group_sem = np.full(group_mean.shape, np.nan)

    return {
        "subject_patterns": subject_patterns,
        "group_mean": group_mean,
        "group_sem": group_sem,
        "sign_multipliers": signs,
    }


def common_symmetric_vmax(group_mean):
    """Return one positive absolute limit shared by all selected topomaps."""
    group_mean = np.asarray(group_mean, dtype=float)
    if group_mean.size == 0 or not np.all(np.isfinite(group_mean)):
        raise ValueError("group_mean must contain finite values")
    vmax = float(np.max(np.abs(group_mean)))
    if vmax == 0:
        raise ValueError("group mean pattern is all zero")
    return vmax


def sustained_channel_statistics(subject_patterns, times, tmin, tmax,
                                 n_permutations=10000, alpha=.05, seed=12345):
    """Require corrected significance at every real sample in the interval."""
    values = np.asarray(subject_patterns, dtype=float)
    times = np.asarray(times, dtype=float)
    if (values.ndim != 3 or values.shape[0] < 3 or min(values.shape[1:]) < 1
            or times.shape != (values.shape[2],) or not np.isfinite(values).all()
            or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
        raise ValueError("Use finite subject × channel × fitted-time patterns for at least three subjects")
    if (isinstance(n_permutations, (bool, np.bool_))
            or not isinstance(n_permutations, (int, np.integer)) or n_permutations < 2
            or not 0 < alpha < 1 or not np.isfinite([tmin, tmax]).all() or tmin > tmax):
        raise ValueError("Invalid sustained-channel statistical options")
    interval = (times >= tmin - 1e-12) & (times <= tmax + 1e-12)
    if not interval.any():
        raise ValueError("The selected interval contains no fitted time samples")
    flat = values.reshape(len(values), -1)
    # A constant magnitude can produce zero variance under a sign flip.
    variable = (flat.std(axis=0, ddof=1) > 0) & (np.ptp(np.abs(flat), axis=0) > 0)
    observed, p_values = np.zeros(flat.shape[1]), np.ones(flat.shape[1])
    h0 = np.array([], dtype=float)
    if variable.any():
        # Rescaling leaves t and p unchanged and stabilizes small EEG units.
        samples = flat[:, variable]
        samples = samples / np.sqrt(np.mean(samples ** 2, axis=0))
        observed[variable], p_values[variable], h0 = mne.stats.permutation_t_test(
            samples, n_permutations=int(n_permutations), tail=0, n_jobs=1,
            seed=seed, verbose=False,
        )
        if not np.isfinite(observed).all() or not np.isfinite(p_values).all() or not np.isfinite(h0).all():
            raise ValueError("Non-finite sustained-channel permutation statistics")
    shape = values.shape[1:]
    observed, p_values = observed.reshape(shape), p_values.reshape(shape)
    mean_pattern = values.mean(axis=0)
    significant = p_values[:, interval] < alpha
    positive = np.all(significant & (mean_pattern[:, interval] > 0), axis=1)
    negative = np.all(significant & (mean_pattern[:, interval] < 0), axis=1)
    return dict(
        sustained_positive=positive, sustained_negative=negative,
        pointwise_t_obs=observed, pointwise_pvalues=p_values, mean_pattern=mean_pattern,
        valid_cell_mask=variable.reshape(shape),
        interval_mask=interval, tested_times=times.copy(), h0_max_abs_t=h0,
        alpha=float(alpha), n_permutations_requested=int(n_permutations),
        n_permutations_effective=len(h0), seed=int(seed),
        correction_scope="all nondegenerate channel × fitted-time cells in this condition, two-sided max-|t|",
        persistence_rule="corrected p < alpha and same mean sign at every fitted sample in the selected interval",
    )


def _channel_markers(statistics):
    if statistics is None:
        return {}
    selected = statistics["sustained_positive"] | statistics["sustained_negative"]
    return dict(mask=selected, mask_params=dict(
        marker="o", markerfacecolor="white", markeredgecolor="black",
        markeredgewidth=.65, markersize=4.5, linestyle="None", label="_sustained_channels",
    ))


def _draw_negative_markers(ax, statistics):
    if statistics is None or not statistics["sustained_negative"].any():
        return
    union = statistics["sustained_positive"] | statistics["sustained_negative"]
    artists = [line for line in ax.lines if line.get_label() == "_sustained_channels"]
    if len(artists) != 1 or len(artists[0].get_xdata()) != int(union.sum()):
        raise RuntimeError("Could not locate the topomap's marked EEG sensor coordinates")
    line = artists[0]
    negative = statistics["sustained_negative"][union]
    ax.plot(np.asarray(line.get_xdata())[negative], np.asarray(line.get_ydata())[negative],
            linestyle="None", marker="o", markersize=4.5, markerfacecolor="black",
            markeredgecolor="white", markeredgewidth=.65, zorder=line.get_zorder() + 1)


def _small_sensor_dots(ax):
    for line in ax.lines:
        if line.get_marker() == '.':
            line.set_markersize(1.4)
        elif line.get_marker() in (None, 'None', ''):
            line.set_linewidth(.65)


def _draw_schematic_inner_head(ax):
    """Shrink only the decorative outline; never move EEG sensors or data.

    This gives the requested MEG-like inner-head appearance. The plot explicitly
    labels the outline as schematic because EEG sensors are on the scalp.
    """
    outlines = [line for line in ax.lines if line.get_marker() in (None, 'None', '')]
    circles = [line for line in outlines if len(line.get_xdata()) == 101]
    if len(circles) != 1 or len(outlines) != 4:
        raise RuntimeError('Could not identify the four native MNE head-outline lines')
    x, y = np.asarray(circles[0].get_xdata()), np.asarray(circles[0].get_ydata())
    origin = (float((x.max() + x.min()) / 2), float((y.max() + y.min()) / 2))
    for line in outlines:
        line.set_data(origin[0] + SCHEMATIC_HEAD_SCALE * (np.asarray(line.get_xdata()) - origin[0]),
                      origin[1] + SCHEMATIC_HEAD_SCALE * (np.asarray(line.get_ydata()) - origin[1]))
        line.set_label('_schematic_head_outline')


def _time_label_ms(time_s):
    ms = int(round(float(time_s) * 1000.0))
    return f"{ms:+d} ms" if ms != 0 else "0 ms"


def _frame_title(time_s, statistics):
    return f'{float(time_s) * 1000:g} ms'


def _pattern_display_scale(vmax):
    """Use one explicit power-of-ten display scale for the entire stage."""
    exponent = int(np.floor(np.log10(vmax))) if vmax > 0 else 0
    scale = 10. ** exponent
    units = 'a.u.' if exponent == 0 else 'a.u.\n' + r'($\times 10^{%d}$)' % exponent
    return scale, units


def plot_time_resolved_panel(group_mean, info, selected_times, *, vmax, pattern_kind,
                             pattern_prefix, tmin, tmax, pattern_metadata=None,
                             channel_statistics=None):
    """Locally masked EEG panels with a schematic inner head outline.

    The Evoked container indexes already-selected columns for visualization
    only. Titles show their real fitted times; no averaging or resampling occurs.
    """
    metadata = dict(pattern_metadata or {})
    times = np.asarray(selected_times, dtype=float)
    means = np.asarray(group_mean, dtype=float)
    if times.ndim != 1 or not len(times) or means.shape != (len(info['ch_names']), len(times)):
        raise ValueError('Panel patterns must have shape channels by selected times')
    ncols = min(7, len(times))
    nrows = int(np.ceil(len(times) / ncols))
    scale, units = _pattern_display_scale(vmax)
    limit = vmax / scale
    evoked = mne.EvokedArray(means / scale, info.copy(), tmin=0., verbose=False)
    markers = _channel_markers(channel_statistics)
    if 'mask' in markers:
        markers['mask'] = np.repeat(markers['mask'][:, None], len(times), axis=1)
    figure = evoked.plot_topomap(
        times=evoked.times, ch_type='eeg', scalings=dict(eeg=1.), units=units,
        nrows=nrows, ncols=ncols, size=1.15, cmap='RdBu_r',
        vlim=(-limit, limit), contours=np.linspace(-limit, limit, 7), sensors='k.',
        extrapolate='local',
        res=128, colorbar=True, cbar_fmt='%.2g', time_format='', show=False, **markers)
    map_axes = [axis for axis in figure.axes if axis.images]
    if len(map_axes) != len(times):
        raise RuntimeError('MNE did not create one topomap per selected fitted sample')
    for axis, time_s in zip(map_axes, times):
        _draw_schematic_inner_head(axis)
        _small_sensor_dots(axis)
        _draw_negative_markers(axis, channel_statistics)
        axis.set_title(_frame_title(time_s, channel_statistics), fontsize=9, pad=6)
    label = (f'{metadata["load_data"].upper()} / {metadata["decode_type"]}'
             if 'load_data' in metadata and 'decode_type' in metadata else pattern_prefix)
    figure.suptitle(f'EEG patterns | {label}', fontsize=11)
    color_axes = [axis for axis in figure.axes if axis not in map_axes]
    for axis in color_axes:
        axis.title.set_fontsize(7.5)
        axis.tick_params(labelsize=7)
        axis.set_yticks(np.linspace(-limit, limit, 5))
    # Leave MNE's native layout in charge, reserving a narrow footer for markers.
    engine = figure.get_layout_engine()
    if engine is not None and hasattr(engine, 'set'):
        engine.set(rect=(0., .14 if nrows == 1 else .075, 1., .86 if nrows == 1 else .925))
    if channel_statistics is not None:
        separator = '\n' if len(times) == 1 else '   '
        note = ('White: sustained > 0 | Black: sustained < 0' + separator +
                f'(entire stage, corrected p < {channel_statistics["alpha"]:g})')
        figure.text(.5, .05 if nrows == 1 else .035, note, ha='center', va='bottom', fontsize=6.5)
    figure.text(.5, .014, 'EEG sensor positions; inner head outline is schematic.',
                ha='center', va='bottom', fontsize=6)
    if 'legacy_score_model_not_recorded' in metadata.get('score_model_validation', ''):
        figure.text(.5, .002, 'Legacy AUC classifier not recorded.', ha='center', fontsize=6)
    return figure


def _time_file_tag(time_s):
    ms = int(round(float(time_s) * 1000.0))
    if ms < 0:
        return f"-{abs(ms):04d}ms"
    if ms > 0:
        return f"+{ms:04d}ms"
    return "0000ms"


def align_pattern_signs(subject_vectors):
    """Optionally align subject vectors to the first subject by correlation.

    This is not used by default. With consistent binary class coding, the sign
    of LogisticRegression patterns is already defined by ``classes_[1]``.
    Use this only for legacy files whose class orientation cannot be guaranteed.
    """
    vectors = np.asarray(subject_vectors, dtype=float)
    if vectors.ndim != 2:
        raise ValueError(
            f"subject_vectors must be 2D (subjects, channels), got {vectors.shape}"
        )
    if vectors.shape[0] == 0:
        raise ValueError("subject_vectors is empty")
    if not np.all(np.isfinite(vectors)):
        raise ValueError("subject_vectors contain NaN or inf")

    reference = vectors[0]
    if np.std(reference) == 0:
        raise ValueError("reference subject pattern is constant; cannot sign-align")

    aligned = vectors.copy()
    signs = np.ones(vectors.shape[0], dtype=float)
    for idx in range(1, vectors.shape[0]):
        if np.std(vectors[idx]) == 0:
            raise ValueError(
                f"subject index {idx} pattern is constant; cannot sign-align"
            )
        corr = np.corrcoef(reference, vectors[idx])[0, 1]
        if not np.isfinite(corr):
            raise ValueError(f"subject index {idx} correlation is not finite")
        if corr < 0:
            aligned[idx] *= -1.0
            signs[idx] = -1.0
    return aligned, signs


def discover_pattern_files(input_root, pattern_prefix):
    """Find NPZ files that contain the requested pattern key."""
    input_root = os.path.abspath(input_root)
    candidates = sorted(glob(os.path.join(input_root, "**", "*_discrete.npz"), recursive=True))
    key = f"{pattern_prefix}_patterns"
    found = []
    for path in candidates:
        try:
            with np.load(path, allow_pickle=True) as data:
                if key in data.files:
                    found.append(path)
        except (OSError, ValueError):
            continue
    if not found:
        raise RuntimeError(
            f"No NPZ files containing key {key!r} were found under {input_root}"
        )
    return found


def _scalar_text(value):
    array = np.asarray(value)
    if array.shape == ():
        return str(array.item())
    if array.size == 1:
        return str(array.reshape(-1)[0])
    return str(value)


def load_subject_pattern(npz_path, pattern_prefix):
    """Load one subject's pattern bundle from an NPZ file."""
    base = pattern_prefix
    with np.load(npz_path, allow_pickle=False) as data:
        standard = all(key in data.files for key in ("patterns", "times", "ch_names"))
        required = (
            ["patterns", "times", "ch_names"]
            if standard
            else [f"{base}_patterns", f"{base}_pattern_times", f"{base}_pattern_ch_names"]
        )
        missing = [key for key in required if key not in data.files]
        if missing:
            raise KeyError(f"{npz_path} is missing keys: {missing}")

        status_key = "pattern_status" if standard else f"{base}_pattern_status"
        if status_key in data.files:
            status = _scalar_text(data[status_key])
            if status != "done":
                raise RuntimeError(
                    f"Pattern status is {status!r} in {npz_path}; expected 'done'"
                )

        patterns_key = "patterns" if standard else f"{base}_patterns"
        times_key = "times" if standard else f"{base}_pattern_times"
        ch_names_key = "ch_names" if standard else f"{base}_pattern_ch_names"
        patterns = np.asarray(data[patterns_key], dtype=float)
        times = np.asarray(data[times_key], dtype=float)
        ch_names = np.asarray(data[ch_names_key], dtype=str)
        ch_pos_key = "ch_pos" if standard else f"{base}_pattern_ch_pos"
        ch_pos = (
            np.asarray(data[ch_pos_key], dtype=float)
            if ch_pos_key in data.files
            else None
        )
        classes_key = "classes" if standard else f"{base}_pattern_classes"
        classes = (
            np.asarray(data[classes_key])
            if classes_key in data.files
            else np.asarray([])
        )
        subject = (
            _scalar_text(data["sub"])
            if "sub" in data.files
            else _scalar_text(data["subject"])
            if "subject" in data.files
            else Path(npz_path).parent.name
        )
        if not standard and "conf" in pattern_prefix:
            if "confidence_rule" not in data.files or utils.confidence_rule_polarity(_scalar_text(data["confidence_rule"])) != "high_ge":
                raise ValueError("Legacy confidence pattern signs need explicit sign correction or refit")
        standard_meta = None
        pattern_metadata = None
        if standard:
            metadata_keys = (
                "load_data", "decode_type", "decode_method", "label_definition",
                "epoch_pattern", "baseline", "crop", "resample_hz", "cv_description", "preprocessing_schema",
            )
            missing_meta = [key for key in metadata_keys if key not in data.files]
            if missing_meta:
                raise KeyError(f"{npz_path} is missing standard metadata: {missing_meta}")
            if _scalar_text(data["decode_type"]) == "w1" and utils.confidence_rule_polarity(_scalar_text(data["label_definition"])) != "high_ge":
                raise ValueError("Legacy/low-positive patterns require centered fixed-model recomputation; sign flips cannot repair the extraction")
            standard_meta = {
                "load_data": _scalar_text(data["load_data"]),
                "decode_type": _scalar_text(data["decode_type"]),
                "decode_method": _scalar_text(data["decode_method"]),
                "label_definition": _scalar_text(data["label_definition"]).split(" (w1=")[0],
                "epoch_pattern": _scalar_text(data["epoch_pattern"]),
                "baseline": np.asarray(data["baseline"], dtype=float),
                "crop": np.asarray(data["crop"], dtype=float),
                "resample_hz": float(np.asarray(data["resample_hz"]).item()),
                "cv_description": _scalar_text(data["cv_description"]),
                "preprocessing_schema": _scalar_text(data["preprocessing_schema"]),
            }
            pattern_metadata = _validate_standard_pattern_source(npz_path, data, patterns, times, classes)

    validate_pattern_bundle(patterns, times, ch_names, ch_pos=ch_pos)
    return {
        "subject": subject,
        "path": os.path.abspath(npz_path),
        "patterns": patterns,
        "times": times,
        "ch_names": ch_names,
        "ch_pos": ch_pos,
        "classes": classes,
        "standard_meta": standard_meta,
        "pattern_metadata": pattern_metadata,
    }


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _configured_pattern_model():
    return dict(scaler='StandardScaler', penalty='l1', solver='liblinear', class_weight='balanced',
                C=float(CS.DEFAULT_LOGREG_C), max_iter=int(CS.DEFAULT_MAX_ITER),
                random_state=int(CS.DEFAULT_RANDOM_STATE))


def _json_scalar(data, key):
    try:
        value = json.loads(_scalar_text(data[key]))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError('Missing or invalid pattern/model metadata: '+key) from error
    if not isinstance(value, dict):
        raise ValueError('Model metadata must be a JSON object: '+key)
    return value


def _w1_threshold(rule):
    match = re.search(r'\(w1=([^()]+)\)\s*$', rule)
    if match is None:
        raise ValueError('Matching subject w1 threshold is required in score/pattern labels')
    value = float(match.group(1))
    if not np.isfinite(value):
        raise ValueError('Nonfinite score/pattern w1 threshold')
    return value


def _validate_standard_pattern_source(npz_path, data, patterns, times, classes):
    """Check the centered extraction and its unchanged companion AUC archive.

    Historical score files do not establish their exact classifier or trial
    identities; retain that limitation rather than inventing missing provenance.
    """
    expected = dict(pattern_schema=PATTERN_SCHEMA, pattern_transform=PATTERN_TRANSFORM,
                    pattern_fit_scope=PATTERN_FIT_SCOPE)
    for key, value in expected.items():
        if key not in data.files or _scalar_text(data[key]) != value:
            raise ValueError('Expected new centered pattern schema/transform; recompute patterns: '+key)
    model = _json_scalar(data, 'pattern_model_json')
    if model != _configured_pattern_model():
        raise ValueError('Pattern classifier configuration differs from configured fixed L1 model')
    if not np.array_equal(classes, [0, 1]):
        raise ValueError('Centered standard patterns require binary classes [0, 1]')
    for key, shape in [('filters', patterns.shape), ('standardized_filters', patterns.shape), ('intercepts', times.shape)]:
        if key not in data.files or np.shape(data[key]) != shape or not np.isfinite(data[key]).all():
            raise ValueError('Missing or invalid centered pattern extraction: '+key)
    name = Path(npz_path).name
    suffix = '_patterns_'+CATEGORY+'.npz'
    if not name.endswith(suffix):
        raise ValueError('Standard pattern filename does not identify its category')
    score_name = name[:-len(suffix)]+'_scores_'+CATEGORY+'.npz'
    expected_core = '_'.join(_scalar_text(data[key]) for key in ('sub', 'load_data', 'decode_type', 'decode_method'))
    if name != expected_core + suffix:
        raise ValueError('Pattern filename/subject/condition metadata mismatch')
    for key in ('score_reference_file', 'score_reference_sha256', 'score_fit_label_definition',
                'score_label_relation', 'score_model_validation'):
        if key not in data.files:
            raise ValueError('Missing companion AUC provenance: '+key)
    if _scalar_text(data['score_reference_file']) != score_name:
        raise ValueError('Pattern references a different score archive')
    score_path = Path(npz_path).with_name(score_name)
    if not score_path.is_file() or _file_sha256(score_path) != _scalar_text(data['score_reference_sha256']):
        raise ValueError('Companion score archive missing or SHA256 changed')
    with np.load(score_path, allow_pickle=False) as score:
        scalar_keys = ('sub', 'load_data', 'decode_type', 'decode_method', 'epoch_pattern',
                       'resample_hz', 'cv_description', 'preprocessing_schema', 'n_trials')
        for key in scalar_keys:
            if key not in data.files or key not in score.files or not np.array_equal(data[key], score[key]):
                raise ValueError('Score/pattern metadata mismatch: '+key)
        for key in ('baseline', 'crop', 'behavior_sessions', 'eeg_sessions'):
            if key not in data.files or key not in score.files or not np.array_equal(data[key], score[key]):
                raise ValueError('Score/pattern preprocessing/session mismatch: '+key)
        if ('times' not in score.files or score['times'].shape != times.shape
                or not np.allclose(score['times'], times, rtol=0., atol=1e-12)):
            raise ValueError('Score/pattern time axis mismatch')
        pattern_label = _scalar_text(data['label_definition'])
        score_label = _scalar_text(score['label_definition'])
        if _scalar_text(data['score_fit_label_definition']) != score_label:
            raise ValueError('Original score label provenance changed')
        target = _scalar_text(data['decode_type'])
        relation = 'same'
        if target == 'w1':
            if utils.confidence_rule_polarity(pattern_label) != 'high_ge':
                raise ValueError('Corrected patterns must use the high-positive w1 label')
            utils.confidence_auc_partition_rule(score_label)
            if not np.isclose(_w1_threshold(pattern_label), _w1_threshold(score_label), rtol=0., atol=1e-12):
                raise ValueError('Score/pattern individual w1 thresholds differ')
            if utils.confidence_rule_polarity(score_label) != 'high_ge':
                relation = 'binary_complement'
        elif pattern_label != score_label:
            raise ValueError('Score/pattern targets differ')
        if _scalar_text(data['score_label_relation']) != relation:
            raise ValueError('Score label complement relation is not supported by archived labels')
        model_validation = _scalar_text(data['score_model_validation'])
        if 'decoding_model_json' in score.files:
            if _json_scalar(score, 'decoding_model_json') != model or model_validation != 'recorded_model_matches':
                raise ValueError('Archived score classifier differs from the pattern classifier')
        elif model_validation != 'legacy_score_model_not_recorded':
            raise ValueError('Legacy AUC archive cannot independently establish its classifier')
    trial_validation = (_scalar_text(data['score_trial_validation']) if 'score_trial_validation' in data.files
                        else 'legacy_count_sessions_time_only')
    if trial_validation not in ('legacy_count_sessions_time_only', 'aligned_trial_keys_and_saved_decoding_labels'):
        raise ValueError('Unknown archived trial validation contract')
    behavior_metadata = {}
    behavior_fields = ('score_behavior_file', 'score_behavior_sha256')
    if any(key in data.files for key in behavior_fields):
        if not all(key in data.files for key in behavior_fields):
            raise ValueError('Incomplete companion behavior CSV provenance')
        behavior_name = expected_core + '_behavior_' + CATEGORY + '.csv'
        behavior_path = Path(npz_path).with_name(behavior_name)
        if (_scalar_text(data['score_behavior_file']) != behavior_name or not behavior_path.is_file()
                or _file_sha256(behavior_path) != _scalar_text(data['score_behavior_sha256'])):
            raise ValueError('Companion behavior CSV missing or SHA256 changed')
        behavior_metadata = {key: _scalar_text(data[key]) for key in behavior_fields}
    if trial_validation == 'aligned_trial_keys_and_saved_decoding_labels' and not behavior_metadata:
        raise ValueError('Exact trial alignment claim requires hashed saved behavior CSV')
    return dict(expected, pattern_model_json=json.dumps(model, sort_keys=True, separators=(',', ':')),
                score_reference_file=score_name, score_reference_sha256=_scalar_text(data['score_reference_sha256']),
                score_fit_label_definition=score_label, score_label_relation=relation,
                score_model_validation=model_validation, score_trial_validation=trial_validation,
                polarity='high_label_positive_low_label_negative' if target == 'w1' else 'positive_class_1_negative_class_0',
                interpretation='classifier_signal_association_not_activation_or_ERP_difference', **behavior_metadata)


def _validate_cross_subject_consistency(bundles):
    reference = bundles[0]
    for bundle in bundles[1:]:
        if not np.array_equal(bundle["ch_names"], reference["ch_names"]):
            raise ValueError(
                "channel order mismatch between subjects: "
                f"{reference['subject']} vs {bundle['subject']}"
            )
        if bundle["times"].shape != reference["times"].shape or not np.allclose(
            bundle["times"], reference["times"], rtol=0.0, atol=1e-12
        ):
            raise ValueError(
                "time axis mismatch between subjects: "
                f"{reference['subject']} vs {bundle['subject']}"
            )
        ref_classes = reference["classes"]
        cur_classes = bundle["classes"]
        if ref_classes.size and cur_classes.size and not np.array_equal(
            cur_classes, ref_classes
        ):
            raise ValueError(
                "class order mismatch between subjects: "
                f"{reference['subject']} {ref_classes.tolist()} vs "
                f"{bundle['subject']} {cur_classes.tolist()}"
            )
        if reference.get("standard_meta") is not None:
            if bundle.get("standard_meta") is None:
                raise ValueError("Only some subject files contain standard metadata")
            ref_meta = reference["standard_meta"]
            cur_meta = bundle["standard_meta"]
            if (
                any(
                    cur_meta[key] != ref_meta[key]
                    for key in (
                        "load_data", "decode_type", "decode_method", "label_definition",
                        "epoch_pattern", "resample_hz", "cv_description", "preprocessing_schema",
                    )
                )
                or not np.array_equal(cur_meta["baseline"], ref_meta["baseline"])
                or not np.array_equal(cur_meta["crop"], ref_meta["crop"])
            ):
                raise ValueError("decoding or preprocessing metadata mismatch between subjects")


def _build_info(ch_names, ch_pos, montage_name, reference_fif):
    if reference_fif:
        epochs = mne.read_epochs(reference_fif, preload=False, verbose=False)
        missing = [name for name in ch_names if name not in epochs.ch_names]
        if missing:
            raise ValueError(
                f"Reference FIF is missing requested channels: {missing[:10]}"
            )
        picks = mne.pick_channels(epochs.ch_names, list(ch_names), ordered=True)
        return mne.pick_info(epochs.info, picks, copy=True)

    info = mne.create_info(list(ch_names), sfreq=1.0, ch_types="eeg")
    if ch_pos is not None:
        montage = mne.channels.make_dig_montage(
            ch_pos={name: pos for name, pos in zip(ch_names, ch_pos)},
            coord_frame="head",
        )
        info.set_montage(montage, on_missing="raise")
    else:
        montage = mne.channels.make_standard_montage(montage_name)
        info.set_montage(montage, on_missing="raise")
    return info



def _invalidate_pattern_figures(figure_dir, pattern_prefix, tmin=None, tmax=None, recursive=False):
    """Remove only this plotter's exact derived PNG names inside its directory."""
    root = Path(figure_dir)
    if not root.is_dir():
        return
    interval = (re.escape(f'{pattern_prefix}_{tmin:.3f}_{tmax:.3f}s') if tmin is not None else
                re.escape(pattern_prefix) + r'_-?\d+\.\d{3}_-?\d+\.\d{3}s')
    owned = re.compile(r'^' + interval + r'_(?:topo_[+-]?\d+ms|time_resolved_panel)_'
                       + re.escape(CATEGORY) + r'\.png$')
    for path in (root.rglob('*.png') if recursive else root.glob('*.png')):
        if path.is_file() and owned.fullmatch(path.name):
            path.unlink()


def _save_time_resolved_outputs(
    figure_dir,
    result_dir,
    pattern_prefix,
    tmin,
    tmax,
    subjects,
    ch_names,
    selected_times,
    subject_patterns,
    sign_multipliers,
    group_mean,
    group_sem,
    info,
    classes,
    pattern_metadata=None,
    channel_statistics=None,
):
    """Save numeric outputs to results and PNG figures to figures."""
    os.makedirs(figure_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)
    stem = f"{pattern_prefix}_{tmin:.3f}_{tmax:.3f}s"
    selected_times = np.asarray(selected_times, dtype=float)
    vmax = common_symmetric_vmax(group_mean)
    pattern_metadata = dict(pattern_metadata or {})
    pattern_kind = ('Centered Haufe' if pattern_metadata.get('pattern_schema') == PATTERN_SCHEMA else 'Legacy Haufe')
    provenance = json.loads(pattern_metadata.get('subject_pattern_provenance_json', '[]'))
    provenance_by_subject = {row['subject']: row for row in provenance}
    provenance_csv = os.path.join(result_dir, f'{stem}_pattern_provenance_discrete.csv')
    pd.DataFrame(provenance).to_csv(provenance_csv, index=False, encoding='utf-8-sig')

    npz_path = os.path.join(result_dir, f"{stem}_time_resolved_group_patterns_discrete.npz")
    np.savez_compressed(
        npz_path,
        pattern_prefix=np.asarray(pattern_prefix),
        tmin=np.asarray(tmin),
        tmax=np.asarray(tmax),
        selected_times=selected_times,
        selected_times_ms=selected_times * 1000.0,
        subjects=np.asarray(subjects, dtype=str),
        ch_names=np.asarray(ch_names, dtype=str),
        subject_patterns=subject_patterns,
        sign_multipliers=sign_multipliers,
        group_mean=group_mean,
        group_sem=group_sem,
        classes=np.asarray(classes),
        common_vmax=np.asarray(vmax),
        **({f"channel_{key}": np.asarray(value) for key, value in channel_statistics.items()}
           if channel_statistics is not None else {}),
        **{key: np.asarray(value) for key, value in pattern_metadata.items()},
    )

    # Group mean patterns: one row per channel, one column per selected time.
    group_df = pd.DataFrame({"channel": np.asarray(ch_names, dtype=str)})
    for key, value in pattern_metadata.items():
        group_df[key] = value
    for time_i, time_s in enumerate(selected_times):
        group_df[_time_label_ms(time_s)] = group_mean[:, time_i]
    group_csv = os.path.join(result_dir, f"{stem}_group_mean_by_time_discrete.csv")
    group_df.to_csv(group_csv, index=False, encoding="utf-8-sig")

    # Preserve every subject x time pattern value in a readable CSV.
    subject_rows = []
    for subject_i, subject in enumerate(subjects):
        for time_i, time_s in enumerate(selected_times):
            row = {
                "subject": subject,
                "time_s": float(time_s),
                "time_ms": int(round(float(time_s) * 1000.0)),
                "sign_multiplier": float(sign_multipliers[subject_i, time_i]),
                **pattern_metadata,
            }
            row.update(provenance_by_subject.get(subject, {}))
            row.update(
                {
                    str(ch): float(subject_patterns[subject_i, ch_i, time_i])
                    for ch_i, ch in enumerate(ch_names)
                }
            )
            subject_rows.append(row)
    subject_csv = os.path.join(result_dir, f"{stem}_subject_patterns_by_time_discrete.csv")
    pd.DataFrame(subject_rows).to_csv(subject_csv, index=False, encoding="utf-8-sig")

    statistics_paths = []
    if channel_statistics is not None:
        interval = channel_statistics["interval_mask"]
        stats_times = channel_statistics["tested_times"]
        full_means = channel_statistics["mean_pattern"]
        channel_csv = os.path.join(result_dir, f"{stem}_sustained_channels_discrete.csv")
        pd.DataFrame(dict(
            channel=ch_names,
            sustained_positive=channel_statistics["sustained_positive"],
            sustained_negative=channel_statistics["sustained_negative"],
            marker=np.where(channel_statistics["sustained_positive"], "white",
                            np.where(channel_statistics["sustained_negative"], "black", "")),
            interval_start_s=stats_times[interval][0],
            interval_end_s=stats_times[interval][-1],
            n_interval_samples=int(interval.sum()),
            min_mean_pattern=full_means[:, interval].min(axis=1),
            max_mean_pattern=full_means[:, interval].max(axis=1),
            worst_corrected_p=channel_statistics["pointwise_pvalues"][:, interval].max(axis=1),
            valid_at_all_interval_samples=channel_statistics["valid_cell_mask"][:, interval].all(axis=1),
        )).to_csv(channel_csv, index=False, encoding="utf-8-sig")
        time_csv = os.path.join(result_dir, f"{stem}_channel_time_statistics_discrete.csv")
        pd.DataFrame(dict(
            channel=np.repeat(ch_names, len(stats_times)),
            time_s=np.tile(stats_times, len(ch_names)),
            in_selected_interval=np.tile(interval, len(ch_names)),
            valid_test=channel_statistics["valid_cell_mask"].ravel(),
            mean_pattern=full_means.ravel(),
            t_obs=channel_statistics["pointwise_t_obs"].ravel(),
            p_corrected=channel_statistics["pointwise_pvalues"].ravel(),
        )).to_csv(time_csv, index=False, encoding="utf-8-sig")
        statistics_paths = [channel_csv, time_csv]

    summary_rows = []
    single_pngs = []

    for time_i, time_s in enumerate(selected_times):
        vector = group_mean[:, time_i]
        summary_rows.append(
            {
                "time_s": float(time_s),
                "time_ms": int(round(float(time_s) * 1000.0)),
                "n_subjects": len(subjects),
                "mean_abs_pattern": float(np.mean(np.abs(vector))),
                "max_abs_pattern": float(np.max(np.abs(vector))),
                "common_vmax": vmax,
                **pattern_metadata,
            }
        )

        fig = plot_time_resolved_panel(vector[:, None], info, [time_s], vmax=vmax,
            pattern_kind=pattern_kind, pattern_prefix=pattern_prefix, tmin=tmin, tmax=tmax,
            pattern_metadata=pattern_metadata, channel_statistics=channel_statistics)
        png_path = os.path.join(
            figure_dir,
            f"{stem}_topo_{_time_file_tag(time_s)}_discrete.png",
        )
        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        single_pngs.append(png_path)

    summary_csv = os.path.join(result_dir, f"{stem}_timepoint_summary_discrete.csv")
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False, encoding="utf-8-sig")

    fig = plot_time_resolved_panel(group_mean, info, selected_times, vmax=vmax,
        pattern_kind=pattern_kind, pattern_prefix=pattern_prefix, tmin=tmin, tmax=tmax,
        pattern_metadata=pattern_metadata, channel_statistics=channel_statistics)
    panel_path = os.path.join(figure_dir, f"{stem}_time_resolved_panel_discrete.png")
    fig.savefig(panel_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return [npz_path, group_csv, subject_csv, summary_csv, provenance_csv, panel_path] + statistics_paths + single_pngs


def run_group_time_resolved_topomaps(
    input_root,
    pattern_prefix,
    tmin,
    tmax,
    figure_dir,
    result_dir,
    step_ms=10.0,
    montage_name="standard_1020",
    reference_fif=None,
    sign_align=False,
    selected_load_data=load_data,
    selected_decode_type=decode_type,
    selected_decode_method=decode_method,
    legacy_discovery=False,
    subjects=None,
    reference_times=None,
    cluster_source='externally_selected_interval',
    channel_permutations=10000,
    channel_alpha=.05,
    channel_seed=12345,
):
    """Draw group Haufe topomaps at fixed real-sample intervals."""
    if not legacy_discovery and selected_decode_type == 'w1' and sign_align:
        raise ValueError('Formal high-positive w1 patterns forbid arbitrary --sign-align flips')
    _invalidate_pattern_figures(figure_dir, pattern_prefix, tmin, tmax)
    if legacy_discovery:
        paths = discover_pattern_files(input_root, pattern_prefix)
        rejected = {}
    else:
        paths, rejected = utils.discover_standard_results(
            input_root,
            selected_load_data,
            selected_decode_type,
            selected_decode_method,
            "patterns",
        )
        if not paths:
            raise RuntimeError(
                f"No standard pattern files found; rejected={rejected}"
            )
    if subjects is not None:
        subjects = list(subjects)
        if not subjects or len(set(subjects)) != len(subjects):
            raise ValueError("Expected a nonempty unique group subject list")
        if not legacy_discovery:
            paths = [path for path in paths if Path(path).name.split("_", 1)[0] in subjects]
    bundles = [load_subject_pattern(path, pattern_prefix) for path in paths]
    if subjects is not None:
        by_subject = {bundle["subject"]: bundle for bundle in bundles}
        if len(by_subject) != len(bundles):
            raise ValueError("Duplicate subject patterns in the requested group")
        missing = sorted(set(subjects).difference(by_subject))
        if missing:
            raise ValueError(f"Missing patterns for group subjects: {missing}; recover them using 3.0")
        bundles = [by_subject[subject] for subject in subjects]
    if not bundles:
        raise ValueError("No subject patterns available")
    bundles.sort(key=lambda item: item["subject"])
    _validate_cross_subject_consistency(bundles)
    if reference_times is not None:
        expected_times = np.asarray(reference_times, dtype=float)
        if (expected_times.shape != bundles[0]["times"].shape
                or not np.allclose(expected_times, bundles[0]["times"], rtol=0., atol=1e-9)):
            raise ValueError("Pattern time axis differs from the group cluster time axis")
    os.makedirs(result_dir, exist_ok=True)
    pd.DataFrame([{"subject": key, "reason": reason} for key, reason in rejected.items()],
                 columns=["subject", "reason"]).to_csv(
        os.path.join(result_dir, "rejected_subjects_discrete.csv"), index=False)
    pd.DataFrame({"subject": [bundle["subject"] for bundle in bundles]}).to_csv(
        os.path.join(result_dir, "included_subjects_discrete.csv"), index=False)
    pd.DataFrame(columns=["subject", "reason"]).to_csv(
        os.path.join(result_dir, "skipped_subjects_discrete.csv"), index=False)

    first = bundles[0]
    if (not legacy_discovery and selected_decode_type == 'w1' and len(first['times']) > 1
            and not np.allclose(np.diff(first['times']), .01, rtol=0., atol=1e-9)):
        raise ValueError('Formal w1 topomaps require a complete 100 Hz (10 ms) fitted time axis')
    time_indices, selected_times = select_time_indices(
        first["times"], tmin, tmax, step_ms=step_ms
    )
    result = compute_time_resolved_group_patterns(
        bundles, time_indices, sign_align=sign_align
    )

    ch_pos = first["ch_pos"]
    if ch_pos is None:
        positions = [bundle["ch_pos"] for bundle in bundles]
        if any(pos is not None for pos in positions):
            raise ValueError("Only some subject files contain channel positions")
    else:
        for bundle in bundles[1:]:
            if bundle["ch_pos"] is None or not np.allclose(
                bundle["ch_pos"], ch_pos, rtol=0.0, atol=1e-7
            ):
                raise ValueError("channel positions mismatch between subjects")

    info = _build_info(
        ch_names=first["ch_names"],
        ch_pos=ch_pos,
        montage_name=montage_name,
        reference_fif=reference_fif,
    )

    metadata = [dict(subject=bundle['subject'], **(bundle.get('pattern_metadata') or {})) for bundle in bundles]
    first_meta = first.get('pattern_metadata') or {}
    shared_metadata = {key: first_meta[key] for key in ('pattern_schema', 'pattern_transform', 'pattern_fit_scope',
                       'pattern_model_json', 'polarity', 'interpretation') if key in first_meta}
    shared_metadata.update(cluster_source=cluster_source,
        score_model_validation=';'.join(sorted({row.get('score_model_validation', 'not_established') for row in metadata})),
        score_trial_validation=';'.join(sorted({row.get('score_trial_validation', 'not_established') for row in metadata})),
        subject_pattern_provenance_json=json.dumps(metadata, sort_keys=True, separators=(',', ':')))
    channel_statistics = None
    if not legacy_discovery and selected_decode_type == "w1":
        channel_statistics = sustained_channel_statistics(
            np.stack([bundle["patterns"] for bundle in bundles]), first["times"], tmin, tmax,
            n_permutations=channel_permutations, alpha=channel_alpha, seed=channel_seed,
        )
        print("[CHANNELS] sustained positive (white): " +
              ", ".join(first["ch_names"][channel_statistics["sustained_positive"]]))
        print("[CHANNELS] sustained negative (black): " +
              ", ".join(first["ch_names"][channel_statistics["sustained_negative"]]))
    shared_metadata.update(
        category=CATEGORY,
        load_data=selected_load_data, decode_type=selected_decode_type,
        decode_method=selected_decode_method, sampling_step_ms=float(step_ms),
        visualization_schema=('sliding-haufe-sustained-sign-v1' if channel_statistics is not None
                              else 'sliding-haufe-time-resolved-v1'),
        channel_marker_semantics=('white=positive_all_interval_samples;black=negative_all_interval_samples'
                                  if channel_statistics is not None else 'not_tested'),
        plot_style='mne-local-field-inner-schematic-head-v4',
        plot_extrapolate='local',
        plot_head_outline_scale=SCHEMATIC_HEAD_SCALE,
        plot_geometry='unchanged_EEG_sensor_positions_with_schematic_inner_head',
    )
    try:
        paths_out = _save_time_resolved_outputs(
            figure_dir=figure_dir,
            result_dir=result_dir,
            pattern_prefix=pattern_prefix,
            tmin=tmin,
            tmax=tmax,
            subjects=[bundle["subject"] for bundle in bundles],
            ch_names=first["ch_names"],
            selected_times=selected_times,
            subject_patterns=result["subject_patterns"],
            sign_multipliers=result["sign_multipliers"],
            group_mean=result["group_mean"],
            group_sem=result["group_sem"],
            info=info,
            classes=first["classes"], pattern_metadata=shared_metadata,
            channel_statistics=channel_statistics,
        )
    except Exception:
        _invalidate_pattern_figures(figure_dir, pattern_prefix, tmin, tmax)
        raise
    print(f"[INFO] subjects included: {len(bundles)}")
    print(f"[INFO] selected time points: {len(selected_times)}")
    print(
        "[INFO] selected times (ms): "
        + ", ".join(str(int(round(t * 1000.0))) for t in selected_times)
    )
    for path in paths_out:
        print(f"[SAVE] {os.path.abspath(path)}")
    if rejected:
        rejection_path = os.path.join(result_dir, "rejected_subjects_discrete.csv")
        pd.DataFrame(
            [{"subject": subject, "reason": reason} for subject, reason in sorted(rejected.items())]
        ).to_csv(rejection_path, index=False, encoding="utf-8-sig")
        print(f"[SAVE] {os.path.abspath(rejection_path)}")
    return paths_out



def build_arg_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Draw group-average Haufe patterns every 10 ms within a selected AUC cluster. "
            "Standard w1 maps mark channels significant with a consistent sign at "
            "every sample, using two-sided max-|t| correction over all channels and fitted times."
        )
    )
    parser.add_argument('--channel-analysis', action='store_true',
                        help='New aligned-model pattern/weight and held-out channel dependence mode; '
                             'run --channel-analysis --help for its options.')
    parser.add_argument(
        "--input-root", default=str(INPUT_ROOT),
        help="Subject pattern NPZ root (default: %(default)s).",
    )
    parser.add_argument(
        "--pattern",
        default="patterns",
        help=(
            "Condition prefix, e.g. t1_resp_conf_correct_trials. "
            "The script reads <prefix>_patterns keys."
        ),
    )
    parser.add_argument(
        "--tmin",
        type=float,
        default=None,
        help="Manual significant-cluster start (s); omit both bounds to read the 4.0 results.",
    )
    parser.add_argument(
        "--tmax",
        type=float,
        default=None,
        help="Manual significant-cluster end (s); must be supplied with --tmin.",
    )
    parser.add_argument(
        "--group-root", default=None,
        help=f"Matching 4.0 group result root (default: {GROUP_ROOT}).",
    )
    parser.add_argument(
        "--figure-dir",
        default=None,
        help="PNG directory override; default: category figure root / condition / interval.",
    )
    parser.add_argument(
        "--result-dir",
        default=None,
        help="CSV/NPZ directory override; default: category result root / condition / interval.",
    )
    parser.add_argument("--montage", default="standard_1020")
    parser.add_argument("--load-data", default=load_data, choices=sorted(CS.LOCK_CONFIGS))
    parser.add_argument("--decode-type", default=decode_type, choices=sorted(CS.VALID_DECODE_TYPES))
    parser.add_argument("--decode-method", default=decode_method, choices=sorted(CS.VALID_DECODE_METHODS))
    parser.add_argument("--channel-permutations", type=int, default=10000,
                        help="w1 channel max-|t| sign-flip permutations (default: %(default)s).")
    parser.add_argument("--channel-alpha", type=float, default=.05,
                        help="Corrected channel/time significance level (default: %(default)s).")
    parser.add_argument("--channel-seed", type=int, default=12345)
    parser.add_argument(
        "--legacy-discovery", action="store_true",
        help="Discover historical multi-condition bundles by inspecting every NPZ.",
    )
    parser.add_argument(
        "--reference-fif",
        default=None,
        help="Optional epochs FIF whose EEG Info should be used for plotting.",
    )
    parser.add_argument(
        "--sign-align",
        action="store_true",
        help=(
            "Flip subjects anticorrelated with the first subject. Not recommended "
            "when class coding is already consistent."
        ),
    )
    return parser


def resolve_output_dirs(args):
    """Keep explicit paths or separate category defaults by condition/window."""
    condition = f"{args.load_data}_{args.decode_type}_{args.decode_method}"
    interval = f"{args.pattern}_{args.tmin:.3f}_{args.tmax:.3f}s"
    figure_dir = (args.figure_dir if args.figure_dir is not None
                  else str(FIGURE_ROOT / condition / interval))
    result_dir = (args.result_dir if args.result_dir is not None
                  else str(RESULT_ROOT / condition / interval))
    return figure_dir, result_dir


def load_significant_group_clusters(args):
    """Read verified 1D cluster intervals from the matching 4.0 artifacts."""
    if args.legacy_discovery or args.pattern != "patterns":
        raise ValueError("Legacy pattern bundles require explicit --tmin and --tmax")
    if args.group_root is None and Path(args.input_root).resolve() != INPUT_ROOT.resolve():
        raise ValueError("Custom pattern input needs a matching --group-root or explicit time bounds")
    root = Path(args.group_root) if args.group_root is not None else GROUP_ROOT
    condition = f"{args.load_data}_{args.decode_type}_{args.decode_method}"
    folder = root / condition
    summary_path = root / f"{condition}_summary_{CATEGORY}.csv"
    csv_path = folder / f"{condition}_clusters_{CATEGORY}.csv"
    npz_path = folder / f"{condition}_group_cluster_perm_{CATEGORY}.npz"
    for path in (summary_path, csv_path, npz_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing 4.0 result: {path}. Run 4.0.group_sliding_all_cluster.py "
                f"--load-data {args.load_data} --decode-type {args.decode_type} first, "
                "or supply both --tmin and --tmax for a confirmed interval.")
    summary = pd.read_csv(summary_path)
    summary_columns = {"condition", "status", "n_subjects", "subjects", "n_clusters",
                       "n_sig_clusters_p05", "min_cluster_p"}
    if (not summary_columns.issubset(summary.columns)
            or len(summary) != 1 or str(summary.iloc[0]["condition"]) != condition):
        raise ValueError("Group summary does not match the requested condition")
    if str(summary.iloc[0]["status"]).strip().lower() != "done":
        raise ValueError("Group summary status is not successful; rerun 4.0 before plotting")
    with np.load(npz_path, allow_pickle=False) as bundle:
        required = {"condition", "subjects", "times", "cluster_p_values", "alpha"}
        if not required.issubset(bundle.files):
            raise ValueError("Group NPZ lacks condition, subjects, time or cluster metadata")
        if str(np.asarray(bundle["condition"]).item()) != condition:
            raise ValueError("Group NPZ condition does not match the requested condition")
        members = np.asarray(bundle["subjects"], dtype=str)
        times = np.asarray(bundle["times"], dtype=float)
        p_values = np.asarray(bundle["cluster_p_values"], dtype=float)
        alpha = float(np.asarray(bundle["alpha"]).item())
    if (members.ndim != 1 or len(members) < 2 or len(set(members)) != len(members)
            or any(not str(subject).startswith("sub") or not str(subject)[3:].isdigit() for subject in members)
            or float(summary.iloc[0]["n_subjects"]) != len(members)):
        raise ValueError("Invalid or inconsistent group subject list")
    if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError("Invalid group time axis")
    if (p_values.ndim != 1 or not np.isfinite(p_values).all()
            or np.any((p_values < 0) | (p_values > 1)) or not 0 < alpha < 1):
        raise ValueError("Invalid group cluster p-values or alpha")
    completed = summary.iloc[0]
    summary_members = [subject.strip() for subject in str(completed["subjects"]).split(",")]
    if (len(summary_members) != len(members) or len(set(summary_members)) != len(summary_members)
            or set(summary_members) != set(members)):
        raise ValueError("Group summary subjects disagree with the group NPZ; rerun 4.0")
    if (float(completed["n_clusters"]) != len(p_values)
            or float(completed["n_sig_clusters_p05"]) != int((p_values < alpha).sum())):
        raise ValueError("Group summary cluster counts disagree with the group NPZ; rerun 4.0")
    summary_min_p = float(completed["min_cluster_p"])
    if (p_values.size and not np.isclose(summary_min_p, p_values.min(), rtol=1e-9, atol=1e-12)
            or not p_values.size and not np.isnan(summary_min_p)):
        raise ValueError("Group summary minimum cluster p-value disagrees with the group NPZ; rerun 4.0")
    try:
        clusters = pd.read_csv(csv_path)
    except pd.errors.EmptyDataError:
        if p_values.size:
            raise ValueError("Empty cluster CSV conflicts with the saved group NPZ")
        clusters = pd.DataFrame()
    if len(clusters) != len(p_values):
        raise ValueError("Cluster CSV and NPZ have different numbers of clusters")
    required_columns = {"cluster_index", "cluster_p", "start_index", "end_index",
                        "start_time", "end_time", "n_timepoints"}
    if len(clusters) and not required_columns.issubset(clusters.columns):
        raise ValueError("Cluster CSV is missing required columns")

    def integer(value, name):
        value = float(value)
        if not np.isfinite(value) or not value.is_integer():
            raise ValueError(f"Invalid cluster {name}")
        return int(value)

    intervals, seen = [], set()
    for row in clusters.to_dict("records"):
        index = integer(row["cluster_index"], "index")
        start = integer(row["start_index"], "start index")
        end = integer(row["end_index"], "end index")
        count = integer(row["n_timepoints"], "timepoint count")
        if index in seen or not 0 <= index < len(p_values):
            raise ValueError("Invalid or duplicate cluster index")
        seen.add(index)
        if not 0 <= start <= end < len(times) or count != end - start + 1:
            raise ValueError("Cluster indices do not define a contiguous group time interval")
        p_value = float(row["cluster_p"])
        if (not np.isfinite(p_value)
                or not np.isclose(p_value, p_values[index], rtol=1e-9, atol=1e-12)
                or not np.isclose(float(row["start_time"]), times[start], rtol=0., atol=1e-9)
                or not np.isclose(float(row["end_time"]), times[end], rtol=0., atol=1e-9)):
            raise ValueError("Cluster CSV disagrees with group NPZ p-values or time axis")
        if p_values[index] < alpha:
            intervals.append(dict(cluster_index=index, cluster_p=float(p_values[index]),
                                  tmin=float(times[start]), tmax=float(times[end])))
    intervals.sort(key=lambda item: (item["tmin"], item["cluster_index"]))
    return dict(intervals=intervals, subjects=members.tolist(), times=times, alpha=alpha,
                condition=condition, summary_csv=str(summary_path), clusters_csv=str(csv_path),
                group_npz=str(npz_path))


def main():
    # Opt-in aligned-model channel summaries never write the legacy pattern roots.
    import sys
    if '--channel-analysis' in sys.argv[1:]:
        from channel_attribution_cli import main as channel_main
        return channel_main()
    parser = build_arg_parser()
    args = parser.parse_args()
    utils.resolve_decoding_request(
        "sub0", args.load_data, args.decode_type, args.decode_method
    )
    if args.decode_method != "sliding":
        raise ValueError("31.0 only accepts decode_method='sliding'.")
    if (args.tmin is None) != (args.tmax is None):
        parser.error("Supply both --tmin and --tmax, or omit both for automatic group clusters")
    if args.tmin is not None and (not np.isfinite([args.tmin, args.tmax]).all() or args.tmin > args.tmax):
        parser.error("Manual time bounds must be finite with --tmin <= --tmax")
    if not args.legacy_discovery and args.decode_type == 'w1' and args.sign_align:
        parser.error('Formal high-positive w1 patterns forbid --sign-align')
    if (args.channel_permutations < 2 or not 0 < args.channel_alpha < 1
            or not 0 <= args.channel_seed < 2 ** 32):
        parser.error("Use at least 2 permutations, alpha between 0 and 1, and an unsigned 32-bit seed")
    common = dict(input_root=args.input_root, pattern_prefix=args.pattern, step_ms=STEP_MS,
                  montage_name=args.montage, reference_fif=args.reference_fif,
                  sign_align=args.sign_align, selected_load_data=args.load_data,
                  selected_decode_type=args.decode_type, selected_decode_method=args.decode_method,
                  legacy_discovery=args.legacy_discovery,
                  channel_permutations=args.channel_permutations,
                  channel_alpha=args.channel_alpha, channel_seed=args.channel_seed,
                  cluster_source='4.0_group_auc_cluster' if args.tmin is None else 'manual_interval_not_tested_here')
    if args.tmin is not None:
        figure_dir, result_dir = resolve_output_dirs(args)
        run_group_time_resolved_topomaps(tmin=args.tmin, tmax=args.tmax,
            figure_dir=figure_dir, result_dir=result_dir, **common)
        return 0

    condition = f"{args.load_data}_{args.decode_type}_{args.decode_method}"
    if args.figure_dir is None:
        _invalidate_pattern_figures(FIGURE_ROOT / condition, args.pattern, recursive=True)
    report_root = Path(args.result_dir) if args.result_dir is not None else RESULT_ROOT / condition
    report_root.mkdir(parents=True, exist_ok=True)
    report_path = report_root / f"auto_cluster_selection_{CATEGORY}.csv"

    def save_report(rows):
        pd.DataFrame(rows).to_csv(report_path, index=False, encoding="utf-8-sig")

    save_report([dict(condition=condition, status="pending")])
    try:
        selection = load_significant_group_clusters(args)
    except Exception as error:
        save_report([dict(condition=condition, status="error", error=str(error))])
        raise
    provenance = {key: selection[key] for key in ("condition", "alpha", "summary_csv", "clusters_csv", "group_npz")}
    if not selection["intervals"]:
        save_report([dict(provenance, status="no_significant_clusters")])
        print(f"[SKIP] {condition}: no significant group clusters; no new topomaps drawn")
        return 0
    rows = []
    for interval in selection["intervals"]:
        chosen = argparse.Namespace(**vars(args))
        chosen.tmin, chosen.tmax = interval["tmin"], interval["tmax"]
        figure_dir, result_dir = resolve_output_dirs(chosen)
        rows.append(dict(provenance, **interval, status="pending",
                         figure_dir=figure_dir, result_dir=result_dir))
    save_report(rows)
    for row in rows:
        print(f"[CLUSTER] {condition} #{row['cluster_index']}: "
              f"{row['tmin']:.6f} to {row['tmax']:.6f} s, p={row['cluster_p']:.6g}")
        try:
            run_group_time_resolved_topomaps(tmin=row["tmin"], tmax=row["tmax"],
                figure_dir=row["figure_dir"], result_dir=row["result_dir"],
                subjects=selection["subjects"], reference_times=selection["times"], **common)
            row["status"] = "done"
        except Exception as error:
            row.update(status="error", error=str(error))
            print(f"[ERROR] cluster {row['cluster_index']}: {error}")
        save_report(rows)
    if any(row["status"] == "error" for row in rows):
        raise RuntimeError(f"Some cluster topomaps failed; inspect {report_path}")
    return 0


if __name__ == "__main__":
    main()
