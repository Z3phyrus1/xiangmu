#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create group-average EEG Haufe-pattern topomaps for a significant cluster.

This script does not determine statistical significance. ``--tmin`` and ``--tmax``
must define a time interval already identified as significant by a separate
group-level cluster-permutation test on subject decoding curves. Within that
cluster, the script plots the group-average Haufe pattern every 10 ms by default,
using real fitted time samples only and one common symmetric color scale.

PNG figures are written only to ``--figure-dir``. Numerical CSV/NPZ outputs are
written only to ``--result-dir``. Individual 10-ms maps visualize the temporal
evolution inside a significant cluster; they are not separate time-point
significance tests.

Example
-------
python 12.0.group_pattern_topomaps.py \
    --input-root ../../../results/decoding_idsess \
    --load-data r1 --decode-type acc --decode-method sliding \
    --tmin -0.45 --tmax -0.34 \
    --figure-dir ../../../figures/decoding_pattern_topomaps/cluster1 \
    --result-dir ../../../results/decoding_pattern_topomaps/cluster1
"""

from __future__ import annotations

import argparse
import os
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

load_data = "r1"
decode_type = "acc1"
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


def _time_label_ms(time_s):
    ms = int(round(float(time_s) * 1000.0))
    return f"{ms:+d} ms" if ms != 0 else "0 ms"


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
    candidates = sorted(glob(os.path.join(input_root, "**", "*.npz"), recursive=True))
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

        confidence = (_scalar_text(data["decode_type"]) == "w1" if standard and "decode_type" in data
                      else "conf" in base.lower() or "w1" in base.lower())
        if confidence:
            rule_key = "label_definition" if standard else "confidence_rule"
            if rule_key not in data or utils.confidence_rule_polarity(_scalar_text(data[rule_key])) != "high_ge":
                raise ValueError("confidence patterns require explicit high-positive provenance; legacy signed patterns need conversion or refitting")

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
        standard_meta = None
        if standard:
            metadata_keys = (
                "load_data", "decode_type", "decode_method", "label_definition",
                "epoch_pattern", "baseline", "crop", "resample_hz", "cv_description", "preprocessing_schema",
            )
            missing_meta = [key for key in metadata_keys if key not in data.files]
            if missing_meta:
                raise KeyError(f"{npz_path} is missing standard metadata: {missing_meta}")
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
    }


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
):
    """Save numeric outputs to results and PNG figures to figures."""
    os.makedirs(figure_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)
    stem = f"{pattern_prefix}_{tmin:.3f}_{tmax:.3f}s"
    selected_times = np.asarray(selected_times, dtype=float)
    vmax = common_symmetric_vmax(group_mean)

    npz_path = os.path.join(result_dir, f"{stem}_time_resolved_group_patterns.npz")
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
    )

    # Group mean patterns: one row per channel, one column per selected time.
    group_df = pd.DataFrame({"channel": np.asarray(ch_names, dtype=str)})
    for time_i, time_s in enumerate(selected_times):
        group_df[_time_label_ms(time_s)] = group_mean[:, time_i]
    group_csv = os.path.join(result_dir, f"{stem}_group_mean_by_time.csv")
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
            }
            row.update(
                {
                    str(ch): float(subject_patterns[subject_i, ch_i, time_i])
                    for ch_i, ch in enumerate(ch_names)
                }
            )
            subject_rows.append(row)
    subject_csv = os.path.join(result_dir, f"{stem}_subject_patterns_by_time.csv")
    pd.DataFrame(subject_rows).to_csv(subject_csv, index=False, encoding="utf-8-sig")

    summary_rows = []
    single_pngs = []
    class_text = ""
    if np.asarray(classes).size:
        class_text = f" | classes={np.asarray(classes).tolist()}"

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
            }
        )

        fig, ax = plt.subplots(figsize=(5.4, 4.9))
        image, _ = mne.viz.plot_topomap(
            vector,
            info,
            axes=ax,
            show=False,
            cmap="RdBu_r",
            vlim=(-vmax, vmax),
            contours=6,
            sensors=True,
        )
        ax.set_title(
            "Group-average Haufe pattern within significant cluster\n"
            f"{pattern_prefix} | {_time_label_ms(time_s)} "
            f"(n={len(subjects)}){class_text}"
        )
        fig.colorbar(image, ax=ax, shrink=0.78, label="Haufe pattern (a.u.)")
        fig.tight_layout()
        png_path = os.path.join(
            figure_dir,
            f"{stem}_topo_{_time_file_tag(time_s)}.png",
        )
        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        single_pngs.append(png_path)

    summary_csv = os.path.join(result_dir, f"{stem}_timepoint_summary.csv")
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False, encoding="utf-8-sig")

    n_times = len(selected_times)
    ncols = min(4 if n_times <= 16 else 6, n_times)
    nrows = int(np.ceil(n_times / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(2.75 * ncols + 1.1, 2.55 * nrows + 1.7),
        squeeze=False,
    )
    flat_axes = axes.ravel()
    last_image = None
    for time_i, time_s in enumerate(selected_times):
        ax = flat_axes[time_i]
        last_image, _ = mne.viz.plot_topomap(
            group_mean[:, time_i],
            info,
            axes=ax,
            show=False,
            cmap="RdBu_r",
            vlim=(-vmax, vmax),
            contours=4,
            sensors=True,
        )
        ax.set_title(_time_label_ms(time_s), fontsize=9)

    for ax in flat_axes[n_times:]:
        ax.axis("off")

    fig.suptitle(
        "Group-average Haufe patterns within significant cluster\n"
        f"{pattern_prefix}: {tmin * 1000:.0f} to {tmax * 1000:.0f} ms "
        f"(n={len(subjects)})",
        fontsize=13,
        y=0.985,
    )
    fig.subplots_adjust(top=0.88, bottom=0.06, hspace=0.42, wspace=0.18, right=0.86)
    if last_image is not None:
        cax = fig.add_axes([0.895, 0.18, 0.018, 0.64])
        fig.colorbar(
            last_image,
            cax=cax,
            label="Haufe pattern (a.u.)",
        )
    panel_path = os.path.join(figure_dir, f"{stem}_time_resolved_panel.png")
    fig.savefig(panel_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return [npz_path, group_csv, subject_csv, summary_csv, panel_path] + single_pngs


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
):
    """Draw group Haufe topomaps at fixed real-sample intervals."""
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
    os.makedirs(result_dir, exist_ok=True)
    pd.DataFrame([{"subject": key, "reason": reason} for key, reason in rejected.items()],
                 columns=["subject", "reason"]).to_csv(
        os.path.join(result_dir, "rejected_subjects.csv"), index=False)
    bundles = [load_subject_pattern(path, pattern_prefix) for path in paths]
    pd.DataFrame({"subject": [bundle["subject"] for bundle in bundles]}).to_csv(
        os.path.join(result_dir, "included_subjects.csv"), index=False)
    pd.DataFrame(columns=["subject", "reason"]).to_csv(
        os.path.join(result_dir, "skipped_subjects.csv"), index=False)
    bundles.sort(key=lambda item: item["subject"])
    _validate_cross_subject_consistency(bundles)

    first = bundles[0]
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
        classes=first["classes"],
    )
    print(f"[INFO] subjects included: {len(bundles)}")
    print(f"[INFO] selected time points: {len(selected_times)}")
    print(
        "[INFO] selected times (ms): "
        + ", ".join(str(int(round(t * 1000.0))) for t in selected_times)
    )
    for path in paths_out:
        print(f"[SAVE] {os.path.abspath(path)}")
    if rejected:
        rejection_path = os.path.join(result_dir, "rejected_subjects.csv")
        pd.DataFrame(
            [{"subject": subject, "reason": reason} for subject, reason in sorted(rejected.items())]
        ).to_csv(rejection_path, index=False, encoding="utf-8-sig")
        print(f"[SAVE] {os.path.abspath(rejection_path)}")
    return paths_out



def build_arg_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Draw group-average Haufe patterns every 10 ms within an externally "
            "confirmed group-significant cluster. Individual maps are descriptive "
            "within the significant cluster, not separate significance tests."
        )
    )
    parser.add_argument("--input-root", required=True)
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
        required=True,
        help="Start time (s) of the group-significant cluster, inclusive.",
    )
    parser.add_argument(
        "--tmax",
        type=float,
        required=True,
        help="End time (s) of the group-significant cluster, inclusive.",
    )
    parser.add_argument(
        "--figure-dir",
        required=True,
        help="Directory for PNG topomap figures only.",
    )
    parser.add_argument(
        "--result-dir",
        required=True,
        help="Directory for CSV/NPZ numerical outputs only.",
    )
    parser.add_argument("--montage", default="standard_1020")
    parser.add_argument("--load-data", default=load_data, choices=sorted(CS.LOCK_CONFIGS))
    parser.add_argument("--decode-type", default=decode_type, choices=sorted(CS.VALID_DECODE_TYPES))
    parser.add_argument("--decode-method", default=decode_method, choices=sorted(CS.VALID_DECODE_METHODS))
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
    """Return the required split figure/result output directories."""
    return args.figure_dir, args.result_dir


def main():
    args = build_arg_parser().parse_args()
    utils.resolve_decoding_request(
        "sub0", args.load_data, args.decode_type, args.decode_method
    )
    if args.decode_method != "sliding":
        raise ValueError("12.0 only accepts decode_method='sliding'.")
    figure_dir, result_dir = resolve_output_dirs(args)
    run_group_time_resolved_topomaps(
        input_root=args.input_root,
        pattern_prefix=args.pattern,
        tmin=args.tmin,
        tmax=args.tmax,
        figure_dir=figure_dir,
        result_dir=result_dir,
        step_ms=STEP_MS,
        montage_name=args.montage,
        reference_fif=args.reference_fif,
        sign_align=args.sign_align,
        selected_load_data=args.load_data,
        selected_decode_type=args.decode_type,
        selected_decode_method=args.decode_method,
        legacy_discovery=args.legacy_discovery,
    )


if __name__ == "__main__":
    main()
