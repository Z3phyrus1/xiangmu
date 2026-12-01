"""Shared S1 baseline contract. No waveform concatenation or MNE monkey-patching.

Canonical clean FIFs contain unbaselined samples on the real lock-relative
axis. S1 means are stored as microvolts in metadata (MNE serializes metadata
as JSON), then converted back to volts for subtraction. Exact means are also
saved by preprocessing in an audit NPZ. A None request means truly unbaselined
input, not a request to undo a previous correction.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import mne
import numpy as np
import pandas as pd

SCHEMA = 's1-common-mean-v2'
MEAN_PREFIX = 's1b_uV__'
SCHEMA_COL = 's1b_schema'
APPLIED_COL = 's1b_applied'
START_COL = 's1b_start_s'
END_COL = 's1b_end_s'


class BaselineDataError(RuntimeError):
    """Invalid baseline provenance, unsafe legacy input, or trial mismatch."""


@dataclass(frozen=True)
class BaselineBank:
    trial_keys: tuple[str, ...]
    ch_names: tuple[str, ...]
    means_v: np.ndarray
    window: tuple[float, float]
    sfreq: float
    n_samples: int


def _keys(epochs) -> list[str]:
    md = epochs.metadata
    if md is None or 'trial_key' not in md:
        raise BaselineDataError('Missing trial_key metadata; cannot infer trial matching from row counts.')
    if md['trial_key'].isna().any():
        raise BaselineDataError('Missing trial_key values.')
    keys = md['trial_key'].astype(str).tolist()
    if any(not key.strip() for key in keys):
        raise BaselineDataError('Empty trial_key values.')
    if len(set(keys)) != len(keys):
        raise BaselineDataError('Duplicate trial_key values; recordings/trials are not unambiguous.')
    return keys


def _window(value: Sequence[float]) -> tuple[float, float]:
    try:
        values = np.asarray(value, dtype=float)
    except (ValueError, TypeError) as exc:
        raise BaselineDataError('Baseline window must contain two finite times in S1 coordinates.') from exc
    if values.shape != (2,) or not np.isfinite(values).all() or values[0] >= values[1]:
        raise BaselineDataError('Baseline window must contain two increasing finite times.')
    return float(values[0]), float(values[1])


def compute_s1_baseline(epochs_s1, baseline=(-1.2, 0.0)) -> BaselineBank:
    """Compute one mean per original trial/channel, without modifying samples."""
    keys = _keys(epochs_s1)
    window = _window(baseline)
    if len(epochs_s1) == 0:
        raise BaselineDataError('No S1 epochs are available.')
    if epochs_s1.baseline is not None:
        raise BaselineDataError('S1 source already has a local baseline correction.')
    md = epochs_s1.metadata
    if 'lock' in md and not md['lock'].eq('s1').all():
        raise BaselineDataError('Baseline source must be S1 epochs, not a different lock.')
    if APPLIED_COL in md and md[APPLIED_COL].astype(bool).any():
        raise BaselineDataError('S1 source is already common-baseline corrected.')
    sfreq = float(epochs_s1.info['sfreq'])
    tol = .51 / sfreq
    if window[0] < epochs_s1.times[0] - tol or window[1] > epochs_s1.times[-1] + tol:
        raise BaselineDataError(f'S1 baseline window {window} is not present in full in the source epoch.')
    # MNE crop includes endpoints, matching the user's original [-1.2, 0] definition.
    data = epochs_s1.copy().crop(*window).get_data()
    if not np.isfinite(data).all():
        raise BaselineDataError('S1 baseline samples must be finite.')
    means = data.mean(axis=-1)
    return BaselineBank(tuple(keys), tuple(epochs_s1.ch_names), means, window, sfreq, data.shape[-1])


def attach_baseline_metadata(epochs, bank: BaselineBank, *, copy=True):
    """Match by trial key AND channel name. Missing matches are errors."""
    keys = _keys(epochs)
    if epochs.baseline is not None:
        raise BaselineDataError('Target already has a local baseline correction.')
    source_rows = {key: row for row, key in enumerate(bank.trial_keys)}
    if len(source_rows) != len(bank.trial_keys):
        raise BaselineDataError('Duplicate trial keys in the S1 baseline bank.')
    missing = [key for key in keys if key not in source_rows]
    if missing:
        raise BaselineDataError(f'Missing matching S1 baseline for {len(missing)} trial(s): {missing[:10]}')
    source_channels = {name: col for col, name in enumerate(bank.ch_names)}
    absent = [name for name in epochs.ch_names if name not in source_channels]
    if absent:
        raise BaselineDataError(f'Missing matching S1 baseline channels: {absent}')
    rows = [source_rows[key] for key in keys]
    cols = [source_channels[name] for name in epochs.ch_names]
    means = bank.means_v[np.ix_(rows, cols)]
    if not np.isfinite(means).all():
        raise BaselineDataError('Baseline means must be finite.')
    out = epochs.copy() if copy else epochs
    md = out.metadata.copy()
    md[SCHEMA_COL] = SCHEMA
    md[APPLIED_COL] = False
    md[START_COL], md[END_COL] = bank.window
    md['s1b_n_samples'] = bank.n_samples
    md['s1b_original_sfreq'] = bank.sfreq
    for idx, name in enumerate(out.ch_names):
        md[MEAN_PREFIX + name] = means[:, idx] * 1e6
    out.metadata = md
    out.info['description'] = SCHEMA + '; real lock time; S1 means in metadata; canonical clean samples unbaselined'
    return out


def validate_common_epochs(epochs, *, require_complete=False) -> None:
    """Reject old/mixed FIF formats rather than silently interpreting fake times."""
    md = epochs.metadata
    required = {SCHEMA_COL, APPLIED_COL, START_COL, END_COL, 'trial_key'}
    if md is None or not required.issubset(md.columns):
        raise BaselineDataError(
            'Missing common-S1 schema metadata. This is an old/unsupported FIF; '
            'rerun preprocessing with v2. Do not mix old concatenated epochs with v2 files.'
        )
    if not md[SCHEMA_COL].eq(SCHEMA).all():
        raise BaselineDataError('Mixed or unsupported common-S1 schema versions.')
    _keys(epochs)
    if epochs.baseline is not None:
        raise BaselineDataError('Detected a local MNE baseline; do not combine local and common-S1 correction.')
    if len(md) != len(epochs) or len(md) == 0:
        raise BaselineDataError('Empty epochs or metadata length mismatch.')
    if md[APPLIED_COL].isna().any() or not md[APPLIED_COL].isin([True, False]).all():
        raise BaselineDataError('Invalid baseline-applied flags.')
    if md[APPLIED_COL].nunique() != 1:
        raise BaselineDataError('Mixed baseline-corrected and uncorrected epochs.')
    windows = md[[START_COL, END_COL]].to_numpy(dtype=float)
    if not np.isfinite(windows).all() or not np.allclose(windows, windows[0], rtol=0, atol=1e-10):
        raise BaselineDataError('Mixed or nonfinite S1 baseline windows.')
    _window(windows[0])
    cols = [MEAN_PREFIX + name for name in epochs.ch_names]
    absent = [col for col in cols if col not in md]
    if absent:
        raise BaselineDataError(f'Missing baseline means for current channel names: {absent}')
    if not np.isfinite(md[cols].to_numpy(dtype=float)).all():
        raise BaselineDataError('Stored baseline means must be finite.')
    if require_complete:
        for column in ['trial_id', 'n_trials', 'recording']:
            if column not in md:
                raise BaselineDataError(f'Missing {column} needed for complete-trial checking.')
        for recording, block in md.groupby('recording', sort=False):
            expected = int(block['n_trials'].iloc[0])
            if not block['n_trials'].eq(expected).all() or not np.array_equal(block.trial_id.to_numpy(), np.arange(expected)):
                raise BaselineDataError(f'{recording}: incomplete/reordered clean trials; behavior must be aligned by trial_id.')


def apply_analysis_baseline(epochs, baseline=None, *, copy=False):
    """Apply the saved S1 mean, not a time window in the target epoch.

    `baseline` denotes the source S1 window. It must match the window used in
    preprocessing. Repeating the same non-None request is a no-op. A None
    request accepts only uncorrected data, avoiding a false no-baseline claim.
    MNE's local `epochs.baseline` remains None intentionally; provenance is
    recorded in `epochs.metadata['s1b_applied']`.
    """
    validate_common_epochs(epochs)
    already = bool(epochs.metadata[APPLIED_COL].iloc[0])
    if baseline is None:
        if already:
            raise BaselineDataError('Data are already baseline corrected. Read the canonical clean FIF for a baseline=None analysis.')
        return epochs.copy() if copy else epochs
    requested = _window(baseline)
    stored = epochs.metadata[[START_COL, END_COL]].iloc[0].to_numpy(dtype=float)
    if not np.allclose(requested, stored, rtol=0, atol=1e-10):
        raise BaselineDataError(
            f'Requested S1 window {requested} differs from stored window {tuple(stored)}. '
            'Recompute preprocessing to use a different source window; do not select a target-local window.'
        )
    out = epochs.copy() if copy else epochs
    if already:
        return out
    out.load_data()
    means_v = out.metadata[[MEAN_PREFIX + name for name in out.ch_names]].to_numpy(dtype=float) * 1e-6
    # Controlled in-place sample update preserves all MNE event/selection/drop_log
    # and channel metadata; no rebuilding EpochsArray or relabeling time samples.
    out._data -= means_v[:, :, np.newaxis]
    md = out.metadata.copy()
    md[APPLIED_COL] = True
    out.metadata = md
    return out


def read_epochs_checked(path, preload=True, verbose=False, **kwargs):
    """Read a v2 FIF. Never infer a baseline from old file names/time extents."""
    epochs = mne.read_epochs(path, preload=preload, verbose=verbose, **kwargs)
    validate_common_epochs(epochs)
    return epochs


def save_baseline_bank(path, bank: BaselineBank) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, schema=np.asarray(SCHEMA), trial_keys=np.asarray(bank.trial_keys),
                        ch_names=np.asarray(bank.ch_names), baseline_mean_v=bank.means_v,
                        source_window_s=np.asarray(bank.window), sfreq=bank.sfreq, n_samples=bank.n_samples)
