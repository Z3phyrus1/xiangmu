"""Align ERP accuracy to raw trial markers without trusting legacy selection arrays.

The existing wide behavior table retains within-session trial order. Verify that
order against both response marker sequences, then map saved EEG sample/code
pairs to stimulus trials. Raw EEG waveforms are neither loaded nor modified.
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {"id", "id_sess", "seq", "acc1", "acc2", "r1", "r2"}
ALIGNMENT_METHOD = "raw_marker_sample_code_and_behavior_response_order"
EPOCH_NAME = re.compile(
    r"^clean_epochs_(task[12])_ICA_(sub\d+)_(.+_sess(\d+))-epo\.fif$", re.I
)


def _require_columns(frame):
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError("Behavior table is missing columns: {}".format(missing))


def load_behavior(path):
    """Read the project's semicolon-delimited wide table without sorting rows."""
    frame = pd.read_csv(Path(path), sep=";")
    _require_columns(frame)
    return frame


def _behavior_block(behavior, subject_number, session):
    _require_columns(behavior)
    ids = pd.to_numeric(behavior["id"], errors="coerce")
    session_ids = behavior["id_sess"].astype(str)
    sessions = pd.to_numeric(session_ids.str.extract(r"(\d+)$", expand=False),
                             errors="coerce")
    block = behavior.loc[(ids == subject_number) & (sessions == session)].copy()
    if block.empty:
        raise ValueError("No behavior for sub{} session {}".format(subject_number, session))
    if (block["id_sess"].nunique(dropna=False) != 1
            or block["seq"].isna().any() or block["seq"].nunique(dropna=False) != 1):
        raise ValueError("Behavior is ambiguous: multiple id_sess/seq blocks for one session")
    for column in ("acc1", "acc2", "r1", "r2"):
        values = pd.to_numeric(block[column], errors="coerce")
        if not values.isin([0, 1]).all():
            raise ValueError("Behavior {} must contain finite binary 0/1 labels".format(column))
        block[column] = values.astype(int)
    return block.reset_index(drop=True)


def _marker_trials(path, subject_number, session):
    """Return [trial, six-marker position, (zero-based sample, event code)]."""
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not re.match(r"Mk\d+=", line):
            continue
        fields = line.split("=", 1)[1].split(",")
        if fields[0] == "New Segment":
            continue
        marker_code = re.fullmatch(r"[SR]\s*(\d+)", fields[1]) if len(fields) >= 3 else None
        if fields[0] not in ("Stimulus", "Response") or marker_code is None:
            raise ValueError("Unsupported raw marker in {}: {}".format(path, line))
        try:
            sample = int(fields[2]) - 1  # BrainVision positions are one-based.
        except ValueError as exc:
            raise ValueError("Invalid raw marker sample: {}".format(line)) from exc
        rows.append((sample, int(marker_code.group(1))))
    if not rows or len(rows) % 6:
        raise ValueError("Raw marker count must form complete six-marker trials")
    markers = np.asarray(rows, dtype=np.int64)
    if markers[0, 0] < 0 or np.any(np.diff(markers[:, 0]) <= 0):
        raise ValueError("Raw marker samples must be nonnegative and strictly increasing")
    trials = markers.reshape(-1, 6, 2)
    codes = trials[:, :, 1]
    s1_codes, s2_codes = ((21, 22), (11, 12)) if (subject_number + session) % 2 == 0 else ((11, 12), (21, 22))
    if not np.isin(codes[:, 0], s1_codes).all() or not np.isin(codes[:, 3], s2_codes).all():
        raise ValueError("Raw stimulus markers do not match subject/session task order")
    if not np.isin(codes[:, [2, 5]], [1, 2]).all():
        raise ValueError("Raw response markers must be 1 or 2")
    if not np.array_equal(codes[:, 1], codes[:, 0] + 6) or not np.array_equal(codes[:, 4], codes[:, 3] + 6):
        raise ValueError("Raw stimulus offset markers must equal onset code + 6")
    return trials


def align_correct_trials(epochs, epoch_path, behavior, raw_dir, subject, lock, session):
    """Return an accuracy mask and per-epoch audit for S1 or S2.

    ``raw_dir`` is the project data/eeg directory. Missing or ambiguous sources,
    reordered trials, and unmatched event identities raise ValueError; there is
    deliberately no fallback to ordinal EEG rows, selection arrays or drop logs.
    """
    lock = str(lock).upper()
    if lock not in ("S1", "S2"):
        raise ValueError("Accuracy alignment supports only S1 and S2")
    subject_match = re.fullmatch(r"sub(\d+)", str(subject), re.I)
    filename = EPOCH_NAME.fullmatch(Path(epoch_path).name)
    if subject_match is None or filename is None:
        raise ValueError("Unrecognized subject or clean stimulus epoch filename")
    subject_number = int(subject_match.group(1))
    task, file_subject, recording, file_session = filename.groups()
    session = int(session)
    if (file_subject.lower() != str(subject).lower() or int(file_session) != session
            or task.lower() != ("task1" if lock == "S1" else "task2")):
        raise ValueError("Epoch filename differs from requested subject/lock/session")
    block = _behavior_block(behavior, subject_number, session)
    # Match the original preprocessing */*.vhdr depth, excluding nested backups.
    candidates = sorted((Path(raw_dir) / str(subject)).glob("*/{}-raw.vmrk".format(recording)))
    if len(candidates) != 1:
        raise ValueError("Expected one raw marker file for {}, found {}".format(recording, len(candidates)))
    marker_path = candidates[0]
    trials = _marker_trials(marker_path, subject_number, session)
    if len(block) != len(trials):
        raise ValueError("Behavior rows ({}) differ from raw trial count ({})".format(len(block), len(trials)))
    for column, position in (("r1", 2), ("r2", 5)):
        if not np.array_equal(block[column].to_numpy(), trials[:, position, 1] - 1):
            raise ValueError("Behavior {} response order differs from raw markers".format(column))
    position = 0 if lock == "S1" else 3
    lookup = {tuple(pair): trial for trial, pair in enumerate(trials[:, position, :])}
    events = np.asarray(epochs.events)
    if events.ndim != 2 or events.shape[1] != 3 or len(events) == 0:
        raise ValueError("Epoch events must be a nonempty n-by-3 array")
    indices = []
    for sample, _, code in events:
        trial = lookup.get((sample, code))
        if trial is None:
            raise ValueError("Epoch sample/code ({}, {}) has no matching {} marker".format(sample, code, lock))
        indices.append(trial)
    indices = np.asarray(indices, dtype=int)
    if np.any(np.diff(indices) <= 0):
        raise ValueError("Epoch trial identities are duplicated or reordered")
    selected = block.iloc[indices]
    accuracy = "acc1" if lock == "S1" else "acc2"
    mask = selected[accuracy].to_numpy() == 1
    audit = pd.DataFrame({
        "epoch_index": np.arange(len(indices)), "trial_index": indices,
        "id_sess": selected["id_sess"].to_numpy(),
        "acc1": selected["acc1"].to_numpy(), "acc2": selected["acc2"].to_numpy(),
        "keep": mask, "raw_marker_file": str(marker_path.resolve()),
        "alignment_method": ALIGNMENT_METHOD,
        "event_sample": events[:, 0], "event_code": events[:, 2],
        "selected_accuracy": accuracy,
    })
    return mask, audit
