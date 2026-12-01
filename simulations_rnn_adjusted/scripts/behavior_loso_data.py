"""Strict raw behavioral input for the independent LOSO GRU analysis.

Only dual trials enter this analysis. Each trial has one motion and one
orientation decision; observed choices are read from ``rr``. The public paired
table deliberately excludes calibrated evidence, accuracy and response times.
"""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd


_KEYS = ["subject", "session", "block", "trial"]
_OUTPUT_COLUMNS = _KEYS + [
    "raw_s1", "raw_s2", "task1", "task2", "r1", "r2", "trial_uid",
]
_TASKS = ("motion", "orientation")
_MISSING_KEYS = {
    "", "na", "n/a", "nan", "none", "null", "<na>",
    "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity",
}


def _frame_from_rows(rows: list[list[str]]) -> pd.DataFrame:
    if not rows:
        raise ValueError("Behavior table is empty")
    header = [str(value).strip().lstrip("\ufeff") for value in rows[0]]
    if not header or any(not value for value in header):
        raise ValueError("Behavior table has a missing column name")
    if len(set(header)) != len(header):
        raise ValueError("Behavior table contains duplicate column names")
    for number, row in enumerate(rows[1:], start=2):
        if len(row) != len(header) or not any(str(value).strip() for value in row):
            raise ValueError(f"Malformed behavior row {number}: expected {len(header)} fields")
    return pd.DataFrame(rows[1:], columns=header)


def _parse_delimited(text: str) -> pd.DataFrame:
    try:
        dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=",;\t")
        rows = list(csv.reader(io.StringIO(text, newline=""), dialect=dialect, strict=True))
    except (csv.Error, IndexError) as exc:
        raise ValueError("Cannot parse the delimited behavior table") from exc
    return _frame_from_rows(rows)


def _read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls", ".xlsm"}:
        # header=None prevents pandas from silently renaming duplicate headers.
        sheet = pd.read_excel(path, header=None, dtype=str, keep_default_na=False)
        if sheet.empty:
            raise ValueError("Behavior table is empty")
        if sheet.shape[1] == 1:
            return _parse_delimited("\n".join(sheet.iloc[:, 0].tolist()))
        return _frame_from_rows(sheet.values.tolist())
    return _parse_delimited(path.read_text(encoding="utf-8-sig"))


def _require_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Behavior table is missing required columns: {', '.join(missing)}")


def _finite_numeric(values: pd.Series, label: str) -> np.ndarray:
    try:
        result = pd.to_numeric(values, errors="raise").to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain finite numeric values") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"{label} must contain finite numeric values")
    return result


def _binary(values: pd.Series, label: str) -> np.ndarray:
    result = _finite_numeric(values, label)
    if not np.isin(result, [0, 1]).all():
        raise ValueError(f"{label} must be binary (0 or 1)")
    return result.astype(np.int64)


def _identifier(value: object, label: str) -> str:
    if pd.isna(value):
        raise ValueError(f"Missing {label} trial identifier")
    result = str(value).strip()
    if result.lower() in _MISSING_KEYS:
        raise ValueError(f"Missing or nonfinite {label} trial identifier")
    # Excel may represent an integral identity as '1.0'; canonicalize this
    # representation without coercing textual identifiers such as 'S01'.
    if re.fullmatch(r"[+-]?\d+\.0+", result):
        result = result.split(".", maxsplit=1)[0]
    return result


def _tasks(values: pd.Series, label: str) -> np.ndarray:
    result = values.map(lambda value: str(value).strip().lower()).to_numpy(dtype=object)
    if not np.isin(result, _TASKS).all():
        raise ValueError(f"{label} must contain only motion or orientation tasks")
    return result


def load_behavior_trials(path: str | Path) -> pd.DataFrame:
    """Read and pair dual decision rows without silently discarding bad trials.

    Supports ordinary comma/semicolon/tab tables, ordinary Excel tables, and
    workbooks whose single column stores semicolon-delimited records. Identity
    columns are canonical strings. Non-dual rows (``dual=0``) are explicitly out
    of scope; every ``dual=1`` row must participate in exactly one valid pair.
    """
    source = _read_table(path)
    required = [
        "id", "session", "block", "trial", "dual", "decision", "task",
        "signed_coherence", "signed_mu", "rr",
    ]
    _require_columns(source, required)
    dual = _binary(source["dual"], "dual")
    selected = source.loc[dual == 1, required].copy()
    if selected.empty:
        raise ValueError("Behavior table contains no dual trials")
    selected = selected.rename(columns={"id": "subject"})
    for key in _KEYS:
        selected[key] = selected[key].map(lambda value, name=key: _identifier(value, name))
    decisions = _finite_numeric(selected["decision"], "decision")
    if not np.isin(decisions, [1, 2]).all():
        raise ValueError("Dual trials require decision 1 or 2")
    selected["decision"] = decisions.astype(np.int64)
    selected["task"] = _tasks(selected["task"], "task")
    selected["choice"] = _binary(selected["rr"], "rr")
    selected["raw_evidence"] = np.nan
    for task, column in [("motion", "signed_coherence"), ("orientation", "signed_mu")]:
        mask = selected["task"] == task
        selected.loc[mask, "raw_evidence"] = _finite_numeric(selected.loc[mask, column], column)
    if selected.duplicated(_KEYS + ["decision"]).any():
        raise ValueError("Duplicate decision rows for a dual trial")
    counts = selected.groupby(_KEYS, sort=False, dropna=False).size()
    if not (counts == 2).all():
        raise ValueError("Unpaired/orphan dual decision rows")
    first = selected.loc[selected.decision == 1].set_index(_KEYS)
    second = selected.loc[selected.decision == 2].set_index(_KEYS)
    if len(first) * 2 != len(selected) or not first.index.sort_values().equals(second.index.sort_values()):
        raise ValueError("Every dual trial must have exactly decisions 1 and 2")
    second = second.reindex(first.index)
    if (first["task"].to_numpy() == second["task"].to_numpy()).any():
        raise ValueError("Every dual trial must have one motion and one orientation task")
    paired = first.index.to_frame(index=False)
    for name, frame in [("1", first), ("2", second)]:
        paired["raw_s" + name] = frame["raw_evidence"].to_numpy(dtype=np.float64)
        paired["task" + name] = frame["task"].to_numpy()
        paired["r" + name] = frame["choice"].to_numpy(dtype=np.int64)
    paired["trial_uid"] = [
        json.dumps(list(key), ensure_ascii=False, separators=(",", ":"))
        for key in paired[_KEYS].itertuples(index=False, name=None)
    ]
    paired = paired.sort_values(_KEYS, kind="stable").reset_index(drop=True)
    if not paired["trial_uid"].is_unique or 2 * len(paired) != len(selected):
        raise ValueError("Dual trial pairing lost or duplicated input rows")
    return paired[_OUTPUT_COLUMNS]


def _paired_evidence(trials: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    _require_columns(trials, ["raw_s1", "raw_s2", "task1", "task2"])
    raw = np.column_stack([
        _finite_numeric(trials["raw_s1"], "raw_s1"),
        _finite_numeric(trials["raw_s2"], "raw_s2"),
    ])
    tasks = np.column_stack([_tasks(trials["task1"], "task1"), _tasks(trials["task2"], "task2")])
    if (tasks[:, 0] == tasks[:, 1]).any():
        raise ValueError("Every dual trial must have one motion and one orientation task")
    return raw, tasks


def fit_stimulus_scaler(train: pd.DataFrame) -> dict[str, float]:
    """Fit separate zero-preserving RMS scales on supplied TRAIN rows only.

    The caller supplies the training partition. Both decisions are pooled by
    task; this function neither reads held-out data nor fits a centering term.
    """
    raw, tasks = _paired_evidence(train)
    if len(train) == 0:
        raise ValueError("Cannot fit stimulus scales on an empty training set")
    scales = {}
    for task in _TASKS:
        values = raw[tasks == task]
        maximum = float(np.max(np.abs(values)))
        if maximum <= 0:
            raise ValueError(f"{task} training RMS scale must be positive and finite")
        # This form avoids overflowing squares for otherwise finite input.
        scale = float(maximum * np.sqrt(np.mean(np.square(values / maximum))))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"{task} training RMS scale must be positive and finite")
        scales[task] = scale
    return scales


def make_sequences(trials: pd.DataFrame, scaler: Mapping[str, float]) -> np.ndarray:
    """Return float32 ``[trial, decision, channel]`` raw/task/stage/r1 inputs.

    Channels: [raw evidence / training task RMS, is_motion, is_second,
    previous_r1_signed]. Step 1 has stage=0 and previous choice=0; step 2 has
    stage=1 and observed r1 mapped to -1/+1. Labels and other columns are ignored.
    """
    raw, tasks = _paired_evidence(trials)
    _require_columns(trials, ["r1"])
    observed_r1 = _binary(trials["r1"], "r1")
    scales = {}
    for task in _TASKS:
        try:
            value = scaler[task]
            if np.ndim(value) != 0:
                raise ValueError("Scale must be scalar")
            value = float(value)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid or missing {task} stimulus scale") from exc
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{task} stimulus scale must be positive and finite")
        scales[task] = value
    result = np.zeros((len(trials), 2, 4), dtype=np.float32)
    motion = tasks == "motion"
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        scaled = raw / np.where(motion, scales["motion"], scales["orientation"])
        result[:, :, 0] = scaled
    if not np.isfinite(result).all():
        raise ValueError("Scaled physical evidence cannot be represented as finite float32 inputs")
    result[:, :, 1] = motion
    result[:, 1, 2] = 1
    result[:, 1, 3] = 2 * observed_r1 - 1
    return result
