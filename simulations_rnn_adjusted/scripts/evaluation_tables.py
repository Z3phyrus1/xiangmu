#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build tabular outputs for dual-decision behavioural evaluation."""

from typing import Any, Dict

import numpy as np
import pandas as pd


TRIAL_COLUMNS = [
    "s1", "abs_s1", "d1", "label1", "response1", "acc1", "confidence1", "h1",
    "s2", "abs_s2", "d2", "label2", "response2", "acc2", "p2_positive",
    "response2_no_memory", "acc2_no_memory", "p2_positive_no_memory",
]


def build_trial_dataframe(records: Dict[str, np.ndarray], seed: int) -> pd.DataFrame:
    """Return one row per simulated trial, with the seed stored explicitly."""
    missing = [name for name in TRIAL_COLUMNS if name not in records]
    if missing:
        raise KeyError(f"Missing trial columns: {missing}")

    df = pd.DataFrame({name: np.asarray(records[name]) for name in TRIAL_COLUMNS})
    df.insert(0, "seed", int(seed))
    return df


def _bin_counts(values: np.ndarray, bins: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    bins = np.asarray(bins, dtype=float)
    counts = np.zeros(len(bins) - 1, dtype=int)
    for i in range(len(bins) - 1):
        if i == len(bins) - 2:
            mask = (values >= bins[i]) & (values <= bins[i + 1])
        else:
            mask = (values >= bins[i]) & (values < bins[i + 1])
        counts[i] = int(np.sum(mask))
    return counts


def build_binned_dataframe(
    records: Dict[str, np.ndarray],
    bins: np.ndarray,
    summary: Dict[str, Any],
    seed: int,
) -> pd.DataFrame:
    """Return exactly the binned values used by the main accuracy plot."""
    bins = np.asarray(bins, dtype=float)
    centers = (bins[:-1] + bins[1:]) / 2.0

    return pd.DataFrame(
        {
            "seed": int(seed),
            "bin": np.arange(1, len(bins), dtype=int),
            "d_lower": bins[:-1],
            "d_upper": bins[1:],
            "d_center": centers,
            "n_decision1": _bin_counts(records["d1"], bins),
            "n_decision2": _bin_counts(records["d2"], bins),
            "decision1_accuracy": np.asarray(summary["acc1_binned"], dtype=float),
            "decision2_accuracy_memory": np.asarray(summary["acc2_binned"], dtype=float),
            "decision2_accuracy_h1_zero": np.asarray(
                summary["acc2_no_memory_binned"], dtype=float
            ),
            "t2_minus_t1": np.asarray(summary["t2_minus_t1_binned"], dtype=float),
            "memory_gain": np.asarray(summary["memory_gain_binned"], dtype=float),
        }
    )
