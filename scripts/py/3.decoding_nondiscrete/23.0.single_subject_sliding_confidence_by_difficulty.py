"""Independent entry for the original confidence-by-difficulty sliding analysis."""
import argparse
from pathlib import Path
import re

import numpy as np

import common_settings as CS
import temporal_inputs
from temporal_generalization import atomic_save_npz, model_metadata
import utils

sub = "sub18"
n_jobs = 1

PREFIXES = tuple(f"{lock}_conf_{subset}" for lock in ("t1_resp", "t2_stim")
                 for subset in ("all", "easy", "hard"))


def source_helpers():
    return temporal_inputs._source_module("standard")


def run_subject(subject, n_jobs=1):
    if re.fullmatch(r"sub\d+", str(subject)) is None or n_jobs < 1:
        raise ValueError("Use a subject such as sub79 and positive n_jobs")
    path = Path(CS.RESULTS_ROOT) / "decoding_confidence_by_difficulty_nondiscrete" / subject / (
        subject + "_confidence_by_difficulty_scores_nondiscrete.npz")
    model = utils.make_fixed_logreg_classifier(CS.DEFAULT_RANDOM_STATE,
        c_value=CS.DEFAULT_LOGREG_C, max_iter=CS.DEFAULT_MAX_ITER)
    model_json, _ = model_metadata(model, "fixed_logreg")
    metadata = dict(subject=subject, difficulty_sliding_schema="difficulty-sliding-v1",
        metric="roc_auc", chance_level=CS.CHANCE_LEVEL, model_json=model_json,
        preprocessing_schema=CS.PREPROCESSING_SCHEMA, baseline=np.asarray(CS.S1_BASELINE_WINDOW),
        crop_r1=np.asarray(CS.LOCK_CONFIGS["r1"]["crop"]), crop_s2=np.asarray(CS.LOCK_CONFIGS["s2"]["crop"]),
        resample_hz=CS.DEFAULT_RESAMPLE_HZ, n_splits=CS.DEFAULT_N_SPLITS,
        test_size=CS.DEFAULT_TEST_SIZE, random_state=CS.DEFAULT_RANDOM_STATE,
        logreg_c=CS.DEFAULT_LOGREG_C, fit_par_model=CS.FIT_PAR_MODEL,
        confidence_rule=CS.CONFIDENCE_RULE, difficulty_rule=CS.DIFFICULTY_RULE,
        difficulty_threshold=CS.DIFFICULTY_THRESHOLD, n_jobs=n_jobs)

    def invalidate(reason):
        payload = dict(metadata)
        for prefix in PREFIXES:
            payload[prefix + "_status"] = "error"
            payload[prefix + "_message"] = reason
        atomic_save_npz(path, payload)

    invalidate("Run interrupted before completion")
    try:
        source = source_helpers()
        data = source.load_subject_common(subject, include_sliding_extensions=False)
        source.run_confidence_by_difficulty(data, n_jobs=n_jobs)
        with path.open("rb") as stream, np.load(stream, allow_pickle=False) as saved:
            payload = {key: saved[key].copy() for key in saved.files}
        payload.update(metadata)
        atomic_save_npz(path, payload)
    except BaseException as error:
        invalidate(repr(error))
        raise
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", default=sub)
    parser.add_argument("--n-jobs", type=int, default=n_jobs)
    args = parser.parse_args(argv)
    path = run_subject(args.subject, args.n_jobs)
    print("[SAVE]", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
