"""Cross-lock functional decoding with shared-trial outer-CV independence.

Training uses only source-lock training trials.  Testing uses only target-lock
held-out trials identified by the same original trial keys.  Source and target
time axes remain independent, including rectangular matrices.
"""
import hashlib
import importlib
import json
from pathlib import Path
import re
from time import perf_counter
import traceback
import warnings
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from mne.decoding import GeneralizingEstimator
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import ConvergenceWarning

import common_settings as CS
from temporal_generalization import (
    InsufficientData, _jsonable, _outer_splits, _validate_input,
    _validate_options, atomic_save_npz, model_metadata,
)

CATEGORY = "nondiscrete"
SCHEMA = "functional-cross-lock-generalization-v1"
FORWARD_PAIRS = (("s1", "r1"), ("s1", "s2"), ("r1", "s2"))


def _input_module():
    return importlib.import_module("cross_generalization_inputs")


class _WarningAuditedEstimator(BaseEstimator):
    """Capture warnings in the process that actually fits each time estimator."""
    def __init__(self, estimator):
        self.estimator = estimator

    @property
    def _estimator_type(self):
        return self.estimator._estimator_type

    def __sklearn_tags__(self):
        # sklearn >= 1.6 identifies classifiers through tags instead of only
        # _estimator_type. Delegate both classifier and Ridge-regressor tags;
        # lazy imports keep older sklearn scoring paths compatible.
        from copy import deepcopy
        from sklearn.utils import get_tags
        return deepcopy(get_tags(getattr(self, "estimator_", self.estimator)))

    @property
    def classes_(self):
        return self.estimator_.classes_

    def fit(self, X, y, **fit_params):
        self.estimator_ = clone(self.estimator)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            self.estimator_.fit(X, y, **fit_params)
        self.warning_records_ = [dict(category=item.category.__name__, message=str(item.message),
                                      filename=item.filename, lineno=item.lineno) for item in caught]
        self.convergence_warning_count_ = sum(issubclass(item.category, ConvergenceWarning) for item in caught)
        for item in caught:
            warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def decision_function(self, X):
        return self.estimator_.decision_function(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def _validate_pair(X_train, X_test, y, train_times, test_times, scoring,
                   n_splits, test_size, random_state, n_jobs, min_class_n):
    if (isinstance(random_state, (bool, np.bool_))
            or not isinstance(random_state, (int, np.integer))
            or not 0 <= random_state < 2 ** 32):
        raise ValueError("random_state must be an unsigned 32-bit integer seed")
    if scoring == "roc_auc" and (isinstance(min_class_n, (bool, np.bool_))
            or not isinstance(min_class_n, (int, np.integer)) or min_class_n < 2):
        raise ValueError("min_class_n must be an integer of at least two for ROC-AUC")
    X_train, y, train_times = _validate_input(
        X_train, y, train_times, scoring, n_splits, test_size, n_jobs, min_class_n)
    X_test, target_y, test_times = _validate_input(
        X_test, y, test_times, scoring, n_splits, test_size, n_jobs, min_class_n)
    if X_train.shape[:2] != X_test.shape[:2] or not np.array_equal(y, target_y):
        raise ValueError("Source and target must have the same aligned trial and channel dimensions")
    return X_train, X_test, y, train_times, test_times


def run_cross_decoding(X_train, X_test, y, train_times, test_times, estimator,
                       n_splits=100, test_size=.2, random_state=12345,
                       scoring="roc_auc", n_jobs=1, min_class_n=2,
                       condition_name="cross-lock generalization"):
    """Fit source training trials, then score only target held-out trials.

    Row t is trained relative to the source event; column u is evaluated relative
    to a different event.  A numerical matrix diagonal is therefore not exported
    as a sliding curve.  CV-fold SEM is descriptive and is not a subject count.
    """
    X_train, X_test, y, train_times, test_times = _validate_pair(
        X_train, X_test, y, train_times, test_times, scoring,
        n_splits, test_size, random_state, n_jobs, min_class_n)
    cv_kind, splits = _outer_splits(X_train, y, scoring, n_splits, test_size, random_state)
    scores, warning_counts, warning_records = [], [], []
    start = perf_counter()
    print("[CROSS START] %s; trials=%d channels=%d train_times=%d test_times=%d splits=%d scoring=%s" %
          (condition_name, len(y), X_train.shape[1], len(train_times), len(test_times), n_splits, scoring), flush=True)
    for number, (train, test) in enumerate(splits, 1):
        before = perf_counter()
        print("[CV %d/%d] %s FIT SOURCE; train=%d target_holdout=%d" %
              (number, n_splits, condition_name, len(train), len(test)), flush=True)
        decoder = GeneralizingEstimator(_WarningAuditedEstimator(estimator),
                                         scoring=scoring, n_jobs=n_jobs, verbose=False)
        decoder.fit(X_train[train], y[train])
        print("[CV %d/%d] SCORE TARGET; fit_seconds=%.1f" %
              (number, n_splits, perf_counter() - before), flush=True)
        matrix = np.asarray(decoder.score(X_test[test], y[test]), dtype=float)
        if matrix.shape != (len(train_times), len(test_times)) or not np.isfinite(matrix).all():
            raise ValueError("Invalid rectangular cross-lock score matrix")
        if scoring == "roc_auc" and np.any((matrix < 0.) | (matrix > 1.)):
            raise ValueError("ROC-AUC matrix values must lie between zero and one")
        scores.append(matrix)
        warning_counts.append([item.convergence_warning_count_ for item in decoder.estimators_])
        warning_records.extend(dict(split=number - 1, train_time_index=t, **record)
                               for t, item in enumerate(decoder.estimators_) for record in item.warning_records_)
        elapsed = perf_counter() - start
        print("[CV %d/%d] DONE; elapsed_seconds=%.1f estimated_remaining_seconds=%.1f" %
              (number, n_splits, elapsed, elapsed / number * (n_splits-number)), flush=True)
    scores = np.stack(scores)
    warning_counts = np.asarray(warning_counts, dtype=int)
    return dict(scores_raw=scores, scores_mean=scores.mean(axis=0),
                scores_sem=(scores.std(axis=0, ddof=1) / np.sqrt(len(scores))
                            if len(scores) > 1 else np.zeros_like(scores[0])),
                train_times=train_times.copy(), test_times=test_times.copy(),
                train_indices=np.stack([pair[0] for pair in splits]),
                test_indices=np.stack([pair[1] for pair in splits]), cv_kind=cv_kind,
                convergence_warning_counts=warning_counts,
                convergence_warning_count=int(warning_counts.sum()),
                warning_records_json=json.dumps(warning_records, sort_keys=True),
                chance_level=.5 if scoring == "roc_auc" else 0.)


def _identity(subject, spec):
    identity = {"schema": SCHEMA, "category": CATEGORY, "subject": subject}
    for key in ("family", "condition", "lock", "target", "subset", "session_set", "scoring",
                "chance_level", "source", "model_kind", "train_lock", "test_lock"):
        identity[key] = spec[key]
    return identity


def result_path(root, subject, spec):
    for value in (subject, spec["family"], spec["condition"]):
        if re.fullmatch(r"[A-Za-z0-9_]+", str(value)) is None:
            raise ValueError("Unsafe result identity: %r" % value)
    return Path(root) / subject / spec["family"] / (
        "%s_%s_cross_generalization_%s.npz" % (subject, spec["condition"], CATEGORY))


def _array_fingerprint(*arrays):
    digest = hashlib.sha256()
    for values in arrays:
        array = np.ascontiguousarray(values)
        digest.update(str((array.shape, array.dtype.str)).encode("utf-8"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _prepare(subject, spec, loaded, n_splits, test_size, random_state, n_jobs):
    train_epochs, test_epochs = loaded["train_epochs"], loaded["test_epochs"]
    X_train, X_test, y, train_times, test_times = _validate_pair(
        train_epochs.get_data(copy=False), test_epochs.get_data(copy=False), loaded["labels"],
        train_epochs.times, test_epochs.times, spec["scoring"], n_splits, test_size,
        random_state, n_jobs, spec["min_class_n"])
    channels = np.asarray(train_epochs.ch_names, dtype=str)
    if (not np.array_equal(channels, np.asarray(test_epochs.ch_names, dtype=str))
            or len(np.unique(channels)) != len(channels) or np.any(np.char.strip(channels) == "")):
        raise ValueError("Source and target channel names/order must match exactly")
    keys, trial_indices = np.asarray(loaded["trial_keys"], dtype=str), np.asarray(loaded["trial_indices"])
    if (keys.shape != y.shape or trial_indices.shape != y.shape or len(loaded["behavior"]) != len(y)
            or len(np.unique(keys)) != len(y) or np.any(np.char.strip(keys) == "")
            or trial_indices.dtype.kind not in "iu" or np.any(trial_indices < 0)
            or len(np.unique(trial_indices)) != len(y)):
        raise ValueError("Shared trial keys, indices and behavior must uniquely identify every aligned trial")
    if (spec["train_lock"], spec["test_lock"]) not in FORWARD_PAIRS:
        raise ValueError("Only S1→R1, S1→S2 and R1→S2 forward cross-lock directions are allowed")
    if spec["lock"] != spec["train_lock"]:
        raise ValueError("The legacy lock field must equal train_lock")
    chance = .5 if spec["scoring"] == "roc_auc" else 0.
    if spec["chance_level"] != chance:
        raise ValueError("Chance/reference must be 0.5 for AUC and zero for R2")
    estimator = _input_module().make_estimator(spec, y, random_state, test_size)
    model_json, actual_inner_cv = model_metadata(estimator, spec["model_kind"])
    shared = loaded.get("metadata", {})
    metadata = dict(_identity(subject, spec), label_definition=loaded["label_definition"],
                    subset_definition=shared.get("subset_definition", spec["subset"]),
                    n_splits=n_splits, test_size=test_size, random_state=random_state, n_jobs=n_jobs,
                    min_class_n=spec["min_class_n"], model_json=model_json,
                    cv_kind="StratifiedShuffleSplit" if spec["scoring"] == "roc_auc" else "ShuffleSplit",
                    n_trials=len(y), ch_names=channels, labels=y, trial_keys=keys,
                    trial_indices=trial_indices, classes=np.array([0,1],dtype=int) if spec["scoring"] == "roc_auc" else np.empty(0),
                    behavior_sessions=np.asarray(loaded["behavior_sessions"], dtype=str),
                    eeg_sessions=np.asarray(loaded["eeg_sessions"], dtype=str),
                    input_metadata_json=json.dumps(_jsonable(shared), sort_keys=True, ensure_ascii=False))
    train_hash = _array_fingerprint(X_train, y, train_times, keys, trial_indices, channels)
    test_hash = _array_fingerprint(X_test, y, test_times, keys, trial_indices, channels)
    metadata.update(train_input_fingerprint=train_hash, test_input_fingerprint=test_hash,
                    input_fingerprint=hashlib.sha256((train_hash+test_hash).encode("ascii")).hexdigest())
    for side, lock in (("train", spec["train_lock"]), ("test", spec["test_lock"])):
        supplied = loaded.get(side+"_metadata", {})
        baseline = supplied.get("baseline", CS.S1_BASELINE_WINDOW)
        metadata.update({side+"_preprocessing_schema": supplied.get("preprocessing_schema", CS.PREPROCESSING_SCHEMA),
                         side+"_baseline": np.asarray([] if baseline is None else baseline, dtype=float),
                         side+"_baseline_applied": bool(supplied.get("baseline_applied", baseline is not None)),
                         side+"_crop": np.asarray(supplied.get("crop",CS.LOCK_CONFIGS[lock]["crop"]),dtype=float),
                         side+"_resample_hz": float(supplied.get("resample_hz",CS.DEFAULT_RESAMPLE_HZ)),
                         side+"_input_metadata_json":json.dumps(_jsonable(supplied),sort_keys=True,ensure_ascii=False)})
        if "crop_tolerance_s" in supplied:
            metadata[side+"_crop_tolerance_s"] = supplied["crop_tolerance_s"]
    for key in ("difficulty_threshold", "abs2_filter_threshold"):
        if key in shared:
            metadata[key] = shared[key]
    if actual_inner_cv is not None:
        metadata["actual_inner_cv"] = actual_inner_cv
    return X_train, X_test, y, train_times, test_times, estimator, metadata


def reusable_result(path, expected, train_times, test_times):
    if not Path(path).is_file():
        return False
    try:
        with Path(path).open("rb") as stream, np.load(stream, allow_pickle=False) as saved:
            if saved["status"].item() != "done":
                return False
            for key, value in expected.items():
                if key == "n_jobs":
                    continue
                if key not in saved or not np.array_equal(saved[key], np.asarray(value)):
                    return False
            n = int(expected["n_splits"])
            raw, mean, sem = (np.asarray(saved[key],dtype=float) for key in ("scores_raw","scores_mean","scores_sem"))
            shape = (len(train_times),len(test_times))
            if (raw.shape != (n,)+shape or mean.shape != shape or sem.shape != shape
                    or not all(np.isfinite(item).all() for item in (raw,mean,sem))
                    or not np.array_equal(saved["train_times"],train_times)
                    or not np.array_equal(saved["test_times"],test_times)
                    or not np.allclose(mean,raw.mean(axis=0),rtol=1e-7,atol=1e-10)):
                return False
            if expected["scoring"] == "roc_auc" and np.any((raw<0)|(raw>1)):
                return False
            expected_sem = raw.std(axis=0,ddof=1)/np.sqrt(n) if n>1 else np.zeros_like(raw[0])
            if not np.allclose(sem,expected_sem,rtol=1e-7,atol=1e-10):
                return False
            _,splits = _outer_splits(np.empty((len(expected["labels"]),0)),expected["labels"],
                                    expected["scoring"],n,expected["test_size"],expected["random_state"])
            counts = np.asarray(saved["convergence_warning_counts"])
            if (counts.shape != (n,len(train_times)) or counts.dtype.kind not in "iu"
                    or np.any(counts<0) or saved["convergence_warning_count"].item()!=int(counts.sum())):
                return False
            return (np.array_equal(saved["train_indices"],np.stack([pair[0] for pair in splits]))
                    and np.array_equal(saved["test_indices"],np.stack([pair[1] for pair in splits])))
    except (OSError,ValueError,KeyError,EOFError,zipfile.BadZipFile):
        return False


def invalidate_result(path, figure, payload):
    """Invalidate this new cross-lock artifact only; same-lock files stay intact."""
    atomic_save_npz(path,payload)
    for artifact in (Path(path).with_suffix(".csv"),Path(figure)):
        if artifact.is_file():
            artifact.unlink()


def plot_matrix(matrix, train_times, test_times, title, path, chance_level, train_lock, test_lock):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    span=max(.05,float(np.max(np.abs(matrix-chance_level))))
    norm=TwoSlopeNorm(vmin=chance_level-span,vcenter=chance_level,vmax=chance_level+span)
    figure,axis=plt.subplots(figsize=(7,5.5))
    try:
        surface=axis.pcolormesh(test_times,train_times,matrix,shading="nearest",cmap="RdBu_r",norm=norm)
        axis.set(xlabel="Test time, %s (s)"%test_lock.upper(),ylabel="Train time, %s (s)"%train_lock.upper(),title=title)
        axis.axvline(0,color="black",linewidth=.7,linestyle="--")
        axis.axhline(0,color="black",linewidth=.7,linestyle="--")
        figure.colorbar(surface,ax=axis,label="R2" if chance_level==0 else "ROC-AUC")
        figure.tight_layout(); figure.savefig(path,dpi=160)
    finally:
        plt.close(figure)


def run_subject(subject, families=None, conditions=None, result_root=None, figure_root=None,
                n_splits=None, test_size=None, random_state=None, n_jobs=1, overwrite=False,
                train_locks=None, test_locks=None, targets=None):
    """Run selected forward conditions with data-aware cache and failure records."""
    if re.fullmatch(r"sub\d+",str(subject)) is None:
        raise ValueError("subject must have the form sub79")
    inputs = _input_module()
    specs = inputs.condition_catalog(families,train_locks=train_locks,test_locks=test_locks,targets=targets)
    if conditions is not None:
        if isinstance(conditions,str):
            conditions=[conditions]
        unknown=set(conditions).difference(spec["condition"] for spec in specs)
        if unknown:
            raise ValueError("Unknown requested cross-lock conditions: %s"%sorted(unknown))
        specs=[spec for spec in specs if spec["condition"] in conditions]
    if not specs:
        raise ValueError("No cross-lock generalization conditions selected")
    result_root=Path(result_root or Path(CS.RESULTS_ROOT)/("cross_task_generalization_"+CATEGORY))
    figure_root=Path(figure_root or Path(CS.FIGURES_ROOT)/("cross_task_generalization_"+CATEGORY))
    n_splits=CS.DEFAULT_N_SPLITS if n_splits is None else n_splits
    test_size=CS.DEFAULT_TEST_SIZE if test_size is None else test_size
    base_seed=CS.DEFAULT_RANDOM_STATE if random_state is None else random_state
    _validate_options(n_splits,test_size,n_jobs)
    if (isinstance(base_seed,(bool,np.bool_)) or not isinstance(base_seed,(int,np.integer))
            or base_seed<0 or base_seed+max(spec["seed_offset"] for spec in specs)>=2**32):
        raise ValueError("random_state plus condition offsets must fit an unsigned 32-bit seed")
    cache,records={},[]
    counts=dict(done=0,reused=0,skipped=0,error=0,outputs=[])
    for spec in specs:
        path=result_path(result_root,subject,spec)
        figure=figure_root/subject/spec["family"]/"cross_lock"/(path.stem+".png")
        seed=base_seed+spec["seed_offset"]
        print("[LOAD CROSS] %s %s/%s"%(subject,spec["family"],spec["condition"]),flush=True)
        before=perf_counter()
        try:
            loaded=inputs.load_condition(subject,spec,cache=cache)
            X_train,X_test,y,train_times,test_times,estimator,metadata=_prepare(
                subject,spec,loaded,n_splits,test_size,seed,n_jobs)
            if not overwrite and reusable_result(path,metadata,train_times,test_times):
                status,message="reused","Existing cross-lock result matches both datasets, axes, labels, model and CV"
                print("[REUSE CROSS] %s"%path,flush=True)
            else:
                invalidate_result(path,figure,dict(_identity(subject,spec),status="pending",message="Cross-lock fitting not completed"))
                result=run_cross_decoding(X_train,X_test,y,train_times,test_times,estimator,
                    n_splits=n_splits,test_size=test_size,random_state=seed,scoring=spec["scoring"],
                    n_jobs=n_jobs,min_class_n=spec["min_class_n"],condition_name="%s %s/%s"%(subject,spec["family"],spec["condition"]))
                behavior=loaded["behavior"].copy()
                behavior["cross_generalization_label"]=y
                behavior["cross_generalization_trial_index"]=metadata["trial_indices"]
                behavior["cross_generalization_trial_key"]=metadata["trial_keys"]
                behavior.to_csv(path.with_suffix(".csv"),index=False,encoding="utf-8-sig")
                plot_matrix(result["scores_mean"],train_times,test_times,
                    "%s %s %s | train %s → test %s | %s"%(subject,spec["family"],spec["condition"],
                    spec["train_lock"].upper(),spec["test_lock"].upper(),loaded["label_definition"]),
                    figure,spec["chance_level"],spec["train_lock"],spec["test_lock"])
                payload=dict(metadata); payload.update(result,status="done",message="success")
                atomic_save_npz(path,payload)
                status,message="done","success"
                print("[SAVE CROSS] %s; seconds=%.1f"%(path,perf_counter()-before),flush=True)
        except (InsufficientData,getattr(inputs,"InsufficientCondition",InsufficientData)) as error:
            status,message="skipped",str(error)
            invalidate_result(path,figure,dict(_identity(subject,spec),status=status,message=message))
            print("[SKIP CROSS] %s: %s"%(spec["condition"],message),flush=True)
        except KeyboardInterrupt:
            invalidate_result(path,figure,dict(_identity(subject,spec),status="error",message="Interrupted by KeyboardInterrupt"))
            raise
        except Exception as error:
            status,message="error",repr(error)
            invalidate_result(path,figure,dict(_identity(subject,spec),status=status,message=message))
            print("[ERROR CROSS] %s: %s\n%s"%(spec["condition"],message,traceback.format_exc()),flush=True)
        counts[status]+=1; counts["outputs"].append(str(path))
        records.append(dict(subject=subject,family=spec["family"],condition=spec["condition"],
                            train_lock=spec["train_lock"],test_lock=spec["test_lock"],status=status,
                            message=message,seconds=perf_counter()-before,file=str(path)))
    frame=pd.DataFrame(records)
    for family,rows in frame.groupby("family",sort=False):
        folder=result_root/subject/family; folder.mkdir(parents=True,exist_ok=True)
        rows.to_csv(folder/("%s_%s_cross_generalization_status_%s.csv"%(subject,family,CATEGORY)),index=False,encoding="utf-8-sig")
    print("FINISHED subject=%s done=%d reused=%d skipped=%d error=%d"%
          (subject,counts["done"],counts["reused"],counts["skipped"],counts["error"]),flush=True)
    return counts
