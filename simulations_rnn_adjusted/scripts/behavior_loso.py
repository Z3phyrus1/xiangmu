"""Independent two-step behavioral GRU; no imports from the MNIST simulation."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import shutil
import tempfile
from pathlib import Path

# Configure before this workflow initializes any CUDA/cuBLAS context. This is
# also required by the optional --device cuda/auto deterministic GRU path.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve
from torch import nn

from behavior_loso_data import fit_stimulus_scaler, make_sequences

FEATURE_NAMES = ["scaled_raw_evidence", "is_motion", "is_second_decision", "previous_r1_signed"]
DATA_COLUMNS = ["subject", "session", "block", "trial", "raw_s1", "raw_s2", "task1", "task2", "r1", "r2", "trial_uid"]


class BehaviorGRU(nn.Module):
    """One recurrent state per trial, with observed r1 supplied only at step 2."""

    def __init__(self, hidden_size):
        super().__init__()
        if hidden_size not in (1, 2, 4, 8):
            raise ValueError("hidden_size must be 1, 2, 4 or 8")
        self.gru = nn.GRU(4, hidden_size, batch_first=True)
        self.readout = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # No hidden argument: PyTorch starts each independent trial from zero.
        output, _ = self.gru(x)
        return self.readout(output[:, -1]).squeeze(-1)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frame_hash(trials):
    frame = trials[DATA_COLUMNS].copy()
    frame["subject"] = frame.subject.astype(str)
    if frame.trial_uid.duplicated().any() or frame.isna().any().any():
        raise ValueError("Trial identities must be unique and complete")
    text = frame.sort_values("trial_uid").to_csv(index=False, float_format="%.17g")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _configuration(epochs, batch_size, learning_rate):
    if int(epochs) != epochs or epochs < 1 or int(batch_size) != batch_size or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive integers")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    return dict(epochs=int(epochs), batch_size=int(batch_size), learning_rate=float(learning_rate),
                input_mode="raw_physical_observed_r1", feature_names=FEATURE_NAMES,
                model="single_layer_gru", training="fixed_epochs_all_other_subjects",
                loss="unweighted_BCEWithLogitsLoss", positive_class="r2=1/right")


def initialize_run(trials, output_root, *, data_path, hidden_sizes, seeds, epochs=200,
                   batch_size=512, learning_rate=.001):
    """Freeze expected folds before jobs run; incompatible reuse raises."""
    hidden_sizes = sorted(set(map(int, hidden_sizes)))
    seeds = sorted(set(map(int, seeds)))
    if not hidden_sizes or any(h not in (1, 2, 4, 8) for h in hidden_sizes):
        raise ValueError("hidden_sizes must be a nonempty subset of 1, 2, 4, 8")
    if not seeds or min(seeds) < 0 or max(seeds) >= 2**32:
        raise ValueError("seeds must be integers in [0, 2**32)")
    subjects = sorted(trials.subject.astype(str).unique().tolist())
    if len(subjects) < 2 or any(not re.fullmatch(r"[\w.-]+", s) or s in (".", "..") for s in subjects):
        raise ValueError("Need at least two subjects with safe, nonempty identifiers")
    data_path = Path(data_path).resolve()
    run = dict(schema_version=1, subjects=subjects, hidden_sizes=hidden_sizes, seeds=seeds,
               data_path=str(data_path), data_sha256=_sha256(data_path),
               trials_sha256=_frame_hash(trials), n_trials=len(trials),
               trials_per_subject={s: int((trials.subject.astype(str) == s).sum()) for s in subjects},
               config=_configuration(epochs, batch_size, learning_rate))
    run["run_id"] = hashlib.sha256(json.dumps({k: v for k, v in run.items() if k != "data_path"}, sort_keys=True).encode()).hexdigest()
    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "run.json"
    try:
        # Exclusive creation also prevents two differing job plans silently racing.
        with manifest.open("x", encoding="utf-8") as stream:
            json.dump(run, stream, indent=2, ensure_ascii=False, allow_nan=False)
    except FileExistsError:
        existing = _read_json(manifest)
        if existing.get("run_id") != run["run_id"]:
            raise ValueError("Run configuration/data mismatch; choose a new output_root")
        return existing
    return run


def binary_metrics(y, probabilities, baseline_rate):
    y = np.asarray(y)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or len(y) == 0 or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected nonempty binary targets and matching probability vector")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Predicted probabilities must be finite and in [0,1]")
    if not math.isfinite(baseline_rate) or not 0 < baseline_rate < 1:
        raise ValueError("Training baseline rate must be in (0,1)")
    both = len(np.unique(y)) == 2
    constant = np.full(len(y), baseline_rate, dtype=float)
    return dict(n_trials=len(y), n_left=int((y == 0).sum()), n_right=int((y == 1).sum()),
                roc_auc=float(roc_auc_score(y, p)) if both else None,
                auc_reason="ok" if both else "single_class_test",
                log_loss=float(log_loss(y, p, labels=[0, 1])),
                brier=float(brier_score_loss(y, p)),
                baseline_roc_auc=.5 if both else None,
                baseline_log_loss=float(log_loss(y, constant, labels=[0, 1])),
                baseline_brier=float(brier_score_loss(y, constant)))


def _fold_path(root, hidden_size, seed, subject):
    return Path(root) / f"h{hidden_size}" / f"seed{seed}" / subject


def run_fold(trials, subject, hidden_size, seed, output_root, *, data_path,
             epochs=200, batch_size=512, learning_rate=.001, device="cpu", threads=1,
             overwrite=False):
    """Fit all other subjects, then save strictly out-of-subject predictions."""
    subject = str(subject)
    root = Path(output_root).resolve()
    manifest = root / "run.json"
    if manifest.exists():
        old = _read_json(manifest)
        run = initialize_run(trials, root, data_path=data_path, hidden_sizes=old["hidden_sizes"],
                             seeds=old["seeds"], epochs=epochs, batch_size=batch_size, learning_rate=learning_rate)
    else:
        run = initialize_run(trials, root, data_path=data_path, hidden_sizes=[hidden_size], seeds=[seed],
                             epochs=epochs, batch_size=batch_size, learning_rate=learning_rate)
    if subject not in run["subjects"] or hidden_size not in run["hidden_sizes"] or seed not in run["seeds"]:
        raise ValueError("Fold is outside the frozen run configuration")
    target = _fold_path(root, hidden_size, seed, subject)
    if target.exists() and not overwrite:
        raise FileExistsError(f"Fold already exists: {target}; use --overwrite to rerun")
    train = trials.loc[trials.subject.astype(str) != subject].copy()
    test = trials.loc[trials.subject.astype(str) == subject].copy()
    y_train = train.r2.to_numpy(dtype=np.float32)
    if set(np.unique(y_train)) != {0, 1}:
        raise ValueError("The training set must contain both response classes")
    scaler = fit_stimulus_scaler(train)
    x_train = make_sequences(train, scaler)
    x_test = make_sequences(test, scaler)
    if int(threads) != threads or threads < 1:
        raise ValueError("threads must be a positive integer")
    torch.set_num_threads(int(threads))
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --device cpu or install matching CUDA PyTorch")
    selected_device = torch.device(device)
    # A repeatable fold seed, independent of fold execution order and test values.
    fold_seed = int.from_bytes(hashlib.sha256(f"{seed}|{subject}".encode()).digest()[:4], "little")
    random.seed(fold_seed)
    np.random.seed(fold_seed)
    torch.manual_seed(fold_seed)
    if selected_device.type == "cuda":
        torch.cuda.manual_seed_all(fold_seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    model = BehaviorGRU(hidden_size).to(selected_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    tx = torch.as_tensor(x_train, device=selected_device)
    ty = torch.as_tensor(y_train, device=selected_device)
    order_generator = torch.Generator().manual_seed(fold_seed)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train), generator=order_generator)
        total_loss = 0.
        for start in range(0, len(train), batch_size):
            index = order[start:start + batch_size].to(selected_device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(tx[index]), ty[index])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(index)
        history.append(dict(epoch=epoch, train_bce=total_loss / len(train)))
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"[TRAIN] h={hidden_size} seed={seed} test={subject} epoch={epoch}/{epochs} BCE={history[-1]['train_bce']:.6f}", flush=True)
    model.eval()
    with torch.no_grad():
        probabilities = np.concatenate([
            torch.sigmoid(model(torch.as_tensor(x_test[start:start + batch_size], device=selected_device))).cpu().numpy()
            for start in range(0, len(test), batch_size)
        ])
    baseline_rate = float(y_train.mean())
    metrics = binary_metrics(test.r2.to_numpy(), probabilities, baseline_rate)
    prediction = test[DATA_COLUMNS].copy()
    prediction["hidden_size"] = hidden_size
    prediction["seed"] = seed
    prediction["p_r2_right"] = probabilities
    prediction["baseline_p_right"] = baseline_rate
    meta = dict(run_id=run["run_id"], test_subject=subject,
                train_subjects=sorted(train.subject.astype(str).unique().tolist()),
                n_train=len(train), n_test=len(test), hidden_size=hidden_size, seed=seed,
                fold_seed=fold_seed, scaler=scaler, config=run["config"],
                baseline_p_right=baseline_rate, metrics=metrics,
                device=str(selected_device), threads=int(threads),
                versions=dict(torch=str(torch.__version__), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__))
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{subject}.", dir=target.parent))
    try:
        prediction.to_csv(staging / "predictions.csv", index=False)
        pd.DataFrame(history).to_csv(staging / "history.csv", index=False)
        torch.save(dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()},
                        hidden_size=hidden_size, feature_names=FEATURE_NAMES, scaler=scaler), staging / "model.pt")
        meta["artifact_sha256"] = {name: _sha256(staging / name) for name in ("predictions.csv", "history.csv", "model.pt")}
        _write_json(staging / "fold.json", meta)
        if target.exists():
            # Target consists only of this named fold, checked against the run root.
            target.resolve().relative_to(root)
            if not overwrite:
                raise FileExistsError(f"Fold was written concurrently: {target}")
            shutil.rmtree(target)
        os.replace(staging, target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(f"[SAVE] {target}; ROC-AUC={metrics['roc_auc']}", flush=True)
    return target


def _validated_prediction(root, run, h, seed, subject):
    folder = _fold_path(root, h, seed, subject)
    meta = _read_json(folder / "fold.json")
    if (meta.get("run_id"), meta.get("test_subject"), meta.get("hidden_size"), meta.get("seed")) != (run["run_id"], subject, h, seed):
        raise ValueError(f"Fold metadata mismatch: {folder}")
    expected_train = sorted(set(run["subjects"]) - {subject})
    if meta.get("train_subjects") != expected_train:
        raise ValueError(f"Fold training subjects mismatch: {folder}")
    for name in ("predictions.csv", "history.csv", "model.pt"):
        file = folder / name
        if not file.is_file() or _sha256(file) != meta.get("artifact_sha256", {}).get(name):
            raise ValueError(f"Artifact checksum integrity failure: {file}")
    prediction = pd.read_csv(folder / "predictions.csv", dtype={"subject": str, "trial_uid": str})
    if (len(prediction) != run["trials_per_subject"][subject]
            or not prediction.subject.eq(subject).all()
            or prediction.trial_uid.duplicated().any()
            or not prediction.hidden_size.eq(h).all() or not prediction.seed.eq(seed).all()):
        raise ValueError(f"Prediction identity mismatch: {folder}")
    if not prediction.baseline_p_right.eq(meta["baseline_p_right"]).all():
        # CSV round trips can differ at the final binary digit.
        if not np.allclose(prediction.baseline_p_right, meta["baseline_p_right"], rtol=0, atol=1e-15):
            raise ValueError(f"Baseline mismatch: {folder}")
    metrics = binary_metrics(prediction.r2.to_numpy(), prediction.p_r2_right.to_numpy(), meta["baseline_p_right"])
    return prediction, dict(subject=subject, hidden_size=h, seed=seed, **metrics)


def summarize_run(output_root, *, allow_partial=False):
    """Require each frozen expected fold; aggregate seeds separately."""
    root = Path(output_root).resolve()
    run = _read_json(root / "run.json")
    missing, frames, rows = [], [], []
    for h in run["hidden_sizes"]:
        for seed in run["seeds"]:
            for subject in run["subjects"]:
                if not (_fold_path(root, h, seed, subject) / "fold.json").is_file():
                    missing.append(dict(hidden_size=h, seed=seed, subject=subject))
                    continue
                frame, row = _validated_prediction(root, run, h, seed, subject)
                frames.append(frame)
                rows.append(row)
    if missing and not allow_partial:
        raise ValueError(f"Incomplete LOSO: Missing {len(missing)} of {len(run['hidden_sizes']) * len(run['seeds']) * len(run['subjects'])} expected folds; first={missing[:3]}")
    if not frames:
        raise ValueError("No complete fold results found")
    oof = pd.concat(frames, ignore_index=True)
    if oof.duplicated(["hidden_size", "seed", "trial_uid"]).any():
        raise ValueError("Duplicate OOF trial identities")
    by_subject = pd.DataFrame(rows)
    summary_rows = []
    for h in run["hidden_sizes"]:
        for seed in run["seeds"]:
            fold_rows = by_subject.loc[(by_subject.hidden_size == h) & (by_subject.seed == seed)]
            pred = oof.loc[(oof.hidden_size == h) & (oof.seed == seed)]
            n_subjects = len(fold_rows)
            aucs = fold_rows.roc_auc.dropna()
            pooled_auc = (float(roc_auc_score(pred.r2, pred.p_r2_right))
                          if len(pred) and pred.r2.nunique() == 2 else None)
            summary_rows.append(dict(hidden_size=h, seed=seed, n_subjects=n_subjects,
                n_auc_subjects=len(aucs), n_expected_subjects=len(run["subjects"]),
                complete=n_subjects == len(run["subjects"]),
                mean_subject_auc=float(aucs.mean()) if len(aucs) else None,
                sd_subject_auc=float(aucs.std(ddof=1)) if len(aucs) > 1 else None,
                pooled_oof_auc=pooled_auc,
                mean_subject_log_loss=float(fold_rows.log_loss.mean()) if n_subjects else None,
                mean_subject_brier=float(fold_rows.brier.mean()) if n_subjects else None,
                mean_baseline_log_loss=float(fold_rows.baseline_log_loss.mean()) if n_subjects else None,
                mean_baseline_brier=float(fold_rows.baseline_brier.mean()) if n_subjects else None))
    summary = pd.DataFrame(summary_rows)
    group = root / "group"
    group.mkdir(exist_ok=True)
    by_subject.to_csv(group / "subject_metrics.csv", index=False)
    oof.to_csv(group / "oof_predictions.csv", index=False)
    summary.to_csv(group / "summary.csv", index=False)
    pd.DataFrame(missing, columns=["hidden_size", "seed", "subject"]).to_csv(group / "missing_folds.csv", index=False)
    _plot_group(group, by_subject, summary, oof)
    _write_json(group / "group.json", dict(run_id=run["run_id"], complete=not missing,
                allow_partial=bool(allow_partial), n_missing_folds=len(missing),
                primary_metric="mean of held-out-subject ROC-AUC; seeds kept separate"))
    print(summary.to_string(index=False), flush=True)
    print(f"[SAVE] {group}", flush=True)
    return summary


def _plot_group(group, by_subject, summary, oof):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    for index, seed in enumerate(sorted(by_subject.seed.unique())):
        selected = by_subject.loc[by_subject.seed == seed]
        color = plt.get_cmap("tab10")(index % 10)
        for _, subject_rows in selected.groupby("subject"):
            subject_rows = subject_rows.sort_values("hidden_size")
            ax.plot(subject_rows.hidden_size, subject_rows.roc_auc, color=color, alpha=.16, linewidth=.8)
        means = summary.loc[summary.seed == seed].sort_values("hidden_size")
        ax.plot(means.hidden_size, means.mean_subject_auc, "o-", color=color, label=f"Seed {seed}: subject mean")
    ax.axhline(.5, linestyle="--", color="gray")
    ax.set(xlabel="GRU hidden units", ylabel="Held-out-subject ROC-AUC", xticks=[1, 2, 4, 8], ylim=(0, 1),
           title="Behavioral LOSO: individual subjects and mean")
    ax.legend()
    fig.tight_layout()
    fig.savefig(group / "subject_auc.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 6))
    for (h, seed), frame in oof.groupby(["hidden_size", "seed"]):
        if frame.r2.nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(frame.r2, frame.p_r2_right)
        auc = roc_auc_score(frame.r2, frame.p_r2_right)
        ax.plot(fpr, tpr, label=f"h={h}, seed={seed}: pooled AUC={auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1),
           title="Pooled out-of-subject ROC (supplementary)")
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(group / "pooled_roc.png", dpi=160)
    plt.close(fig)
