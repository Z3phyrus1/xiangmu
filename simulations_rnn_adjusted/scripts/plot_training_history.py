"""Recover complete epoch summaries from seed logs without loading Torch.

Run ``python scripts/plot_training_history.py`` from the project directory,
or add ``--seed 7`` to recover one seed. Existing checkpoints and evaluation
tables are untouched. Logs contain rounded values, so recovered curves have
the precision printed in the logs rather than the original floating values.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
import sys


PROJECT = Path(__file__).resolve().parents[1]
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_SEED_FILE = re.compile(r"seed_(\d+)\.log\Z")
_SEED_MARKER = re.compile(
    r"^=+\s*seed\s+(\d+):\s*(start|pretrain|simulation|done)"
    r"(?P<failed>\s+FAILED\s*\(exit=\d+\))?\s*=+$", re.IGNORECASE
)
_ENV_SEED = re.compile(r"^RANDOM_SEED=(\d+)$")
_EPOCH_SUMMARY = re.compile(
    r"^Epoch\s+(?P<epoch>\d+)/(?P<total>\d+)\s*\|\s*"
    r"Train Loss:\s*(?P<train_loss>[^\s|]+)\s*\|\s*"
    r"Val Loss:\s*(?P<val_loss>[^\s|]+)\s*"
    r"(?:(?:\|\s*Train Acc:\s*(?P<train_acc1>[^\s|]+)\s*"
    r"\|\s*Val Acc:\s*(?P<pretrain_val_acc>[^\s|]+)\s*)|"
    r"(?:\|\s*T1 Acc:\s*(?P<val_acc1>[^\s|]+)\s*"
    r"\|\s*T2 Acc:\s*(?P<val_acc2>[^\s|]+)\s*))?"
    r"(?:\|\s*Best Val:\s*[^\s|]+\s*\|\s*Patience:\s*\d+/\d+\s*)?$"
)


@dataclass
class PhaseHistory:
    """One phase of one identified run; rows never cross run boundaries."""

    run: int
    phase: str
    seed: int
    rows: list[dict] = field(default_factory=list)
    total_epochs: int = 0


@dataclass
class ParsedLog:
    phases: list[PhaseHistory]
    warnings: list[str]


def parse_training_log(path: str | Path, seed: int | None = None) -> ParsedLog:
    """Parse exact epoch summary lines, reporting missing or partial history.

    Explicit seed phase markers take priority. With missing markers, the
    main experiment is identified by its two validation accuracy fields.
    Epoch resets and repeated phase headings create distinct runs. Duplicate
    or backward epochs without a reset to 1 are rejected as ambiguous.
    """
    path = Path(path).resolve()
    filename_seed = _SEED_FILE.fullmatch(path.name)
    known_seed = int(filename_seed[1]) if filename_seed else seed
    if seed is not None and known_seed != seed:
        raise ValueError(f"seed mismatch: filename identifies {known_seed}, requested {seed}")

    lines = _ANSI.sub("", path.read_text(encoding="utf-8", errors="replace")).splitlines()
    last_content = max((index for index, line in enumerate(lines) if line.strip()), default=-1)
    phases: list[PhaseHistory] = []
    warnings: list[str] = []
    run = 1
    started = False
    phase_name: str | None = None
    current: PhaseHistory | None = None
    done_runs: set[int] = set()
    headed_phases: set[tuple[int, str]] = set()

    def identify_seed(value: int) -> None:
        nonlocal known_seed
        if known_seed is not None and known_seed != value:
            raise ValueError(f"seed conflict: {path.name} identifies {known_seed}, header identifies {value}")
        known_seed = value

    def select_phase(value: str) -> None:
        nonlocal run, phase_name, current
        # Repeated headings with existing epochs are distinct runs, while
        # repeated introductory headings before the first epoch are harmless.
        if any(item.run == run and item.phase == value for item in phases):
            run += 1
        elif phase_name == "no_bottleneck" and value == "pretrain":
            run += 1
        phase_name = value
        current = None
        headed_phases.add((run, value))

    for index, raw_line in enumerate(lines):
        line = raw_line.strip()
        marker = _SEED_MARKER.fullmatch(line)
        if marker:
            identify_seed(int(marker[1]))
            event = marker[2].lower()
            if marker["failed"]:
                warnings.append(f"Run {run}: {event} reported FAILED; recovering complete epochs only.")
            elif event == "start":
                if started or any(item.run == run for item in phases):
                    run += 1
                started = True
                phase_name = None
                current = None
            elif event == "done":
                done_runs.add(run)
                phase_name = None
                current = None
            else:
                select_phase("pretrain" if event == "pretrain" else "no_bottleneck")
            continue
        environment_seed = _ENV_SEED.fullmatch(line)
        if environment_seed:
            identify_seed(int(environment_seed[1]))
            continue
        if "开始预训练感知编码器" in line:
            # The pretraining script prints both a numbered introduction and
            # a shorter heading; neither introduces another phase before rows.
            if phase_name != "pretrain" or current is not None:
                select_phase("pretrain")
            continue
        if "开始主实验训练" in line:
            if phase_name != "no_bottleneck" or current is not None:
                select_phase("no_bottleneck")
            continue

        # Progress bars use `Epoch n/N:` and `loss=...`, never this delimiter.
        if not line.startswith("Epoch ") or "| Train Loss:" not in line:
            continue
        summary = _EPOCH_SUMMARY.fullmatch(line)
        if summary is None:
            if index == last_content and line.endswith((":", "|")):
                warnings.append(f"Line {index + 1}: incomplete epoch summary at end of log was omitted.")
                continue
            raise ValueError(f"Malformed epoch summary on line {index + 1}: {line}")
        if known_seed is None:
            raise ValueError("Cannot identify seed; use a seed_N.log filename, seed header, or explicit seed.")

        epoch, total = int(summary["epoch"]), int(summary["total"])
        if not 1 <= epoch <= total:
            raise ValueError(f"Invalid epoch number on line {index + 1}: {epoch}/{total}")
        metrics = {}
        for key, output_key in (
            ("train_loss", "train_loss"), ("val_loss", "val_loss"),
            ("train_acc1", "train_acc1"), ("pretrain_val_acc", "val_acc1"),
            ("val_acc1", "val_acc1"), ("val_acc2", "val_acc2"),
        ):
            if summary[key] is None:
                continue
            try:
                value = float(summary[key])
            except ValueError as error:
                raise ValueError(f"Invalid {key} in epoch summary on line {index + 1}") from error
            if not math.isfinite(value) or value < 0 or ("acc" in key and value > 1):
                raise ValueError(f"Invalid {key} in epoch summary on line {index + 1}: {value}")
            metrics[output_key] = value

        inferred = "no_bottleneck" if "val_acc2" in metrics else "pretrain"
        if run in done_runs:
            run += 1
            started = False
        if phase_name is None:
            phase_name = inferred
            warnings.append(f"Run {run}: {phase_name} phase inferred from epoch summary fields.")
        elif phase_name == "pretrain" and inferred == "no_bottleneck":
            if epoch != 1:
                raise ValueError(f"Ambiguous phase transition on line {index + 1}; main epoch is not 1.")
            select_phase("no_bottleneck")
            warnings.append(f"Run {run}: no_bottleneck phase inferred from epoch reset and task accuracies.")

        if current is not None:
            last_epoch = current.rows[-1]["epoch"]
            if epoch == last_epoch:
                raise ValueError(f"Ambiguous duplicate epoch {epoch} in run {run} {phase_name}.")
            if epoch < last_epoch:
                if epoch != 1:
                    raise ValueError(f"Backward epoch {epoch} after {last_epoch} in run {run} {phase_name}.")
                run += 1
                current = None
                warnings.append(f"Run {run}: epoch reset starts a separate {phase_name} run.")
            elif total != current.total_epochs:
                raise ValueError(f"Epoch limit changed within run {run} {phase_name}; cannot safely combine summaries.")
            elif epoch > last_epoch + 1:
                warnings.append(f"Run {run} {phase_name}: missing summaries between epochs {last_epoch} and {epoch}.")

        if current is None:
            current = PhaseHistory(run=run, phase=phase_name, seed=known_seed, total_epochs=total)
            phases.append(current)
            if epoch != 1:
                warnings.append(f"Run {run} {phase_name}: available history starts at epoch {epoch}, not 1.")
        current.rows.append({
            "source": str(path), "run": run, "phase": phase_name, "seed": known_seed,
            "epoch": epoch, **metrics,
        })

    if not phases:
        raise ValueError(f"No complete epoch summaries found in {path}")
    recovered_phases = {(item.run, item.phase) for item in phases}
    for missing_run, missing_phase in sorted(headed_phases - recovered_phases):
        warnings.append(f"Run {missing_run} {missing_phase}: phase heading has no complete epoch summaries.")
    for recovered_run in sorted({item.run for item in phases} - done_runs):
        warnings.append(f"Run {recovered_run}: no seed done marker; recovering available complete epochs only.")
    return ParsedLog(phases=phases, warnings=warnings)


def recover_training_log(
    path: str | Path,
    *,
    project_dir: str | Path = PROJECT,
    seed: int | None = None,
    run: int | None = None,
    plot: bool = True,
) -> ParsedLog:
    """Save recovered histories only after run ambiguity has been resolved."""
    parsed = parse_training_log(path, seed=seed)
    available_runs = sorted({phase.run for phase in parsed.phases})
    if run is None and len(available_runs) > 1:
        raise ValueError(f"Log contains multiple runs {available_runs}; select one with --run N before recovery.")
    if run is not None and run not in available_runs:
        raise ValueError(f"Run {run} not found; available runs are {available_runs}.")
    selected = [phase for phase in parsed.phases if run is None or phase.run == run]
    if len({phase.phase for phase in selected}) != len(selected):
        raise ValueError("Repeated phase within selected run; cannot safely combine summaries.")

    # Lazy import keeps the parser independent of plotting libraries and Torch.
    from training_history import save_training_history

    project_dir = Path(project_dir).resolve()
    for phase in selected:
        name = "Perceptual encoder pretraining" if phase.phase == "pretrain" else "Dual-decision RNN (No Bottleneck)"
        save_training_history(
            phase.rows,
            project_dir / "results" / str(phase.seed),
            project_dir / "figures" / str(phase.seed),
            prefix=phase.phase,
            title=f"{name} - seed {phase.seed}, run {phase.run} (rounded log values)",
            plot=plot,
            suffix="_from_log",
        )
    return ParsedLog(phases=selected, warnings=parsed.warnings)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="Recover only logs/seed_N.log (default: all seed logs).")
    parser.add_argument("--run", type=int, help="Explicit run number for a concatenated or restarted log.")
    parser.add_argument("--no-plot", action="store_true", help="Write recovered CSV files without PNG figures.")
    parser.add_argument("--project-dir", type=Path, default=PROJECT, help="Project containing logs, results and figures.")
    args = parser.parse_args(argv)
    project = args.project_dir.resolve()
    if args.seed is not None:
        paths = [project / "logs" / f"seed_{args.seed}.log"]
    else:
        paths = sorted(
            (path for path in (project / "logs").glob("seed_*.log") if _SEED_FILE.fullmatch(path.name)),
            key=lambda path: int(_SEED_FILE.fullmatch(path.name)[1]),
        )
    if not paths:
        parser.error(f"No seed_N.log files found in {project / 'logs'}")
    failed = False
    for path in paths:
        try:
            parsed = recover_training_log(path, project_dir=project, seed=args.seed, run=args.run, plot=not args.no_plot)
        except (OSError, ValueError) as error:
            print(f"ERROR {path.name}: {error}", file=sys.stderr)
            failed = True
            continue
        for warning in parsed.warnings:
            print(f"WARNING {path.name}: {warning}", file=sys.stderr)
        for phase in parsed.phases:
            print(f"Recovered seed {phase.seed}, run {phase.run}, {phase.phase}: {len(phase.rows)} epochs.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
