# -*- coding: utf-8 -*-
"""按被试/session 绘制 clean_EEG 的刺激锁时、正确 trial、区域平均 ERP。

直接运行处理全部被试；例如：
    python scripts/py/plot_clean_epochs_erp.py --subjects sub18 sub19

默认：S1 按 acc1、S2 按 acc2 筛选正确 trial，分别计算 P1/N1/P2/P300 区域均值，
每名被试一张图，比较 session 3、4，显示 -200 至 +300 ms。FCz 为参考电极，
不纳入区域平均。P300 区域照常画波形，但时间窗不足时不计算成分均值。
--analysis channels 可运行原来的逐通道 S1/S2、R1/R2 模式。
只读 clean_epochs 文件。旧拼接格式严格检查长度并按样本去除基线前缀；
v2 格式使用 eeg_baseline.py 的 S1 均值。详见 README.md 的区域 ERP 章节。
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import mne
import numpy as np

from eeg_baseline import apply_analysis_baseline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TASK_TO_LOCK = {"task1": "S1", "task2": "S2", "response1": "R1", "response2": "R2"}
NATIVE_START = {"S1": -1.2, "S2": -.42, "R1": -.5, "R2": -.5}
FILE_PATTERN = re.compile(
    r"^clean_epochs_(task1|task2|response1|response2)_ICA_(sub\d+)_.+_sess(\d+)-epo\.fif$",
    re.IGNORECASE,
)
COLORS = ("#2563eb", "#dc2626", "#15803d", "#9333ea")


@dataclass
class ERP:
    ch_names: tuple[str, ...]
    times: np.ndarray                 # 秒，真实锁时坐标
    data: np.ndarray                  # channel × time，伏特
    n_epochs: int
    format: str
    baseline: str


def discover_files(data_dir, sessions=(3, 4), subjects=None):
    """只搜 clean 文件，按被试、事件和 session 分组，避免混入 AR 文件。"""
    groups = {}
    wanted = None if subjects is None else {s.lower() for s in subjects}
    for path in sorted(Path(data_dir).rglob("clean_epochs_*-epo.fif")):
        match = FILE_PATTERN.fullmatch(path.name)
        if not match:
            continue
        task, subject, session = match.groups()
        subject, session = subject.lower(), int(session)
        if session not in sessions or (wanted is not None and subject not in wanted):
            continue
        key = (subject, TASK_TO_LOCK[task.lower()], session)
        groups.setdefault(key, []).append(path)
    return groups


def epochs_to_erp(epochs, lock, include_bads=False, channels=None):
    """平均所有保留 trial；不跨通道、被试、事件或 session 平均。"""
    prefix = "O" if lock.startswith("S") else "P"
    requested = None if channels is None else {ch.upper() for ch in channels}
    names = [name for name, kind in zip(epochs.ch_names, epochs.get_channel_types())
             if kind == "eeg" and (name.upper().startswith(prefix) if requested is None
                                   else name.upper() in requested)
             and (include_bads or name not in epochs.info["bads"])]
    if not names:
        raise ValueError(f"{lock}: no usable {prefix}* EEG channels")
    if len(epochs) == 0:
        raise ValueError(f"{lock}: no retained trials")
    selected = epochs.copy().pick(names)
    md = selected.metadata
    if md is not None and any(str(c).startswith("s1b_") for c in md.columns):
        # 校验 schema、trial key、通道匹配，已校正数据不会重复扣除。
        selected = apply_analysis_baseline(selected, (-1.2, 0), copy=False)
        mean = selected.get_data(copy=False).mean(axis=0)
        times = selected.times.copy()
        source_format, baseline = "v2", "stored_common_S1_mean_-1.2_to_0_s"
    else:
        # 此处只支持已核实的旧版格式。不能将任意无 metadata 文件猜作旧格式。
        sfreq = float(selected.info["sfreq"])
        start = NATIVE_START[lock]
        native_count = round(.3 * sfreq) - round(start * sfreq) + 1
        prefix_count = 0 if lock == "S1" else round(1.2 * sfreq) + 1
        saved_start = start if lock == "S1" else start - 1.2
        expected_start = round(saved_start * sfreq) / sfreq
        if (selected.baseline is not None
                or len(selected.times) != native_count + prefix_count
                or not np.isclose(selected.times[0], expected_start, rtol=0, atol=1e-8)):
            raise ValueError(
                f"{lock}: unsupported legacy epoch layout or pre-applied local baseline. "
                f"Expected tmin={expected_start}, n_times={native_count + prefix_count}, "
                "baseline=None. Use the original clean FIF or rerun v2 preprocessing."
            )
        mean = selected.get_data(copy=False).mean(axis=0)
        baseline_count = round(1.2 * sfreq) + 1
        offset = mean[:, :baseline_count].mean(axis=1, keepdims=True)
        mean = mean[:, prefix_count:] - offset
        # 拼接含 S1 0 ms 端点：不能直接 crop 原来的伪时间轴（会偏一个采样点）。
        times = (np.arange(native_count) + round(start * sfreq)) / sfreq
        source_format = "legacy"
        baseline = ("legacy_S1_own_mean_-1.2_to_0_s" if lock == "S1"
                    else "legacy_prepended_S1_mean_pre_ICA")
    if not np.isfinite(mean).all():
        raise ValueError(f"{lock}: nonfinite EEG samples")
    return ERP(tuple(names), times, mean, len(selected), source_format, baseline)


def combine_erps(parts):
    """同一被试/事件/session 的多文件按 trial 数加权，按通道名对齐。"""
    if not parts:
        raise ValueError("No ERP inputs")
    first = parts[0]
    total = np.zeros_like(first.data)
    count = 0
    for part in parts:
        if part.format != first.format or part.baseline != first.baseline:
            raise ValueError("Cannot pool different epoch formats/baseline sources")
        if (set(part.ch_names) != set(first.ch_names)
                or part.times.shape != first.times.shape
                or not np.allclose(part.times, first.times, rtol=0, atol=1e-9)):
            raise ValueError("Within-session files differ in channel set or time grid")
        if part.n_epochs <= 0:
            raise ValueError("No retained trials")
        order = [part.ch_names.index(name) for name in first.ch_names]
        total += part.data[order] * part.n_epochs
        count += part.n_epochs
    return ERP(first.ch_names, first.times.copy(), total / count, count, first.format, first.baseline)


def read_bad_channel_notes(data_dir):
    """外部坏道笔记仅作图上提示；不会自动改变 FIF 的坏道状态或插值。"""
    path = Path(data_dir) / "坏道.txt"
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8-sig")
    notes = {}
    for line in text.splitlines():
        fields = line.split()
        if fields and fields[0].isdigit():
            notes[f"sub{int(fields[0]):02d}"] = {name.upper() for name in fields[1:]}
    return notes


def plot_family(subject, erps, locks, sessions, output, bad_notes=(), tmin=None, tmax=None, dpi=180):
    """每通道两个相邻子图（S1/S2 或 R1/R2），每子图叠加各 session。"""
    channels = list(dict.fromkeys(
        ch for lock in locks for session in sessions
        if (lock, session) in erps for ch in erps[lock, session].ch_names
    ))
    if not channels:
        return None
    pairs_per_row = 1 if len(channels) <= 4 else 2
    nrows = int(np.ceil(len(channels) / pairs_per_row))
    fig, axes = plt.subplots(nrows, 2 * pairs_per_row, squeeze=False,
                             figsize=(7.4 * pairs_per_row, 2.5 * nrows + 1.2), sharey=True)
    shown_values = []
    for channel_index, channel in enumerate(channels):
        row, pair = divmod(channel_index, pairs_per_row)
        for lock_index, lock in enumerate(locks):
            ax = axes[row, pair * 2 + lock_index]
            notes = []
            for session_index, session in enumerate(sessions):
                curve = erps.get((lock, session))
                if curve is None or channel not in curve.ch_names:
                    notes.append(f"s{session}: missing/excluded")
                    continue
                mask = np.ones(len(curve.times), dtype=bool)
                if tmin is not None:
                    mask &= curve.times >= tmin - 1e-9
                if tmax is not None:
                    mask &= curve.times <= tmax + 1e-9
                if not mask.any():
                    raise ValueError(f"{subject} {lock}: requested plot range contains no samples")
                values = curve.data[curve.ch_names.index(channel), mask] * 1e6
                shown_values.append(values)
                ax.plot(curve.times[mask] * 1000, values, lw=1.3,
                        color=COLORS[session_index % len(COLORS)], label=f"Session {session}")
                notes.append(f"s{session}: n={curve.n_epochs}")
            flagged = channel.upper() in bad_notes
            ax.set_title(f"{channel} | {lock}" + (" *" if flagged else ""),
                         fontsize=10, color="#b45309" if flagged else "#1f2937")
            ax.text(.02, .97, "  /  ".join(notes), transform=ax.transAxes,
                    va="top", fontsize=7, color="#555555")
            ax.axvline(0, color="#777777", ls="--", lw=.7)
            ax.axhline(0, color="#999999", lw=.6)
            ax.set_xlabel("Time from stimulus (ms)" if lock.startswith("S") else "Time from response (ms)", fontsize=8)
            if lock_index == 0:
                ax.set_ylabel("Amplitude (µV)", fontsize=8)
            ax.grid(alpha=.12)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8)
    for index in range(len(channels), nrows * pairs_per_row):
        row, pair = divmod(index, pairs_per_row)
        for col in (pair * 2, pair * 2 + 1):
            axes[row, col].set_visible(False)
    if shown_values:
        low = min(values.min() for values in shown_values)
        high = max(values.max() for values in shown_values)
        pad = max((high - low) * .15, .1)
        axes[0, 0].set_ylim(low - pad, high + pad)
    prefix = "O" if locks[0].startswith("S") else "P"
    fig.suptitle(f"{subject} | {' / '.join(locks)} | {prefix}* channels", y=.985, fontsize=15)
    handles = [Line2D([0], [0], color=COLORS[i % len(COLORS)], lw=2, label=f"Session {s}")
               for i, s in enumerate(sessions)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .955),
               ncol=len(sessions), frameon=False, fontsize=10)
    footer = "Within-subject trial means; S1-source baseline; positive up; shared amplitude scale."
    if any(ch.upper() in bad_notes for ch in channels):
        footer += "\n* Listed in external bad-channel notes; present and unflagged in FIF. Inspect before interpretation."
    fig.text(.5, .014, footer, ha="center", va="bottom", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, .06 if nrows <= 4 else .04, 1, .90 if nrows <= 4 else .94))
    path = Path(output) / f"{subject}_{''.join(locks)}_{prefix}_sess{'-'.join(map(str, sessions))}.png"
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return path


def run(args):
    """旧版逐通道模式：保留为显式 --analysis channels 选项。"""
    groups = discover_files(args.data_dir, args.sessions, args.subjects)
    subjects = sorted(set(key[0] for key in groups))
    if not subjects:
        raise ValueError(f"No matching clean epoch files in {args.data_dir}")
    if args.subjects:
        missing = set(s.lower() for s in args.subjects) - set(subjects)
        if missing:
            raise ValueError(f"Requested subjects not found: {sorted(missing)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    external_bads = read_bad_channel_notes(args.data_dir)
    rows, errors, figure_count = [], [], 0
    for subject in subjects:
        erps = {}
        output = args.output_dir / subject
        output.mkdir(exist_ok=True)
        for lock in TASK_TO_LOCK.values():
            for session in args.sessions:
                paths = groups.get((subject, lock, session), [])
                record = {"subject": subject, "lock": lock, "session": session,
                          "files": " | ".join(str(p.resolve()) for p in paths)}
                try:
                    if not paths:
                        raise ValueError("Missing clean epochs")
                    parts, excluded = [], set()
                    for path in paths:
                        epochs = mne.read_epochs(path, preload=True, proj=False, verbose=False)
                        excluded.update(epochs.info["bads"])
                        parts.append(epochs_to_erp(epochs, lock, args.include_bads))
                        del epochs
                    result = combine_erps(parts)
                    erps[lock, session] = result
                    record.update(status="ok", n_epochs=result.n_epochs, format=result.format,
                                  baseline=result.baseline, channels=";".join(result.ch_names),
                                  tmin_s=result.times[0], tmax_s=result.times[-1],
                                  fif_bad_channels=";".join(sorted(excluded)),
                                  external_bad_notes=";".join(ch for ch in result.ch_names
                                      if ch.upper() in external_bads.get(subject, set())), error="")
                except Exception as exc:
                    message = f"{subject} {lock} session {session}: {exc}"
                    errors.append(message)
                    record.update(status="error", error=str(exc))
                    print(f"[ERROR] {message}", file=sys.stderr, flush=True)
                rows.append(record)
        # 禁止将 legacy 和 v2 不同基线来源当作 session 效应比较。
        if len({result.format for result in erps.values()}) > 1:
            raise ValueError(f"{subject}: mixed legacy/v2 files; regenerate a consistent input set")
        arrays = {}
        for (lock, session), result in erps.items():
            key = f"{lock}_sess{session}"
            arrays.update({f"{key}_times_s": result.times, f"{key}_data_v": result.data,
                           f"{key}_channels": np.asarray(result.ch_names),
                           f"{key}_n_epochs": np.asarray(result.n_epochs),
                           f"{key}_baseline": np.asarray(result.baseline)})
        if arrays:
            np.savez_compressed(output / f"{subject}_erp_sess{'-'.join(map(str, args.sessions))}.npz", **arrays)
        for locks in (("S1", "S2"), ("R1", "R2")):
            path = plot_family(subject, erps, locks, args.sessions, output,
                               external_bads.get(subject, set()), args.tmin, args.tmax, args.dpi)
            if path is not None:
                figure_count += 1
                print(f"[SAVED] {path}", flush=True)
    fields = ["subject", "lock", "session", "status", "n_epochs", "format", "baseline",
              "channels", "tmin_s", "tmax_s", "fif_bad_channels", "external_bad_notes", "files", "error"]
    manifest = args.output_dir / "erp_manifest.csv"
    with manifest.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[DONE] {len(subjects)} subjects; {figure_count} figures; {len(errors)} errors. {manifest}", flush=True)
    return 1 if errors else 0


def run_roi(args):
    """S1/S2 各自正确 trial → 通道 ERP → 等权区域平均 → session 对比。"""
    import pandas as pd
    from erp_behavior import load_behavior, align_correct_trials
    from erp_regions import ROIS, REFERENCE_CHANNELS, average_region, component_measure, plot_regions

    groups = {key: paths for key, paths in discover_files(args.data_dir, args.sessions, args.subjects).items()
              if key[1] in ("S1", "S2")}
    subjects = sorted({key[0] for key in groups})
    if not subjects:
        raise ValueError(f"No stimulus-locked clean epochs in {args.data_dir}")
    if args.subjects and set(s.lower() for s in args.subjects) - set(subjects):
        raise ValueError("Some requested subjects have no stimulus epochs")
    rois = tuple(roi for roi in ROIS if args.roi_set == "all" or roi.primary)
    channels = tuple(dict.fromkeys(ch for roi in rois for ch in roi.channels
                                   if ch.upper() not in REFERENCE_CHANNELS))
    behavior = load_behavior(args.behavior_file)
    external_bads = read_bad_channel_notes(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest, audit_frames, measurements, errors = [], [], [], []
    figure_count = 0
    for subject in subjects:
        output = args.output_dir / subject
        output.mkdir(exist_ok=True)
        erps = {}
        for lock in ("S1", "S2"):
            for session in args.sessions:
                paths = groups.get((subject, lock, session), [])
                record = dict(subject=subject, lock=lock, session=session,
                              accuracy_column="acc1" if lock == "S1" else "acc2",
                              files=" | ".join(str(p.resolve()) for p in paths))
                try:
                    if not paths:
                        raise ValueError("Missing clean stimulus epochs")
                    parts, total, correct, fif_bads = [], 0, 0, set()
                    for path in paths:
                        epochs = mne.read_epochs(path, preload=True, proj=False, verbose=False)
                        keep, audit = align_correct_trials(epochs, path, behavior, args.raw_dir, subject, lock, session)
                        audit = audit.assign(subject=subject, lock=lock, session=session, epoch_file=str(path.resolve()))
                        audit_frames.append(audit)
                        total += len(epochs)
                        correct += int(keep.sum())
                        fif_bads.update(epochs.info["bads"])
                        if keep.any():
                            parts.append(epochs_to_erp(epochs[keep], lock, args.include_bads, channels=channels))
                        del epochs
                    record.update(n_total=total, n_correct=correct, fif_bad_channels=";".join(sorted(fif_bads)))
                    if not parts:
                        record.update(status="no_correct_trials", error="")
                    else:
                        result = combine_erps(parts)
                        erps[lock, session] = result
                        record.update(status="ok", format=result.format, baseline=result.baseline,
                                      tmin_s=result.times[0], tmax_s=result.times[-1],
                                      channels=";".join(result.ch_names), error="")
                except Exception as exc:
                    message = f"{subject} {lock} session {session}: {exc}"
                    errors.append(message)
                    record.update(status="error", error=str(exc))
                    print(f"[ERROR] {message}", file=sys.stderr, flush=True)
                manifest.append(record)
        if len({erp.format for erp in erps.values()}) > 1:
            raise ValueError(f"{subject}: mixed legacy/v2 input; regenerate consistent epochs")
        regional, arrays = {}, {}
        for lock in ("S1", "S2"):
            for session in args.sessions:
                erp = erps.get((lock, session))
                curves = []
                for roi in rois:
                    row = dict(subject=subject, lock=lock, session=session, component=roi.component,
                               roi=roi.key, requested_channels=";".join(roi.channels),
                               window_start_ms=roi.window[0] * 1000, window_end_ms=roi.window[1] * 1000,
                               external_bad_notes=";".join(ch for ch in roi.channels
                                   if ch.upper() in external_bads.get(subject, set())))
                    if erp is None:
                        row.update(status="no_erp", n_correct=0, mean_amplitude_uV=np.nan, window_samples=0)
                    else:
                        region = average_region(erp, roi)
                        regional[roi.key, lock, session] = region
                        curves.append(region)
                        status, mean_uv, sample_count = component_measure(region)
                        row.update(status=status, n_correct=region.n_epochs, used_channels=";".join(region.used_channels),
                                   missing_channels=";".join(region.missing_channels),
                                   reference_channels=";".join(region.reference_channels),
                                   mean_amplitude_uV=mean_uv, window_samples=sample_count,
                                   epoch_end_ms=region.times[-1] * 1000)
                    measurements.append(row)
                if erp is not None:
                    key = f"{lock}_sess{session}"
                    arrays.update({f"{key}_times_s": erp.times, f"{key}_n_correct": np.asarray(erp.n_epochs),
                                   f"{key}_channel_names": np.asarray(erp.ch_names), f"{key}_channel_data_v": erp.data,
                                   f"{key}_roi_keys": np.asarray([c.roi.key for c in curves]),
                                   f"{key}_roi_data_v": np.stack([c.data for c in curves]),
                                   f"{key}_roi_channels": np.asarray([";".join(c.used_channels) for c in curves]),
                                   f"{key}_roi_status": np.asarray([c.status for c in curves]),
                                   f"{key}_baseline": np.asarray(erp.baseline)})
        if arrays:
            np.savez_compressed(output / f"{subject}_correct_ROI_sess{'-'.join(map(str, args.sessions))}.npz", **arrays)
        path = plot_regions(subject, regional, rois, args.sessions, output,
                            tmin=-.2 if args.tmin is None else args.tmin,
                            tmax=.3 if args.tmax is None else args.tmax, dpi=args.dpi,
                            bad_notes=external_bads.get(subject, set()))
        figure_count += 1
        print(f"[SAVED] {path}", flush=True)
    pd.DataFrame(manifest).to_csv(args.output_dir / "erp_roi_manifest.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(measurements).to_csv(args.output_dir / "erp_component_means.csv", index=False, encoding="utf-8-sig")
    if audit_frames:
        pd.concat(audit_frames, ignore_index=True).to_csv(args.output_dir / "erp_trial_selection.csv", index=False, encoding="utf-8-sig")
    incomplete = sum(row["status"] == "insufficient_time" for row in measurements)
    print(f"[DONE] {len(subjects)} subjects; {figure_count} ROI figures; {len(errors)} errors; "
          f"{incomplete} component windows unavailable. Output: {args.output_dir}", flush=True)
    return 1 if errors else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "clean_EEG")
    parser.add_argument("--output-dir", type=Path, help="Default: erp_correct_roi_by_subject_session (ROI mode)")
    parser.add_argument("--analysis", choices=("roi", "channels"), default="roi", help="Default: correct-trial stimulus ROI analysis")
    parser.add_argument("--roi-set", choices=("all", "primary"), default="all", help="Include all supplied region variants or only primary regions")
    parser.add_argument("--behavior-file", type=Path, default=PROJECT_ROOT / "data" / "behavior_for_behavior" / "data_wide_wmPred.txt")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data" / "eeg", help="Original VMRK files used only to verify trial identity")
    parser.add_argument("--subjects", nargs="+", help="e.g. sub18 sub19; default: all subjects")
    parser.add_argument("--sessions", nargs="+", type=int, default=[3, 4])
    parser.add_argument("--tmin", type=float, help="Optional plot start in seconds; baseline calculation unchanged")
    parser.add_argument("--tmax", type=float, help="Optional plot end in seconds")
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--include-bads", action="store_true", help="Include channels flagged bad in FIF (no interpolation)")
    args = parser.parse_args(argv)
    if args.output_dir is None:
        args.output_dir = PROJECT_ROOT / "figures" / ("erp_correct_roi_by_subject_session" if args.analysis == "roi" else "erp_by_subject_session")
    if len(set(args.sessions)) != len(args.sessions) or any(s <= 0 for s in args.sessions):
        parser.error("--sessions must contain distinct positive integers")
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    if args.tmin is not None and args.tmax is not None and args.tmin >= args.tmax:
        parser.error("--tmin must be smaller than --tmax")
    try:
        return run_roi(args) if args.analysis == "roi" else run(args)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
