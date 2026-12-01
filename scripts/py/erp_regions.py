"""ERP region definitions, equal-channel means, component windows and plotting."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


@dataclass(frozen=True)
class ROI:
    key: str
    component: str
    label: str
    channels: tuple[str, ...]
    window: tuple[float, float]
    primary: bool = True


# 通道 P1/P2 与同名 ERP 成分不同；以 component + region 命名，避免混淆。
ROIS = (
    ROI("P1_occipital", "P1", "Occipital", ("Oz", "O1", "O2"), (.08, .12)),
    ROI("P1_parieto_occipital", "P1", "Parieto-occipital", ("PO7", "PO8", "POz"), (.08, .12)),
    ROI("P1_Pz_supplement", "P1", "Pz supplement", ("Pz",), (.08, .12), False),
    ROI("N1_posterior", "N1", "Posterior", ("P7", "P8", "PO7", "PO8"), (.12, .2)),
    ROI("N1_anterior", "N1", "Frontocentral", ("Fz", "FCz", "Cz"), (.12, .2), False),
    ROI("P2_frontocentral", "P2", "Frontocentral", ("Fz", "FCz", "Cz", "F1", "F2", "FC1", "FC2"), (.17, .26)),
    ROI("P2_posterior", "P2", "Posterior", ("POz", "Oz", "O1", "O2"), (.17, .26), False),
    ROI("P300_centroparietal", "P300", "Centroparietal", ("Cz", "CPz", "Pz", "P1", "P2", "CP1", "CP2"), (.3, .5)),
    ROI("P300_alternative", "P300", "Alternative set", ("Fz", "C3", "Cz", "C4", "Pz", "Oz"), (.3, .5), False),
)

# 用户确认 FCz 是采集参考电极。没有保存其波形，不补零参与区域平均。
REFERENCE_CHANNELS = frozenset({"FCZ"})


@dataclass
class RegionERP:
    roi: ROI
    times: np.ndarray
    data: np.ndarray                   # 一维时间序列，伏特
    n_epochs: int
    status: str
    missing_channels: tuple[str, ...]
    used_channels: tuple[str, ...]
    reference_channels: tuple[str, ...]


def average_region(erp, roi):
    """各电极等权平均；缺失电极时不静默改变区域定义。"""
    lookup = {ch.upper(): index for index, ch in enumerate(erp.ch_names)}
    reference = tuple(ch for ch in roi.channels if ch.upper() in REFERENCE_CHANNELS)
    expected = tuple(ch for ch in roi.channels if ch.upper() not in REFERENCE_CHANNELS)
    missing = tuple(ch for ch in expected if ch.upper() not in lookup)
    used = tuple(ch for ch in expected if ch.upper() in lookup)
    data = (np.full(len(erp.times), np.nan) if missing else
            erp.data[[lookup[ch.upper()] for ch in used]].mean(axis=0))
    return RegionERP(roi, erp.times.copy(), data, erp.n_epochs,
                     "missing_channels" if missing else "ok", missing, used, reference)


def component_measure(region):
    """完整时间窗的平均幅值（µV）；不能用 300 ms 单个点代替 P300。"""
    if region.status != "ok":
        return region.status, np.nan, 0
    start, end = region.roi.window
    times = region.times
    tol = (np.median(np.diff(times)) * .51) if len(times) > 1 else 1e-9
    if len(times) < 2 or times[0] > start + tol or times[-1] < end - tol:
        return "insufficient_time", np.nan, 0
    mask = (times >= start - 1e-9) & (times <= end + 1e-9)
    if mask.sum() < 2:
        return "insufficient_time", np.nan, 0
    return "ok", float(region.data[mask].mean() * 1e6), int(mask.sum())


def plot_regions(subject, regional, rois, sessions, output, *, tmin=-.2, tmax=None,
                 dpi=180, bad_notes=()):
    """每行一个区域，左右 S1/S2，颜色区分 session；区域之间独立纵轴。"""
    colors = ("#2563eb", "#dc2626", "#15803d", "#9333ea")
    fig, axes = plt.subplots(len(rois), 2, figsize=(12.8, 2.55 * len(rois) + 1.2),
                             squeeze=False, sharey="row")
    incomplete = set()
    for row, roi in enumerate(rois):
        row_values = []
        for col, lock in enumerate(("S1", "S2")):
            ax = axes[row, col]
            labels = []
            warning_lines = set()
            bounds = []
            for index, session in enumerate(sessions):
                region = regional.get((roi.key, lock, session))
                if region is None:
                    labels.append(f"s{session}: no usable trials")
                    continue
                labels.append(f"s{session}: n={region.n_epochs}")
                mask = np.ones(len(region.times), dtype=bool)
                if tmin is not None:
                    mask &= region.times >= tmin - 1e-9
                if tmax is not None:
                    mask &= region.times <= tmax + 1e-9
                if not mask.any():
                    raise ValueError(f"{subject} {lock}: plot interval contains no samples")
                bounds.extend([region.times[mask][0], region.times[mask][-1]])
                if region.status == "ok":
                    values = region.data[mask] * 1e6
                    row_values.append(values)
                    ax.plot(region.times[mask] * 1000, values, color=colors[index % len(colors)], lw=1.4)
                else:
                    warning_lines.add("Missing/excluded: " + ", ".join(region.missing_channels))
                status, _, _ = component_measure(region)
                if status == "insufficient_time":
                    incomplete.add(roi.component)
                    warning_lines.add(f"{roi.component} window unavailable (needs {roi.window[1] * 1000:.0f} ms)")
            flagged = any(ch.upper() in bad_notes for ch in roi.channels)
            ax.set_title(f"{roi.component} | {roi.label} | {lock}" + (" *" if flagged else ""), fontsize=10.5,
                         color="#b45309" if flagged else "#1f2937", loc="left")
            ax.text(.015, .96, " / ".join(labels), va="top", transform=ax.transAxes, fontsize=8, color="#555555")
            if warning_lines:
                ax.text(.98, .06, "\n".join(sorted(warning_lines)), va="bottom", ha="right", transform=ax.transAxes,
                        fontsize=8, color="#b45309", bbox=dict(facecolor="white", edgecolor="none", alpha=.85))
            if bounds:
                start, end = roi.window
                lower, upper = min(bounds), max(bounds)
                if min(upper, end) > max(lower, start):
                    ax.axvspan(max(lower, start) * 1000, min(upper, end) * 1000,
                               color="#64748b", alpha=.12, zorder=0)
                ax.set_xlim(lower * 1000, upper * 1000)
            ax.axhline(0, color="#999999", lw=.6)
            ax.axvline(0, color="#777777", ls="--", lw=.8)
            ax.set_xlabel("Time from stimulus (ms)", fontsize=8)
            if col == 0:
                ax.set_ylabel("Amplitude (µV)", fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8)
            ax.grid(alpha=.12)
            channel_note = ", ".join(ch for ch in roi.channels if ch.upper() not in REFERENCE_CHANNELS)
            if any(ch.upper() in REFERENCE_CHANNELS for ch in roi.channels):
                channel_note += " (FCz: reference)"
            ax.text(.5, -.30, channel_note + f" | {roi.window[0] * 1000:.0f}–{roi.window[1] * 1000:.0f} ms",
                    ha="center", va="top", fontsize=8, color="#555555", transform=ax.transAxes)
        if row_values:
            low = min(values.min() for values in row_values)
            high = max(values.max() for values in row_values)
            padding = max((high - low) * .23, .15)
            axes[row, 0].set_ylim(low - padding, high + padding)
    fig.suptitle(f"{subject} | Stimulus-locked regional ERP | Correct trials", fontsize=16, y=.99)
    fig.text(.5, .971, "S1: acc1 = 1     |     S2: acc2 = 1     |     Equal channel means within each region",
             ha="center", fontsize=10, color="#555555")
    handles = [Line2D([0], [0], color=colors[i % len(colors)], lw=2, label=f"Session {s}") for i, s in enumerate(sessions)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .965), ncol=len(sessions), frameon=False)
    footer = "Shading: component window. Positive up. Same amplitude scale for S1/S2 within each region."
    if incomplete:
        footer += "\n" + ", ".join(sorted(incomplete)) + ": incomplete epoch coverage; no window amplitude calculated."
    if any(ch.upper() in bad_notes for roi in rois for ch in roi.channels):
        footer += "\n* Region includes an electrode listed in external bad-channel notes."
    fig.text(.5, .012, footer, ha="center", va="bottom", fontsize=9, color="#555555")
    fig.subplots_adjust(left=.065, right=.985, top=.93, bottom=.065, hspace=.80, wspace=.12)
    path = Path(output) / f"{subject}_S1S2_correct_ROI_sess{'-'.join(map(str, sessions))}.png"
    try:
        fig.savefig(path, dpi=dpi, facecolor="white")
    finally:
        plt.close(fig)
    return path
