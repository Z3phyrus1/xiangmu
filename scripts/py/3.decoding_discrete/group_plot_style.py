"""Local seaborn formatting for group time courses, without changing statistics."""
import hashlib
from pathlib import Path
import re

import numpy as np
import seaborn as sns
from matplotlib.transforms import BboxBase, IdentityTransform
from matplotlib.ticker import Locator


STYLE_VERSION = '2026-11-19-all-sliding-flat'


def sliding_figure_path(path, *, identity=None):
    """Flatten project figure paths, retaining family/category/condition identity.

    Explicit custom outputs outside a ``figures`` tree remain custom outputs.
    The short hash disambiguates sanitized/truncated names; a behavior rule's
    full identity can be supplied separately and is retained in the filename.
    This function never moves, deletes, or reads numerical result files.
    """
    path = Path(path)
    ancestors = [parent for parent in path.parents if parent.name == 'figures']
    if not ancestors:
        return path
    root = ancestors[0]
    destination = root / 'group_sliding_category_comparison'
    if path.parent == destination:
        if identity is None:
            return path
        encoded = re.sub(r'[^\w.\-]+', '_', str(identity), flags=re.UNICODE).strip('._')
        if re.search(r'__'+re.escape(encoded)+r'__[0-9a-f]{10}$', path.stem):
            return path
    relative = path.relative_to(root)
    parts = list(relative.with_suffix('').parts)
    if parts[0] == destination.name:
        parts.pop(0)
    # Include the original relative path, so flattening cannot silently merge
    # two different families, categories, or differently sanitized names.
    digest = hashlib.sha256((relative.with_suffix('').as_posix()+'|'+str(identity or '')).encode('utf-8')).hexdigest()[:10]
    clean = lambda value: re.sub(r'[^\w.\-]+', '_', value, flags=re.UNICODE).strip('._') or 'figure'
    # The rule already identifies its directory. Prefer the family and actual
    # condition in the readable prefix rather than repeating its short hash.
    readable = (parts[0], parts[-1]) if identity and len(parts) > 1 else parts
    stem = '__'.join(clean(part) for part in readable)
    tail = ('__'+clean(str(identity))) if identity else ''
    tail += '__'+digest
    # Leave room for Windows project/temp roots and preserve the complete rule
    # identity. PNG and PDF of one figure deliberately share the same basename.
    budget = 140-len(path.suffix)-len(tail)
    if budget < 12:
        raise ValueError('Figure identity is too long for a portable filename')
    stem = stem[:budget].rstrip('._') + tail
    return destination / (stem + path.suffix)


def save_sliding_figure(fig, path, *, identity=None, **kwargs):
    """Save a group figure to its routed destination and report the real path."""
    output = sliding_figure_path(path, identity=identity)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, **kwargs)
    print('[FIGURE] '+str(output), flush=True)
    return output


class _EndpointTicks(Locator):
    """Keep nominal boundary ticks while letting interior ticks follow layout."""

    def __init__(self, base, endpoints):
        super().__init__()
        self.base = base
        self.endpoints = endpoints

    def set_axis(self, axis):
        super().set_axis(axis)
        self.base.set_axis(axis)

    def __call__(self):
        return self.tick_values(*self.axis.get_view_interval())

    def tick_values(self, vmin, vmax):
        ticks = np.asarray(self.base.tick_values(vmin, vmax))
        tolerance = 32 * np.finfo(float).eps * max(1., abs(vmin), abs(vmax))
        ticks = ticks[(ticks >= vmin - tolerance) & (ticks <= vmax + tolerance)]
        for endpoint in self.endpoints:
            ticks = ticks[~np.isclose(ticks, endpoint, rtol=0, atol=tolerance)]
            ticks = np.append(ticks, endpoint)
        return self.raise_if_exceeds(np.sort(ticks))


def _compact_time_bounds(values):
    """Allow at most one sample (and 2% of span) to a nearby decimal tick.

    A 100-Hz epoch cropped to 0.3 s often ends at 0.29 s after resampling.
    Extend only the display, never the observations or their time coordinates.
    Sparse/irregular samples keep their exact bounds.
    """
    bounds = values[[0, -1]].copy()
    steps = np.diff(values)
    if len(values) < 4 or not np.allclose(steps, steps[0], rtol=1e-6, atol=1e-12):
        return bounds, ()
    span = bounds[1] - bounds[0]
    grid = 10. ** np.floor(np.log10(span / 5))
    tolerance = 32 * np.finfo(float).eps * max(1., np.max(np.abs(bounds)))
    max_extension = min(float(np.median(steps)), .02 * span)
    candidates = np.array([np.floor((bounds[0] + tolerance) / grid),
                           np.ceil((bounds[1] - tolerance) / grid)]) * grid
    endpoints = []
    for index, candidate in enumerate(candidates):
        gap = (bounds[index] - candidate) if index == 0 else (candidate - bounds[index])
        if -tolerance <= gap <= max_extension + tolerance:
            # Round floating-point representation, not the actual time samples.
            candidate = float(f'{candidate:.12g}')
            bounds[index] = min(candidate, bounds[index]) if index == 0 else max(candidate, bounds[index])
            endpoints.append(candidate)
    return bounds, tuple(endpoints)


class _LegendBand(BboxBase):
    """A measured right-hand legend region that follows layout and export DPI.

    Keeping every 'best' candidate outside the data axes also protects hlines
    collections, which Matplotlib's automatic collision scoring can overlook.
    """

    def __init__(self, ax, width_inches, height_inches, padding_inches):
        super().__init__()
        self.ax = ax
        self.width_inches = width_inches
        self.height_inches = height_inches
        self.padding_inches = padding_inches
        self.set_children(ax.bbox)

    def get_points(self):
        dpi = self.ax.figure.dpi
        data_box = self.ax.bbox
        left = data_box.x1 + dpi * (6 / 72)
        width = dpi * (self.width_inches + 2*self.padding_inches)
        height = max(data_box.height, dpi*(self.height_inches + 2*self.padding_inches))
        self._invalid = 0  # Allow later axes/layout invalidation to reach the legend.
        return np.array([[left, data_box.y0], [left+width, data_box.y0+height]])


def event_time_label(lock=None, *, title=None):
    """Resolve an event family from an explicit lock or an unambiguous title.

    Structured event names take precedence over a target such as ``s1-w1``
    mentioned in a Response1 regression title. Time ranges never infer locks.
    """
    text = str(lock if lock is not None else title or '').strip().lower()
    if text in ('s1', 's2'):
        return 'Time to stimulus (s)'
    if text in ('r1', 'r2'):
        return 'Time to response (s)'
    structured = set()
    if re.search(r'(?:task|t)[_\s-]*[12][_\s-]*stim(?:ulus)?|\bstimulus\b', text):
        structured.add('stimulus')
    if re.search(r'(?:task|t)[_\s-]*[12][_\s-]*resp(?:onse)?|\bresponse[12]?\b', text):
        structured.add('response')
    if not structured:
        if re.search(r'(?<![a-z])s[12]s?(?![a-z0-9])', text):
            structured.add('stimulus')
        if re.search(r'(?<![a-z])r[12]s?(?![a-z0-9])', text):
            structured.add('response')
    if len(structured) != 1:
        raise ValueError('Supply an unambiguous S1/S2/R1/R2 lock for the group time axis: ' + text)
    return 'Time to ' + structured.pop() + ' (s)'


def metric_label(metric):
    label = str(metric)
    if 'auc' not in label.lower():
        return label
    if 'Δ' in label or 'δ' in label.lower() or re.search(r'\bdelta\b', label, flags=re.I):
        return 'ΔROC AUC'
    if 'difference' in label.lower():
        return 'ROC AUC difference'
    return 'ROC AUC'


def style_sliding_axis(ax, times, lock=None, *, metric=None, title=None,
                       legend=True, legend_kwargs=None):
    """Use compact bounds and legends without parenthesized subject counts."""
    values = np.asarray(times, dtype=float)
    if (values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all()
            or np.any(np.diff(values) <= 0)):
        raise ValueError('Group time axis needs at least two finite, increasing samples')
    xlabel = event_time_label(lock, title=title)
    ylabel = metric_label(ax.get_ylabel() if metric is None else metric)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_facecolor('white')
    ax.grid(False, which='both', axis='both')
    sns.despine(ax=ax, top=True, right=True, left=False, bottom=False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_xmargin(0)
    bounds, endpoints = _compact_time_bounds(values)
    ax.set_xlim(*bounds)
    locator = ax.xaxis.get_major_locator()
    if isinstance(locator, _EndpointTicks):
        locator = locator.base
        ax.xaxis.set_major_locator(locator)
    if endpoints:
        ax.xaxis.set_major_locator(_EndpointTicks(locator, endpoints))
    ax.set_autoscalex_on(False)
    if legend:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            labels = [re.sub(r'\s*\(\s*n\s*=\s*\d+\s*\)', '', label, flags=re.I)
                      for label in labels]
            options = dict(fontsize=9, frameon=True, facecolor='white', framealpha=.9)
            options.update(legend_kwargs or {})
            options['loc'] = 'best'
            legend_artist = ax.legend(handles, labels, **options)
            renderer = ax.figure.canvas.get_renderer()
            size = legend_artist.get_window_extent(renderer)
            dpi = ax.figure.dpi
            padding = legend_artist.borderaxespad * legend_artist.prop.get_size_in_points()/72
            band = _LegendBand(ax, size.width/dpi, size.height/dpi, padding)
            legend_artist.set_bbox_to_anchor(band, transform=IdentityTransform())
            legend_artist.set_in_layout(True)
    elif ax.get_legend() is not None:
        ax.get_legend().remove()
    return ax
