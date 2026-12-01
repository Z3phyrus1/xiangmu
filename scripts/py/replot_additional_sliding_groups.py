"""Redraw saved 45/47 group results without refitting or running permutations."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _times(values):
    times = np.asarray(values, float)
    if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Invalid cached group time axis')
    return times


def _curves(values, times):
    array = np.asarray(values, float)
    if (array.ndim != 2 or len(array) < 2 or array.shape[1] != len(times)
            or not np.isfinite(array).all() or np.any((array < 0) | (array > 1))):
        raise ValueError('Invalid cached subject ROC AUC curves')
    return array


def _behavior_plot(cache, saved, category, root, style):
    key = cache.parent.name
    match = re.fullmatch(r'(s1|r1|s2)_(acc1|acc2|w1)_behavior_difficulty', key)
    if not match or str(saved['schema'].item()) != 'behavior-threshold-decoding-v1':
        raise ValueError('Unknown behavior group condition/schema')
    lock, target = match.groups()
    rule = str(saved['rule_sha256'].item())
    config = json.loads(str(saved['config_json'].item()))
    if (not re.fullmatch(r'[0-9a-f]{64}', rule) or cache.parent.parent.name != rule[:12]
            or config.get('rule_sha256') != rule or config.get('lock') != lock or config.get('target') != target):
        raise ValueError('Cached behavior definition/condition mismatch')
    times = _times(saved['times'])
    hard, easy = _curves(saved['hard'], times), _curves(saved['easy'], times)
    if hard.shape != easy.shape or target == 'w1':
        raise ValueError('Invalid or non-estimable paired behavior confidence cache')
    fig, ax = plt.subplots(figsize=(10, 5.5))
    try:
        for name, array, color, line in [('hard', hard, '#1f77b4', '-'), ('easy', easy, '#e68100', '--')]:
            mean = array.mean(axis=0)
            sem = array.std(axis=0, ddof=1)/np.sqrt(len(array))
            ax.plot(times, mean, color=color, linestyle=line, label=name, linewidth=2)
            ax.fill_between(times, mean-sem, mean+sem, color=color, alpha=.18)
        ax.axhline(.5, color='gray', linestyle=':')
        ax.axvline(0, color='gray', linestyle=':')
        for name, height, color, label in [('hard', 1.025, 'gold', 'hard > chance'),
                ('easy', 1.075, 'red', 'easy > chance'), ('difference', 1.125, 'black', 'hard vs easy (paired)')]:
            mask = np.asarray(saved[name+'_significant'])
            if mask.shape != times.shape or not np.isin(mask, [0, 1]).all():
                raise ValueError('Invalid cached significance mask')
            indices = np.flatnonzero(mask)
            segments = np.split(indices, np.flatnonzero(np.diff(indices) > 1)+1)
            half = np.median(np.diff(times))/2
            for i, segment in enumerate(s for s in segments if len(s)):
                ax.plot([times[segment[0]]-half, times[segment[-1]]+half], [height, height],
                        transform=ax.get_xaxis_transform(), color=color, linewidth=4, clip_on=False,
                        label=label if i == 0 else '_nolegend_')
        lower = min((v.mean(axis=0)-v.std(axis=0, ddof=1)/np.sqrt(len(v))).min() for v in (hard, easy))
        upper = max((v.mean(axis=0)+v.std(axis=0, ddof=1)/np.sqrt(len(v))).max() for v in (hard, easy))
        ax.set_ylim(min(.45, lower-.01), max(.65, upper+.01))
        ax.set_title('{} | {} | {} | hard vs easy'.format(category, lock, target), pad=58)
        style.style_sliding_axis(ax, times, lock, metric='ROC AUC')
        fig.text(.5, .018, 'Paired subject means +/- SEM; behavior-selected exploratory groups.\n'
                 'Cached cluster membership; correction over time within each test.', ha='center', fontsize=8)
        fig.tight_layout(rect=(0, .12, 1, 1))
        old_dir = root/'figures'/('group_behavior_difficulty_'+category)/rule[:12]/key
        for suffix in ('png', 'pdf'):
            style.save_sliding_figure(fig, old_dir/(key+'.'+suffix), identity='rule_'+rule, dpi=180, bbox_inches='tight')
    finally:
        plt.close(fig)


def _loso_plot(cache, saved, category, root, folder):
    metadata = json.loads(str(saved['metadata_json'].item()))
    if metadata.get('schema') != 'dot-line-loso-group-v1' or metadata.get('category') != category:
        raise ValueError('Cached LOSO schema/category mismatch')
    lock, direction = metadata.get('load_data'), metadata.get('direction')
    if lock not in ('s1', 's2') or direction not in ('dot_to_line', 'line_to_dot'):
        raise ValueError('Invalid cached LOSO condition')
    if cache.parent.name != '{}_w1_{}_sliding_loso'.format(lock, direction):
        raise ValueError('Cached LOSO path/condition mismatch')
    times = _times(saved['times'])
    scores = _curves(saved['scores'], times)
    for field, expected in [('mean_auc', scores.mean(axis=0)), ('sd_auc', scores.std(axis=0, ddof=1))]:
        if saved[field].shape != times.shape or not np.allclose(saved[field], expected, rtol=0, atol=1e-12):
            raise ValueError('Cached LOSO descriptive statistic mismatch: '+field)
    starts, stops, pvalues = saved['cluster_starts'], saved['cluster_stops'], saved['cluster_p_values']
    if (starts.ndim != 1 or stops.shape != starts.shape or pvalues.shape != starts.shape
            or starts.dtype.kind not in 'iu' or stops.dtype.kind not in 'iu'
            or np.any(starts < 0) or np.any(stops > len(times)) or np.any(starts >= stops)
            or not np.isfinite(pvalues).all() or np.any((pvalues < 0) | (pvalues > 1))):
        raise ValueError('Invalid cached LOSO cluster intervals')
    alpha = float(metadata['alpha'])
    if not 0 < alpha < 1:
        raise ValueError('Invalid cached alpha')
    entry = _module(folder/'45.0.group_dot_line_loso.py', '_cached_loso_plot_'+category)
    old_dir = root/'figures'/('group_dot_line_loso_'+category)/cache.parent.name
    entry.plot_group(old_dir, lock, direction, times, saved, alpha)


def run(project_root, category, family, *, scripts_root=None):
    root = Path(project_root)
    if category not in ('discrete', 'nondiscrete') or family not in ('loso', 'behavior'):
        raise ValueError('Unknown category/family')
    base = Path(scripts_root) if scripts_root is not None else root/'scripts/py'
    folder = base/('3.decoding_'+category)
    name = ('group_dot_line_loso_' if family == 'loso' else 'group_behavior_difficulty_')+category
    caches = sorted((root/'results'/name).rglob('group.npz'))
    if not caches:
        print('[SKIP] No completed group caches: '+name, flush=True)
        return 0
    style = _module(folder/'group_plot_style.py', '_cached_group_style_'+category)
    for cache in caches:
        before = hashlib.sha256(cache.read_bytes()).hexdigest()
        with np.load(cache, allow_pickle=False) as archive:
            saved = {key: archive[key] for key in archive.files}
        if family == 'loso':
            _loso_plot(cache, saved, category, root, folder)
        else:
            _behavior_plot(cache, saved, category, root, style)
        if hashlib.sha256(cache.read_bytes()).hexdigest() != before:
            raise RuntimeError('Group cache changed while plotting: '+str(cache))
        print('[REDRAW] '+str(cache), flush=True)
    return len(caches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', required=True, type=Path)
    parser.add_argument('--category', required=True, choices=('discrete', 'nondiscrete'))
    parser.add_argument('--family', required=True, choices=('loso', 'behavior'))
    args = parser.parse_args()
    run(args.project_root, args.category, args.family)


if __name__ == '__main__':
    main()
