"""Define an exploratory hard/easy threshold from pooled dual-decision behavior.

One-sided paired subject-level tests: accuracy(2nd) > accuracy(1st).
Test all fixed bin centers with BH-FDR; before the first nonpositive difference,
choose the significant center whose positive mean accuracy difference is smallest.
This does not change the legacy hard/easy constants or use a fitted crossing.
"""
import argparse
import hashlib
from io import StringIO
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[3]
EDGES = np.arange(0., 3.5, .5)
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2


def read_table(path):
    path = Path(path)
    if path.suffix.lower() in ('.xlsx', '.xlsm'):
        frame = pd.read_excel(path, header=None, dtype=str, keep_default_na=False)
        if frame.shape[1] == 1:
            frame = pd.read_csv(StringIO('\n'.join(frame.iloc[:, 0])), sep=None, engine='python')
        else:
            frame.columns = frame.iloc[0]
            frame = frame.iloc[1:].copy()
    else:
        frame = pd.read_csv(path, sep=None, engine='python', encoding='utf-8-sig')
    frame.columns = [str(c).strip().strip('"') for c in frame.columns]
    return frame


def default_data():
    paths = [ROOT/'data/behavior_for_behavior'/('data_nu'+suffix)
             for suffix in ('.txt', '.txt.xlsx', '.xlsx', '.csv')]
    return next((p for p in paths if p.is_file()), paths[0])


def bh_fdr(p):
    p = np.asarray(p, float)
    if p.ndim != 1 or not len(p) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Need valid p-values; cannot silently omit a candidate bin')
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order]*len(p)/np.arange(1, len(p)+1))[::-1])[::-1]
    result = np.empty_like(p)
    result[order] = np.minimum(adjusted, 1.)
    return result


def analyze(frame, alpha=.05):
    required = {'id', 'id_sess', 'dual', 'decision', 'task', 'acc', 's', 'block', 'trial'}
    if not required.issubset(frame.columns):
        raise ValueError('Missing long-table columns: '+str(sorted(required-set(frame.columns))))
    d = frame.copy()
    for c in ('id', 'dual', 'decision', 'acc', 's', 'block', 'trial'):
        d[c] = pd.to_numeric(d[c], errors='raise')
        if not np.isfinite(d[c]).all():
            raise ValueError('Nonfinite '+c)
    if not d['dual'].isin([0, 1]).all():
        raise ValueError('dual must be binary')
    d = d.loc[d.dual == 1].copy()
    if d.empty or not d.decision.isin([1, 2]).all() or not d.acc.isin([0, 1]).all():
        raise ValueError('Invalid dual choices/accuracy')
    if not d.task.isin(['motion', 'orientation']).all():
        raise ValueError('Unknown task type')
    if not np.equal(d.id, np.floor(d.id)).all() or (d.id <= 0).any():
        raise ValueError('Subject ids must be positive integers')
    keys = ['id', 'id_sess', 'block', 'trial']
    if d.duplicated(keys+['decision']).any():
        raise ValueError('Duplicate decision rows')
    paired = d.groupby(keys, observed=True).agg(n=('decision', 'size'), decisions=('decision', 'sum'), tasks=('task', 'nunique'))
    if not ((paired.n == 2) & (paired.decisions == 3) & (paired.tasks == 2)).all():
        raise ValueError('Every dual trial needs both decisions and task types')
    d['abs_s'] = d.s.abs()
    # Match R cut's right-closed bins; include the zero boundary explicitly.
    d['bin_index'] = pd.cut(d.abs_s, EDGES, labels=False, right=True, include_lowest=True)
    selected = d.loc[d.abs_s <= EDGES[-1]].copy()
    by_subject = selected.groupby(['id', 'decision', 'bin_index'], observed=True).agg(
        accuracy=('acc', 'mean'), n_trials=('acc', 'size')).reset_index()
    summaries = []
    subjects = []
    for index, center in enumerate(CENTERS):
        part = by_subject.loc[by_subject.bin_index == index]
        pair = part.pivot(index='id', columns='decision', values='accuracy').reindex(columns=[1, 2]).dropna()
        if len(pair) < 3:
            raise ValueError(f'Bin {center}: need at least 3 paired subjects')
        row = dict(bin_index=index, left=float(EDGES[index]), right=float(EDGES[index+1]),
                   center=float(center), n=len(pair), mean_first=float(pair[1].mean()),
                   mean_second=float(pair[2].mean()), sem_first=float(pair[1].sem()),
                   sem_second=float(pair[2].sem()), tested=True)
        stat = ttest_rel(pair[2], pair[1], alternative='greater')
        row.update(t=float(stat.statistic), p_raw=float(stat.pvalue),
                   difference=float((pair[2]-pair[1]).mean()))
        summaries.append(row)
        for subject, values in pair.iterrows():
            subjects.append(dict(subject='sub'+str(int(subject)), center=float(center),
                                 first=float(values[1]), second=float(values[2]),
                                 difference=float(values[2]-values[1])))
    summary = pd.DataFrame(summaries)
    summary['p_fdr'] = bh_fdr(summary.p_raw)
    nonpositive = summary.index[summary.difference <= 0].tolist()
    first_crossing = nonpositive[0] if nonpositive else len(summary)
    summary['before_crossing'] = summary.index < first_crossing
    summary['significant'] = summary.p_fdr < alpha
    eligible = summary.loc[summary.before_crossing & summary.significant & (summary.difference > 0)]
    # Deterministic tie-break: lower sigma, only if differences are identical.
    winner = eligible.sort_values(['difference', 'center']).head(1)
    threshold = float(winner.center.iloc[0]) if len(winner) else None
    summary['selected_threshold'] = summary.center.eq(threshold)
    references = {}
    first = d.loc[d.decision == 1].sort_values(keys)
    second = d.loc[d.decision == 2].set_index(keys)
    for (sid, session), group in first.groupby(['id', 'id_sess'], sort=False):
        paired_second = second.loc[pd.MultiIndex.from_frame(group[keys])]
        references.setdefault('sub'+str(int(sid)), {})[str(session)] = dict(
            abs1=group.abs_s.tolist(), acc1=group.acc.astype(int).tolist(), task1=group.task.tolist(),
            abs2=paired_second.abs_s.tolist(), acc2=paired_second.acc.astype(int).tolist())
    definition = dict(schema='behavior-threshold-v1', alpha=alpha, alternative='second>first',
        condition='dual', tasks='pooled_trials', correction='BH across all 6 bin centers',
        candidate_centers=CENTERS.tolist(), selection_axis='Task1 abs1 for every EEG lock',
        selection='minimum positive mean difference among significant centers before first nonpositive difference',
        threshold_center=threshold, status='ready' if threshold is not None else 'no_threshold',
        boundaries='hard: 0 <= abs1 < threshold; easy: abs1 >= threshold',
        test_results=summary.to_dict('records'), reference_trials=references,
        inference='exploratory behavior-selected bins; no independent confirmatory selection sample')
    return summary, pd.DataFrame(subjects), by_subject, definition


def run(path, result_dir, figure_dir, alpha=.05):
    path, result_dir, figure_dir = Path(path), Path(result_dir), Path(figure_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    definition_path = result_dir/'definition.json'
    definition_path.write_text(json.dumps(dict(schema='behavior-threshold-v1', status='pending')), encoding='utf-8')
    for name in ('bin_tests.csv','paired_subject_accuracy.csv','subject_bin_counts.csv','difficulty_trial_counts.csv'):
        (result_dir/name).unlink(missing_ok=True)
    for suffix in ('png','pdf'):
        (figure_dir/('accuracy_pooled_bin_centers.'+suffix)).unlink(missing_ok=True)
    try:
        source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        summary, pairs, counts, rule = analyze(read_table(path), alpha)
        if hashlib.sha256(path.read_bytes()).hexdigest() != source_hash:
            raise ValueError('Behavior input changed while reading')
        rule.update(source_path=str(path.resolve()), source_sha256=source_hash)
    except BaseException as error:
        definition_path.write_text(json.dumps(dict(schema='behavior-threshold-v1',status='error',reason=repr(error))), encoding='utf-8')
        raise
    summary.to_csv(result_dir/'bin_tests.csv', index=False)
    pairs.to_csv(result_dir/'paired_subject_accuracy.csv', index=False)
    counts.to_csv(result_dir/'subject_bin_counts.csv', index=False)
    difficulty_counts = []
    for subject, sessions in rule['reference_trials'].items():
        values = np.concatenate([reference['abs1'] for reference in sessions.values()])
        threshold = rule['threshold_center']
        difficulty_counts.append(dict(subject=subject, n_trials=len(values), threshold=threshold,
            hard=int(np.count_nonzero(values < threshold)) if threshold is not None else None,
            easy=int(np.count_nonzero(values >= threshold)) if threshold is not None else None))
    pd.DataFrame(difficulty_counts).to_csv(result_dir/'difficulty_trial_counts.csv', index=False)
    (result_dir/'definition.json').write_text(json.dumps(rule, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, color, style, mean, sem in [('1st', '.6', '-', 'mean_first', 'sem_first'),
                                         ('2nd', 'black', '--', 'mean_second', 'sem_second')]:
        ax.errorbar(summary.center, summary[mean], yerr=summary[sem], color=color,
                    linestyle=style, marker='o', capsize=3, label=label)
    for row in summary.loc[summary.significant & (summary.difference > 0)].itertuples():
        ax.text(row.center, 1.015, '*', ha='center', color='black', fontsize=16)
    if rule['threshold_center'] is not None:
        ax.axvline(rule['threshold_center'], color='tab:blue', linestyle=':',
                   label=f"hard/easy threshold: {rule['threshold_center']:g}")
    ax.set(xlabel=r'Discriminability (units of $\sigma$; bin midpoint)', ylabel='p(correct)',
           xlim=(CENTERS[0]-.05, CENTERS[-1]+.05), ylim=(.45, 1.06), xticks=CENTERS,
           title='Dual decision | motion + orientation pooled')
    ax.grid(False)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    ax.legend(loc='best', bbox_to_anchor=(1.02, 0, .25, 1), borderaxespad=0.)
    fig.text(.5, .015, '* one-sided paired 2nd > 1st; BH-FDR across all six centers.\n'
             'Threshold: smallest significant positive accuracy difference before crossing (exploratory).', ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .09, 1, 1))
    for suffix in ('png', 'pdf'):
        fig.savefig(figure_dir/('accuracy_pooled_bin_centers.'+suffix), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(summary.to_string(index=False))
    print('[RULE]', result_dir/'definition.json')
    print('[THRESHOLD]', rule['threshold_center'], '; hard < threshold; easy >= threshold')
    return rule


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=default_data())
    p.add_argument('--results-dir', type=Path, default=ROOT/'results/behavior_defined_difficulty')
    p.add_argument('--figures-dir', type=Path, default=ROOT/'figures/behavior_defined_difficulty')
    p.add_argument('--alpha', type=float, default=.05)
    a = p.parse_args()
    if not 0 < a.alpha < 1:
        p.error('alpha must lie in (0,1)')
    run(a.data, a.results_dir, a.figures_dir, a.alpha)
