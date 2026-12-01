"""Descriptive channel summaries inside externally selected decoding windows.

Patterns describe sensor expression; fitted weights describe the classifier;
held-out channel-permutation delta AUC describes dependence of that fixed model.
The three quantities are not interchangeable. Windows selected from the same
group decoding result do not establish channel-wise statistical significance.
"""
from __future__ import annotations

import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd


METRICS = (
    'signed_pattern_mean', 'pattern_mean_abs', 'filter_mean',
    'standardized_filter_mean', 'standardized_filter_mean_abs',
    'baseline_auc', 'permuted_auc', 'delta_auc',
)
UNITS = {
    'signed_pattern_mean': 'sensor_units * decision_score',
    'pattern_mean_abs': 'sensor_units * decision_score',
    'filter_mean': 'decision_score / sensor_unit',
    'standardized_filter_mean': 'decision_score / standardized_sensor',
    'standardized_filter_mean_abs': 'decision_score / standardized_sensor',
    'baseline_auc': 'AUC', 'permuted_auc': 'AUC', 'delta_auc': 'AUC difference',
}
INTERPRETATION = (
    'All channel summaries are descriptive within externally selected time windows. '
    'SEM is computed across independent subjects after averaging each subject\'s '
    'cross-validation splits and fitted time samples. No channel-wise significance '
    'test is performed. Delta AUC = held-out baseline AUC minus AUC after shuffling '
    'one channel; negative values are retained. Correlated sensors can share '
    'information. Neither weights nor delta AUC are causal percentages. '
    'For w1, signed outputs consistently represent high confidence (abs1 >= w1). '
    'A legacy low-positive fit is deterministically reoriented only after exact '
    'source fold/time AUC reproduction; actual fit direction is recorded per subject. '
    'There is no arbitrary subject-to-subject sign alignment.'
)
_CONFIG_FIELDS = (
    'schema', 'schema_version', 'model', 'model_config', 'model_signature',
    'classifier', 'classifier_config', 'config_json', 'random_state', 'n_splits',
    'test_size', 'n_repeats', 'permutation_repeats', 'logreg_c', 'max_iter',
    'penalty', 'class_weight', 'solver', 'pattern_definition', 'preprocessing',
    'preprocessing_signature', 'category', 'condition', 'load_data', 'decode_type',
    'c_value', 'model_description', 'config_fingerprint', 'preprocessing_schema',
    'baseline_source', 'baseline', 'crop', 'resample_hz', 'decode_method',
    'filter_definition', 'permutation_unit',
    'confidence_orientation_schema', 'output_confidence_polarity', 'output_positive_class_meaning',
)


def _plain(value):
    if isinstance(value, np.ndarray):
        return _plain(value.item()) if value.ndim == 0 else [_plain(x) for x in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _config(bundle):
    return {key: _plain(bundle[key]) for key in _CONFIG_FIELDS if key in bundle}


def _canonical(value):
    return json.dumps(_plain(value), sort_keys=True, ensure_ascii=False, allow_nan=False)


def _subject(bundle):
    if 'subject' not in bundle or np.asarray(bundle['subject']).size != 1:
        raise ValueError('Every bundle must have one scalar subject identifier')
    subject = str(np.asarray(bundle['subject']).reshape(-1)[0])
    if not subject or subject.strip() != subject:
        raise ValueError('Invalid subject identifier')
    return subject


def _validate_bundle(bundle):
    subject = _subject(bundle)
    confidence_provenance = None
    target = str(np.asarray(bundle.get('decode_type', '')).item())
    condition = str(np.asarray(bundle.get('condition', '')).item())
    if target == 'w1' or '_w1_' in condition:
        from channel_attribution import validate_confidence_output
        confidence_provenance = dict(validate_confidence_output(bundle), subject=subject)
        for key in ('fit_labels_sha256', 'labels_sha256', 'original_score_sha256', 'original_score_path'):
            if key in bundle:
                confidence_provenance[key] = _plain(bundle[key])
    times = np.asarray(bundle['times'], dtype=float)
    channels = np.asarray(bundle['ch_names'], dtype=str)
    classes = np.asarray(bundle['classes'])
    if times.ndim != 1 or not times.size or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError(subject + ': times must be finite and strictly increasing')
    if (channels.ndim != 1 or not channels.size or len(set(channels)) != channels.size
            or any(not item.strip() for item in channels)):
        raise ValueError(subject + ': channel names must be nonempty and unique')
    if classes.ndim != 1 or classes.size != 2 or len(set(classes.tolist())) != 2:
        raise ValueError(subject + ': exactly two ordered classes are required')
    if np.issubdtype(classes.dtype, np.number) and not np.isfinite(classes).all():
        raise ValueError(subject + ': classes must be finite')
    shape = (channels.size, times.size)
    arrays = {}
    for key in ('patterns', 'filters', 'standardized_filters'):
        array = np.asarray(bundle[key], dtype=float)
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(subject + ': invalid ' + key + ' shape or nonfinite values')
        arrays[key] = array
    baseline = np.asarray(bundle['baseline_auc'], dtype=float)
    if baseline.ndim != 2 or baseline.shape[0] < 1 or baseline.shape[1] != times.size:
        raise ValueError(subject + ': baseline_auc must have shape (splits, times)')
    if not np.isfinite(baseline).all() or np.any((baseline < 0) | (baseline > 1)):
        raise ValueError(subject + ': invalid baseline AUC values')
    score_shape = (baseline.shape[0], channels.size, times.size)
    for key in ('permuted_auc', 'delta_auc'):
        array = np.asarray(bundle[key], dtype=float)
        if array.shape != score_shape or not np.isfinite(array).all():
            raise ValueError(subject + ': invalid ' + key + ' shape or values')
        arrays[key] = array
    if np.any((arrays['permuted_auc'] < 0) | (arrays['permuted_auc'] > 1)):
        raise ValueError(subject + ': invalid permuted AUC values')
    if not np.allclose(arrays['delta_auc'], baseline[:, None, :] - arrays['permuted_auc'],
                       rtol=1e-9, atol=1e-12):
        raise ValueError(subject + ': delta_auc does not equal baseline minus permuted AUC')
    arrays['baseline_auc'] = baseline
    convergence_count = np.nan
    if 'convergence_warning_count' in bundle:
        candidate = np.asarray(bundle['convergence_warning_count'])
        if candidate.size != 1 or candidate.dtype.kind not in 'iuf':
            raise ValueError(subject + ': convergence warning count must be a nonnegative integer')
        convergence_count = float(candidate.reshape(-1)[0])
        if (not np.isfinite(convergence_count) or convergence_count < 0
                or convergence_count != int(convergence_count)):
            raise ValueError(subject + ': convergence warning count must be a nonnegative integer')
    return dict(subject=subject, times=times, ch_names=channels, classes=classes,
                arrays=arrays, config=_config(bundle), source=bundle,
                confidence_provenance=confidence_provenance,
                convergence_warning_count=convergence_count)


def summarize_channel_attribution(bundles, intervals, *, expected_subjects=None):
    """Average time/splits within subjects, then compute subject-level mean/SEM.

    All available fitted samples inside each inclusive window are used. Absolute
    patterns/weights are formed before temporal averaging so cancellation of
    signs cannot masquerade as small expression. A supplied expected cohort is
    exact; subjects are never silently dropped or replaced.
    """
    validated = [_validate_bundle(bundle) for bundle in bundles]
    if not validated:
        raise ValueError('No channel-attribution subjects supplied')
    found = [item['subject'] for item in validated]
    if len(set(found)) != len(found):
        raise ValueError('duplicate subject in channel-attribution cohort')
    if expected_subjects is not None:
        expected = [str(value) for value in expected_subjects]
        if not expected or len(set(expected)) != len(expected) or set(expected) != set(found):
            raise ValueError('Channel-attribution cohort differs from the expected group cohort')
        by_subject = dict(zip(found, validated))
        validated = [by_subject[subject] for subject in expected]
    first = validated[0]
    for item in validated[1:]:
        for key in ('times', 'ch_names', 'classes'):
            if not np.array_equal(item[key], first[key]):
                raise ValueError(item['subject'] + ': inconsistent ' + key + ' order or values')
        if _canonical(item['config']) != _canonical(first['config']):
            raise ValueError(item['subject'] + ': inconsistent model/preprocessing configuration')
        if item['arrays']['baseline_auc'].shape != first['arrays']['baseline_auc'].shape:
            raise ValueError(item['subject'] + ': inconsistent CV split count')
    interval_list = []
    masks = []
    for interval in intervals:
        entry = {key: _plain(interval[key]) for key in ('cluster_index', 'cluster_p', 'tmin', 'tmax')}
        tmin, tmax, p_value = float(entry['tmin']), float(entry['tmax']), float(entry['cluster_p'])
        index = entry['cluster_index']
        if (not np.isfinite([tmin, tmax, p_value]).all() or tmin > tmax
                or p_value < 0 or p_value > 1 or int(index) != index or int(index) < 0):
            raise ValueError('Invalid channel-summary time interval or cluster metadata')
        if any(old['cluster_index'] == int(index) for old in interval_list):
            raise ValueError('Duplicate cluster_index in requested intervals')
        mask = (first['times'] >= tmin - 1e-10) & (first['times'] <= tmax + 1e-10)
        if not np.any(mask):
            raise ValueError('No fitted samples inside cluster ' + str(index))
        entry.update(cluster_index=int(index), cluster_p=p_value, tmin=tmin, tmax=tmax,
                     n_timepoints=int(mask.sum()))
        interval_list.append(entry)
        masks.append(mask)
    if not interval_list:
        raise ValueError('No time intervals supplied for channel attribution')
    n_subjects, n_channels = len(validated), len(first['ch_names'])
    convergence_counts = np.asarray([item['convergence_warning_count'] for item in validated])
    convergence_available = np.isfinite(convergence_counts)
    convergence_summary = dict(
        convergence_warning_count_total=float(convergence_counts.sum()) if convergence_available.all() else np.nan,
        n_subjects_with_convergence_metadata=int(convergence_available.sum()),
        n_subjects_with_convergence_warnings=int(np.sum(convergence_counts > 0)),
    )
    summaries = np.empty((len(interval_list), n_subjects, n_channels, len(METRICS)))
    subject_rows = []
    group_rows = []
    for wi, (interval, mask) in enumerate(zip(interval_list, masks)):
        for si, item in enumerate(validated):
            arrays = item['arrays']
            values = (
                arrays['patterns'][:, mask].mean(axis=1),
                np.abs(arrays['patterns'][:, mask]).mean(axis=1),
                arrays['filters'][:, mask].mean(axis=1),
                arrays['standardized_filters'][:, mask].mean(axis=1),
                np.abs(arrays['standardized_filters'][:, mask]).mean(axis=1),
                np.repeat(arrays['baseline_auc'][:, mask].mean(), n_channels),
                arrays['permuted_auc'][:, :, mask].mean(axis=(0, 2)),
                arrays['delta_auc'][:, :, mask].mean(axis=(0, 2)),
            )
            summaries[wi, si] = np.column_stack(values)
            for ci, channel in enumerate(first['ch_names']):
                row = dict(interval, subject=item['subject'], channel=str(channel),
                           convergence_warning_count=item['convergence_warning_count'],
                           convergence_metadata_available=bool(np.isfinite(item['convergence_warning_count'])))
                row.update(zip(METRICS, summaries[wi, si, ci].tolist()))
                subject_rows.append(row)
        means = summaries[wi].mean(axis=0)
        sems = (summaries[wi].std(axis=0, ddof=1) / np.sqrt(n_subjects)
                if n_subjects > 1 else np.full_like(means, np.nan))
        for ci, channel in enumerate(first['ch_names']):
            row = dict(interval, channel=str(channel), n_subjects=n_subjects)
            row.update(convergence_summary)
            for mi, metric in enumerate(METRICS):
                row[metric + '_mean'] = float(means[ci, mi])
                row[metric + '_sem'] = float(sems[ci, mi])
            group_rows.append(row)
    subject_frame = pd.DataFrame(subject_rows)
    group_frame = pd.DataFrame(group_rows)
    for metric in ('pattern_mean_abs', 'delta_auc'):
        group_frame['rank_' + metric] = group_frame.groupby('cluster_index')[metric + '_mean'].rank(
            ascending=False, method='min').astype(int)
    positions = []
    for item in validated:
        position = item['source'].get('ch_pos')
        if position is not None:
            position = np.asarray(position, dtype=float)
            if position.shape == (n_channels, 3) and np.isfinite(position).all():
                positions.append(position)
    return dict(subject_summary=subject_frame, group_summary=group_frame,
                subject_metrics=summaries, metric_names=np.asarray(METRICS),
                subjects=np.asarray([item['subject'] for item in validated]),
                ch_names=first['ch_names'], times=first['times'], classes=first['classes'],
                intervals=interval_list, time_masks=np.asarray(masks), config=first['config'],
                ch_pos=np.mean(positions, axis=0) if len(positions) == n_subjects else None,
                subject_convergence_warning_counts=convergence_counts,
                confidence_provenance=[item['confidence_provenance'] for item in validated if item['confidence_provenance'] is not None],
                interpretation=INTERPRETATION, units=dict(UNITS))


def _topomap_positions(result, montage):
    import mne
    channels = result['ch_names'].tolist()
    positions = result.get('ch_pos')
    if positions is None or not np.any(np.asarray(positions) != 0):
        standard = mne.channels.make_standard_montage(montage)
        mapping = standard.get_positions()['ch_pos']
        missing = [channel for channel in channels if channel not in mapping]
        if missing:
            raise ValueError('No montage positions for channels: ' + ', '.join(missing))
        positions = np.asarray([mapping[channel] for channel in channels])
    positions = np.asarray(positions, dtype=float)
    if len(positions) < 4 or np.unique(positions, axis=0).shape[0] < 4:
        raise ValueError('At least four distinct channel positions are required for a topomap')
    info = mne.create_info(channels, 100., 'eeg')
    info.set_montage(mne.channels.make_dig_montage(
        ch_pos=dict(zip(channels, positions)), coord_frame='head'))
    return info


def _plot_cluster(result, rows, figure_dir, category, condition, montage):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import mne

    interval = rows.iloc[0]
    identifier = 'cluster_{:02d}_{:.3f}_{:.3f}s'.format(
        int(interval['cluster_index']), interval['tmin'], interval['tmax'])
    heading = '{} | {} | n={} subjects\n{:.3f} to {:.3f} s; window p={:.4g}; descriptive channels'.format(
        condition, category, int(interval['n_subjects']), interval['tmin'], interval['tmax'],
        interval['cluster_p'])
    counts = result['subject_convergence_warning_counts']
    if np.any(counts > 0):
        heading += '\nMODEL CONVERGENCE WARNINGS: {} recorded; inspect notes'.format(int(np.nansum(counts)))
    if not np.isfinite(counts).all():
        heading += '\nConvergence metadata unavailable for {} subject(s); inspect notes'.format(
            int(np.sum(~np.isfinite(counts))))
    metrics = [
        ('signed_pattern_mean', 'Signed pattern\n(sensor units x decision score)', 'RdBu_r', True),
        ('pattern_mean_abs', 'Mean absolute pattern\n(sensor units x decision score)', 'viridis', False),
        ('standardized_filter_mean', 'Signed standardized weight\n(score / standardized sensor)', 'RdBu_r', True),
        ('delta_auc', 'Held-out channel permutation\nDelta AUC = baseline - shuffled', 'RdBu_r', True),
    ]
    diagnostic = ''
    try:
        info = _topomap_positions(result, montage)
    except (ValueError, KeyError, RuntimeError) as error:
        info = None
        diagnostic = str(error)
        warnings.warn('Topomap unavailable; saved channel bars instead: ' + diagnostic, RuntimeWarning)
    figure, axes = plt.subplots(2, 2, figsize=(13, 10))
    for axis, (metric, label, cmap, symmetric) in zip(axes.flat, metrics):
        values = rows[metric + '_mean'].to_numpy()
        errors = rows[metric + '_sem'].to_numpy()
        if info is not None:
            try:
                maximum = max(float(np.max(np.abs(values))), np.finfo(float).eps)
                image, _ = mne.viz.plot_topomap(values, info, axes=axis, show=False,
                                               cmap=cmap, vlim=(-maximum, maximum) if symmetric else (0., maximum),
                                               contours=0, sensors=True)
                figure.colorbar(image, ax=axis, shrink=.7)
            except (ValueError, RuntimeError, ArithmeticError) as error:
                axis.clear()
                diagnostic = str(error)
                info = None
        if info is None:
            axis.bar(np.arange(len(values)), values, yerr=errors, color='#426c91', capsize=2)
            axis.set_xticks(np.arange(len(values)))
            axis.set_xticklabels(rows['channel'], rotation=90, fontsize=7)
            axis.axhline(0., color='black', linewidth=.6)
        axis.set_title(label)
    figure.suptitle(heading, fontsize=11)
    if diagnostic:
        figure.text(.01, .005, 'Channel bars used where topomap coordinates were unavailable: ' + diagnostic,
                    fontsize=7, wrap=True)
    title_bottom = max(.78, .96 - .025 * len(heading.splitlines()))
    figure.tight_layout(rect=(0., .03, 1., title_bottom))
    topomap_path = figure_dir / '{}_{}_channel_maps_{}.png'.format(condition, identifier, category)
    figure.savefig(str(topomap_path), dpi=160)
    plt.close(figure)
    # The full channel ranking is shown. Negative dependence values are retained.
    figure, axes = plt.subplots(1, 2, figsize=(13, max(5., len(rows) * .19)))
    for axis, metric, title in zip(axes, ('pattern_mean_abs', 'delta_auc'),
                                   ('Mean absolute pattern', 'Held-out channel dependence (delta AUC)')):
        ordered = rows.sort_values(metric + '_mean', ascending=True, kind='mergesort')
        values = ordered[metric + '_mean'].to_numpy()
        axis.barh(np.arange(len(ordered)), values,
                  xerr=ordered[metric + '_sem'].to_numpy(),
                  color=np.where(values < 0, '#b85a4e', '#426c91'), capsize=2)
        axis.set_yticks(np.arange(len(ordered)))
        axis.set_yticklabels(ordered['channel'], fontsize=8)
        axis.axvline(0., color='black', linewidth=.6)
        axis.set_title(title + '\nmean +/- SEM across subjects')
        axis.set_xlabel(UNITS[metric])
    figure.suptitle(heading, fontsize=11)
    figure.tight_layout(rect=(0., 0., 1., title_bottom))
    ranking_path = figure_dir / '{}_{}_channel_ranking_{}.png'.format(condition, identifier, category)
    figure.savefig(str(ranking_path), dpi=160)
    plt.close(figure)
    return [str(topomap_path), str(ranking_path)]


def write_group_outputs(result, result_dir, figure_dir, *, category, condition, montage='standard_1020'):
    """Write tables, summary arrays, descriptive maps and subject-level SEM bars."""
    result_dir, figure_dir = Path(result_dir), Path(figure_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    subject_path = result_dir / ('subject_channel_summary_' + category + '.csv')
    group_path = result_dir / ('group_channel_summary_' + category + '.csv')
    archive_path = result_dir / ('group_channel_attribution_' + category + '.npz')
    note_path = result_dir / ('channel_attribution_notes_' + category + '.txt')
    result['subject_summary'].to_csv(str(subject_path), index=False, encoding='utf-8-sig')
    result['group_summary'].to_csv(str(group_path), index=False, encoding='utf-8-sig')
    groups = result['group_summary']
    n_windows, n_subjects, n_channels, _ = result['subject_metrics'].shape
    means = np.stack([groups[metric + '_mean'].to_numpy().reshape(n_windows, n_channels)
                      for metric in METRICS], axis=-1)
    sems = np.stack([groups[metric + '_sem'].to_numpy().reshape(n_windows, n_channels)
                     for metric in METRICS], axis=-1)
    np.savez_compressed(str(archive_path), schema='channel-attribution-group-v1',
                        condition=condition, category=category, subjects=result['subjects'],
                        ch_names=result['ch_names'], times=result['times'], classes=result['classes'],
                        cluster_indices=np.asarray([item['cluster_index'] for item in result['intervals']]),
                        cluster_p=np.asarray([item['cluster_p'] for item in result['intervals']]),
                        tmin=np.asarray([item['tmin'] for item in result['intervals']]),
                        tmax=np.asarray([item['tmax'] for item in result['intervals']]),
                        time_masks=result['time_masks'], subject_metrics=result['subject_metrics'],
                        metric_names=np.asarray(METRICS), group_mean=means, group_sem=sems,
                        n_subjects=n_subjects, config_json=_canonical(result['config']),
                        confidence_provenance_json=_canonical(result['confidence_provenance']),
                        units_json=_canonical(UNITS), interpretation=INTERPRETATION,
                        subject_convergence_warning_counts=result['subject_convergence_warning_counts'],
                        ch_pos=np.asarray(result['ch_pos']) if result['ch_pos'] is not None else np.empty((0, 3)))
    with note_path.open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(INTERPRETATION + '\n\nMetric units:\n')
        stream.write('\n'.join('{}: {}'.format(metric, UNITS[metric]) for metric in METRICS))
        stream.write('\n\nSaved model configuration:\n' + _canonical(result['config']) + '\n')
        if result['confidence_provenance']:
            stream.write('\nConfidence fit/output orientation by subject:\n' + _canonical(result['confidence_provenance']) + '\n')
        stream.write('\nModel convergence warning counts (full-data and CV fits):\n')
        for subject, count in zip(result['subjects'], result['subject_convergence_warning_counts']):
            stream.write('{}: {}\n'.format(subject, str(int(count)) if np.isfinite(count) else 'metadata unavailable'))
        if np.any(result['subject_convergence_warning_counts'] > 0):
            stream.write('WARNING: Some fitted models did not converge. Interpret their weights, patterns '
                         'and dependence together with the original convergence diagnostics.\n')
        if not np.isfinite(result['subject_convergence_warning_counts']).all():
            stream.write('Missing convergence metadata is not evidence of zero warnings.\n')
    figures = []
    for interval in result['intervals']:
        rows = groups.loc[groups['cluster_index'] == interval['cluster_index']]
        figures.extend(_plot_cluster(result, rows, figure_dir, category, condition, montage))
    return dict(subject_csv=str(subject_path), group_csv=str(group_path),
                group_npz=str(archive_path), notes=str(note_path), figures=figures)
