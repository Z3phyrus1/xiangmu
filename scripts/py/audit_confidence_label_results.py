"""Read-only inventory of confidence-label provenance; never migrate results.

Run with the research environment's Python. Output goes to stdout by default;
--output writes only a new audit CSV and refuses to overwrite an existing file.
"""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np


def polarity(rule):
    """Recognize only documented threshold rules, without importing EEG code."""
    value = re.sub(r'\s+', '', str(rule)).lower()
    value = re.sub(r'\(w1=[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?\)$', '', value)
    for threshold in ('w1', 'sub2.w1', 'subject_w1', 'fit_parfirstvalidsubjectw1',
                      'fit_par[model=="sub2"].w1'):
        if value in (f'abs1>={threshold}', f'highconfidence=abs1>={threshold}',
                     f'high=1ifabs1>={threshold};low=0ifabs1<{threshold}'):
            return 'high_ge'
        if value in (f'abs1<{threshold}', f'highconfidence=abs1<{threshold}',
                     f'highconfidence={threshold}>abs1',
                     f'high=1ifabs1<{threshold};low=0ifabs1>={threshold}',
                     f'high=1if{threshold}>abs1;low=0if{threshold}<=abs1'):
            return 'legacy_low_lt'
    return 'unknown'


def inspect(path):
    row = dict(path=str(path), polarity='unknown', schema='', action='', reason='', metadata='')
    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        metadata = {}
        for key in ('confidence_rule', 'label_definition', 'label_confidence', 'label_rule',
                    'confidence_label_schema', 'subset_definition', 'family', 'target', 'decode_type'):
            if key in keys:
                item = np.asarray(data[key])
                if item.ndim != 0 or item.dtype.kind not in 'US':
                    raise ValueError('Invalid text scalar: ' + key)
                metadata[key] = item.item()
        for key in ('metadata_json', 'spec_json'):
            if key in keys:
                value = np.asarray(data[key])
                if value.ndim == 0 and value.dtype.kind in 'US':
                    nested = json.loads(value.item())
                    if isinstance(nested, dict):
                        for field in ('confidence_rule', 'label_definition', 'label_confidence',
                                      'family', 'target', 'subset_definition'):
                            if field not in metadata and isinstance(nested.get(field), str):
                                metadata[field] = nested[field]
        row['metadata'] = json.dumps(metadata, ensure_ascii=False, sort_keys=True)
        row['schema'] = metadata.get('confidence_label_schema', '')
        rules = [metadata[k] for k in ('confidence_rule', 'label_confidence') if k in metadata]
        rules += [metadata[k] for k in ('label_definition', 'label_rule') if k in metadata
                  and ('abs1' in metadata[k] and ('<' in metadata[k] or '>=' in metadata[k]))]
        values = {polarity(rule) for rule in rules}
        row['polarity'] = values.pop() if len(values) == 1 else 'conflicting' if values else 'unknown'
        name = str(path).lower()
        family = metadata.get('family', '')
        conditioned = (family == 'confidence_conditioned' or 'confidence_conditioned' in name
                       or 'erp_2x2' in name or metadata.get('subset_definition', '').startswith('abs1')
                       and metadata.get('target') in ('acc1', 'acc2'))
        signed_names = ('patterns', 'filters', 'standardized_filters', 'weights', 'coefficients',
                        'intercepts', 'coef', 'coef_', 'probability', 'probabilities', 'predict_proba')
        signed_fields = sorted(k for k in keys if any(k == field or k.endswith('_'+field)
                                                     for field in signed_names))
        signed = bool(signed_fields)
        metadata['signed_fields'] = signed_fields
        row['metadata'] = json.dumps(metadata, ensure_ascii=False, sort_keys=True)
        mixed = any('conf_to_acc' in k or 'acc_to_conf' in k for k in keys)
        pfi = any('importance' in k for k in keys)
        explicit_target = metadata.get('target', metadata.get('decode_type'))
        confidence = (bool(rules) or explicit_target in ('w1', 'confidence2') or
                      not explicit_target and 'confidence_distance' not in name and
                      any(cue in name for cue in ('w1', 'confidence', '_conf_')))
        if conditioned:
            row['action'] = ('retain_new_cells' if row['polarity'] == 'high_ge'
                             else 'verify_and_remap_high_low_or_rerun')
            row['reason'] = 'High/low trial groups and signed contrasts depend on the definition; regenerate group outputs.'
        elif not confidence:
            row['action'] = 'unaffected_or_not_confidence'
            row['reason'] = 'No abs1/w1 confidence target established; inspect legacy abs2/unknown targets separately.'
        elif row['polarity'] not in ('high_ge', 'legacy_low_lt'):
            row['action'] = 'inspect_provenance_before_reuse'
            row['reason'] = 'Missing, conflicting or unsupported label direction; filename alone is insufficient.'
        else:
            actions = ['retain_pure_roc_auc_with_original_provenance']
            if mixed:
                actions.append('correct_one_sided_flip_auc_and_rerun_directional_stats')
            if signed and row['polarity'] == 'legacy_low_lt':
                actions.append('verify_signed_direction_or_recompute_patterns')
            if pfi:
                actions.append('retain_roc_auc_pfi_only_if_both_labels_complemented')
            row['action'] = ';'.join(actions)
            row['reason'] = 'AUC invariance requires both train/test labels and scores to reverse, with unchanged trial selection.'
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Result directory to inspect recursively')
    parser.add_argument('--output', type=Path, help='New audit CSV; existing output is refused')
    args = parser.parse_args(argv)
    if not args.root.is_dir():
        parser.error('Missing result directory: ' + str(args.root))
    if args.output and args.output.suffix.lower() != '.csv':
        parser.error('--output must be a new .csv audit file')
    stream = args.output.open('x', encoding='utf-8-sig', newline='') if args.output else sys.stdout
    try:
        writer = csv.DictWriter(stream, fieldnames=('path', 'polarity', 'schema', 'action', 'reason', 'metadata'))
        writer.writeheader()
        for path in sorted(args.root.rglob('*.npz')):
            try:
                row = inspect(path)
            except Exception as error:
                row = dict(path=str(path), polarity='unknown', schema='', action='inspect_unreadable_archive',
                           reason=f'{type(error).__name__}: {error}', metadata='')
            writer.writerow(row)
    finally:
        if args.output:
            stream.close()


if __name__ == '__main__':
    main()
