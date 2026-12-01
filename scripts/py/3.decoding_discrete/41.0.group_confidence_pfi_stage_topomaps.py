"""Discrete-only three-stage PFI maps with subject-level PFI > 0 clusters."""
import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.transforms import Bbox, ScaledTranslation
import mne
import numpy as np
import pandas as pd
import utils
from scipy.stats import t

FOLDER = Path(__file__).resolve().parent
PROJECT_ROOT = FOLDER.parents[2]
CATEGORY = 'discrete'
GROUP_NAME = 'group_confidence_pfi_three_stage_discrete'
RESULT_DIR = PROJECT_ROOT / 'results' / GROUP_NAME
FIGURE_DIR = PROJECT_ROOT / 'figures' / GROUP_NAME
SCHEMA = 'confidence-pfi-three-stage-discrete-v1'
STATISTICS_SCHEMA = 'confidence-pfi-three-stage-within-v1'
_CORE = None
CONFIG = ('model_config_json','preprocessing_json','n_splits','n_repeats','test_size',
          'random_state','c_value','max_iter','feature_definition')


def core():
    global _CORE
    if _CORE is None:
        spec=importlib.util.spec_from_file_location('_stage_pfi_core',FOLDER/'40.0.single_subject_confidence_pfi_stages.py')
        _CORE=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_CORE)
    return _CORE



def _scalar(d,key):
    a=np.asarray(d[key])
    if a.ndim != 0:
        raise ValueError(key+': expected scalar')
    return a.item()



def _read(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}



def _snapshot(path):
    content=Path(path).read_bytes()
    with np.load(io.BytesIO(content),allow_pickle=False) as f:
        data={k:f[k] for k in f.files}
    return data,hashlib.sha256(content).hexdigest()



def load_subject(path, category, subject):
    path=Path(path)
    if category != CATEGORY:
        raise ValueError('This analysis requires discrete subject data')
    if path != core().subject_path(path.parent.parent,subject,category):
        raise ValueError('Wrong subject file/directory identity')
    d,digest=_snapshot(path)
    for k,v in dict(schema=core().SCHEMA,status='done',category=category,subject=subject,
                    train_lock='s1',test_lock='s2',target='w1',
                    windows_stop_exclusive=True).items():
        if _scalar(d,k) != v:
            raise ValueError('Incompatible '+k)
    original_rule = _scalar(d,'label_definition')
    polarity = utils.confidence_rule_polarity(original_rule)
    c=_scalar(d,'n_splits'); r=_scalar(d,'n_repeats')
    core()._options(c,r,_scalar(d,'n_jobs'),_scalar(d,'test_size'),
                    _scalar(d,'random_state'),_scalar(d,'c_value'),_scalar(d,'max_iter'))
    for k,wanted in [('source_times',core().SOURCE_TICKS/100.),('target_times',core().TARGET_TICKS/100.),
                     ('source_window',np.array([.15,.3])),('target_windows',core().WINDOWS)]:
        a=np.asarray(d[k],float)
        if a.shape != wanted.shape or not np.allclose(a,wanted,rtol=0,atol=1e-8):
            raise ValueError('Wrong '+k)
    names=np.asarray(d['ch_names'])
    positions=np.asarray(d['ch_pos'],float)
    if (names.ndim != 1 or len(names)<3 or names.dtype.kind not in 'US'
            or len(np.unique(names)) != len(names) or positions.shape != (len(names),3)
            or not np.isfinite(positions).all() or np.any(np.linalg.norm(positions,axis=1)==0)
            or len(np.unique(positions,axis=0)) != len(names)):
        raise ValueError('Invalid sensor names/positions')
    channels=len(names)
    cell=np.asarray(d['cell_importance'],float)
    raw=np.asarray(d['window_repeats'],float)
    maps=np.asarray(d['subject_importance'],float)
    baseline=np.asarray(d['baseline_auc'],float)
    for a,shape in [(cell,(c,15,30,channels)),(raw,(c,3,channels,r)),(maps,(3,channels)),(baseline,(c,15,30))]:
        if a.shape!=shape or not np.isfinite(a).all():
            raise ValueError('Invalid PFI/baseline array')
    if (np.any(np.abs(raw)>1+1e-8) or np.any(np.abs(cell)>1+1e-8)
            or np.any((baseline<0)|(baseline>1)) or not np.allclose(maps,raw.mean(axis=(0,3)),atol=1e-10)):
        raise ValueError('Invalid score or subject mean')
    for j in range(3):
        if not np.allclose(raw[:,j].mean(axis=-1),cell[:,:,j*10:(j+1)*10].mean(axis=(1,2)),atol=1e-10):
            raise ValueError('Cell and stage importance disagree')
    labels=np.asarray(d['labels']); keys=np.asarray(d['trial_keys'])
    if (labels.ndim!=1 or not np.isin(labels,[0,1]).all() or keys.shape!=labels.shape
            or keys.dtype.kind not in 'US' or len(np.unique(keys))!=len(keys)):
        raise ValueError('Invalid trial labels/identities')
    tr,te=np.asarray(d['train_indices']),np.asarray(d['test_indices'])
    if tr.ndim!=2 or te.ndim!=2 or tr.shape[0]!=c or te.shape[0]!=c or tr.dtype.kind not in 'iu' or te.dtype.kind not in 'iu':
        raise ValueError('Invalid CV indices')
    if te.shape[1] != int(np.ceil(float(_scalar(d,'test_size'))*len(labels))):
        raise ValueError('Wrong held-out count')
    for a,b in zip(tr,te):
        if (len(np.unique(a))!=len(a) or len(np.unique(b))!=len(b) or np.intersect1d(a,b).size
                or not np.array_equal(np.sort(np.r_[a,b]),np.arange(len(labels)))
                or np.unique(labels[a]).size!=2 or np.unique(labels[b]).size!=2):
            raise ValueError('Overlapping/incomplete/single-class CV partitions')
    cfg={k:_scalar(d,k) for k in CONFIG}
    expected=dict(C=cfg['c_value'],penalty='l1',solver='liblinear',class_weight='balanced',
                  max_iter=cfg['max_iter'],scaler='StandardScaler',seed=cfg['random_state'])
    if json.loads(cfg['model_config_json']) != expected or not isinstance(json.loads(cfg['preprocessing_json']),dict):
        raise ValueError('Invalid model/preprocessing identity')
    if cfg['feature_definition']!='channel at one S2 time; average delta AUC after cellwise PFI':
        raise ValueError('Mean-EEG PFI cannot be mixed with cellwise PFI')
    if re.fullmatch('[a-f0-9]{64}',str(_scalar(d,'input_sha256'))) is None:
        raise ValueError('Missing input fingerprint')
    stage_roc_auc=np.array([baseline[:,:,j*10:(j+1)*10].mean() for j in range(3)])
    return dict(subject=subject,category=category,maps=maps,stage_roc_auc=stage_roc_auc,
                names=names,positions=positions,config=cfg,
                path=str(path.resolve()),sha256=digest,
                label_definition=original_rule,confidence_polarity=polarity,
                positive_class='high' if polarity=='high_ge' else 'low')



def _one_sample_t(values):
    """Ordinary subject-level t; guard exactly zero variance without shrinking others."""
    values=np.asarray(values,float)
    variance=np.var(values,axis=0,ddof=1)
    denominator=np.sqrt(np.where(variance==0,np.finfo(float).eps,variance)/len(values))
    return values.mean(axis=0)/denominator



def within_maps(values,sensor_adjacency,*,n_permutations=10000,seed=12345,alpha=.05):
    """One-sample sign-flip clusters for PFI > 0, jointly over sensors x 3 stages."""
    a=np.asarray(values,float)
    if (a.ndim!=3 or len(a)<3 or a.shape[1]!=3 or a.shape[2]<1
            or not np.isfinite(a).all() or isinstance(n_permutations,bool)
            or not isinstance(n_permutations,(int,np.integer)) or n_permutations<2
            or not 0<alpha<1):
        raise ValueError('Need >=3 subjects, finite stage/channel maps and valid test settings')
    if sensor_adjacency.shape!=(a.shape[2],a.shape[2]):
        raise ValueError('Sensor adjacency does not match channel count')
    threshold=float(t.ppf(1-.05,len(a)-1))
    observed=_one_sample_t(a)
    clusters=[];p=np.array([]);h0=np.array([])
    if np.any(observed>threshold):
        observed,clusters,p,h0=mne.stats.permutation_cluster_1samp_test(a,
            stat_fun=_one_sample_t,threshold=threshold,tail=1,
            adjacency=mne.stats.combine_adjacency(3,sensor_adjacency),
            n_permutations=n_permutations,seed=seed,n_jobs=1,out_type='indices',verbose=False)
    masks=np.zeros((len(clusters),)+a.shape[1:],bool)
    for j,cluster in enumerate(clusters):
        masks[j][cluster]=True
    significant=np.any(masks[np.asarray(p)<alpha],axis=0) if len(clusters) else np.zeros(a.shape[1:],bool)
    return dict(t_obs=observed,cluster_masks=masks,cluster_p_values=np.asarray(p),H0=np.asarray(h0),
        significant_mask=significant,threshold=threshold,alpha=alpha,
        n_permutations=n_permutations,seed=seed,tail=1,null_value=0.,cluster_forming_alpha=.05)



def _stage_roc_auc_statistics(values,n_subjects):
    values=np.asarray(values,float)
    if (values.shape!=(n_subjects,3) or n_subjects<2 or not np.isfinite(values).all()
            or np.any((values<0)|(values>1))):
        raise ValueError('Need one finite three-stage baseline ROC_AUC per subject')
    return values.mean(axis=0),values.std(axis=0,ddof=1)



def _position_sensor_labels(fig,axes):
    """Keep small channel labels away from each other and significant circles."""
    renderer=fig.canvas.get_renderer()
    offsets=[(4,4),(-4,4),(4,-4),(-4,-4),(4,12),(-4,12),
             (12,4),(-12,4),(4,-12),(-4,-12),(12,12),(-12,12),
             (20,4),(-20,4),(4,20),(-4,20),(4,-20),(-4,-20)]
    for ax in np.asarray(axes).ravel():
        occupied=[]
        for line in ax.lines:
            if line.get_marker()=='o':
                radius=(line.get_markersize()/2+1)*fig.dpi/72
                for x,y in line.get_transform().transform(line.get_xydata()):
                    occupied.append(Bbox.from_extents(x-radius,y-radius,x+radius,y+radius))
        for text in sorted(list(ax.texts),key=lambda item:item.get_position()[0]):
            if not text.get_text():
                continue
            transform=text.get_transform()
            for dx,dy in offsets:
                text.set_ha('left' if dx>0 else 'right')
                text.set_va('bottom' if dy>0 else 'top')
                text.set_transform(transform+ScaledTranslation(dx/72,dy/72,fig.dpi_scale_trans))
                box=text.get_window_extent(renderer).padded(fig.dpi/72)
                if (ax.bbox.contains(box.x0,box.y0) and ax.bbox.contains(box.x1,box.y1)
                        and not any(box.overlaps(other) for other in occupied)):
                    occupied.append(box)
                    if abs(dx)>8 or abs(dy)>8:
                        ax.annotate('',xy=text.get_position(),xytext=(dx,dy),textcoords='offset points',
                            arrowprops=dict(arrowstyle='-',color='.4',linewidth=.5))
                    break
            else:
                # The white circle remains; every channel is also listed in the CSV.
                text.set_visible(False)



def read_manifest(path,category='discrete'):
    d=json.loads(Path(path).read_text(encoding='utf-8'))
    if d.get('schema')!='pfi-stage-jobs-v1' or d.get('category')!=category:
        raise ValueError('Wrong cohort manifest schema/category')
    names=d.get('subjects')
    if (not isinstance(names,list) or not names or len(set(names))!=len(names)
            or any(not isinstance(s,str) or re.fullmatch(r'sub\d+',s) is None for s in names)):
        raise ValueError('Invalid declared cohort')
    core()._options(**d['settings'])
    return d


def topomap_figure(maps, names, info, mask, *, stage_roc_auc):
    """Show one discrete map per stage with white rings for the within-group test."""
    maps = np.asarray(maps, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if maps.ndim != 3 or maps.shape[1:] != (3, len(names)) or mask.shape != maps.shape[1:]:
        raise ValueError('Expected subject × three-stage × channel maps and a matching mask')
    mean_auc, sd_auc = _stage_roc_auc_statistics(stage_roc_auc, len(maps))
    mean = maps.mean(axis=0)
    limit = max(float(np.max(np.abs(mean))), 1e-6)
    normal = TwoSlopeNorm(vmin=-limit, vcenter=0., vmax=limit)
    figure, axes = plt.subplots(3, 1, figsize=(5, 11))
    for stage, axis in enumerate(axes):
        selected = mask[stage]
        image, _ = mne.viz.plot_topomap(mean[stage], info, axes=axis, show=False,
            cmap='RdBu_r', cnorm=normal, contours=5, mask=selected,
            names=[str(name) if value else '' for name, value in zip(names, selected)],
            mask_params=dict(marker='o', markerfacecolor='white', markeredgecolor='black',
                             markeredgewidth=1, markersize=6, linestyle='None'))
        for text in axis.texts:
            text.set_fontsize(8)
            text.set_bbox(dict(facecolor='white', edgecolor='none', alpha=.7, pad=.1))
        axis.set_title('discrete | S2 %d–%d ms\nROC AUC = %.3f ± %.3f' %
            (100 * stage, 100 * (stage + 1), mean_auc[stage], sd_auc[stage]), fontsize=11, pad=10)
    figure.suptitle('S1 training 150–300 ms → held-out S2 | Task1 confidence', fontsize=12, y=.98)
    figure.subplots_adjust(top=.9, bottom=.18, left=.12, right=.88, hspace=.44)
    bar_axis = figure.add_axes([.2, .11, .6, .014])
    bar = figure.colorbar(image, cax=bar_axis, orientation='horizontal', ticks=[-limit, 0., limit])
    bar.set_label('ΔROC AUC')
    figure.text(.5, .025,
        'ROC AUC shows mean ± sample SD across subjects.\n'
        'White circles show members of PFI > 0 spatial × 3-stage clusters.\n'
        'Exploratory windows; cluster membership is not a separate electrode test.',
        ha='center', va='bottom', fontsize=8, linespacing=1.3)
    figure.canvas.draw()
    _position_sensor_labels(figure, axes)
    return figure


def save_cluster_tables(result, out):
    out = Path(out)
    rows = []
    for stage, channel in np.ndindex(result['significant_mask'].shape):
        probability = min((float(p) for mask, p in zip(result['cluster_masks'], result['cluster_p_values'])
                           if mask[stage, channel]), default=1.)
        rows.append(dict(stage=stage, start_s=stage / 10, end_s=(stage + 1) / 10,
            channel=result['ch_names'][channel], delta_auc=result['mean_maps'][stage, channel],
            t_obs=result['t_obs'][stage, channel], cluster_p=probability,
            significant_cluster_member=result['significant_mask'][stage, channel]))
    pd.DataFrame(rows).to_csv(out / 'sensor_stage_statistics.csv', index=False)
    rows = [dict(category=CATEGORY, cluster=index, p=float(probability),
                 n_cells=int(result['cluster_masks'][index].sum()), significant=bool(probability < result['alpha']),
                 tail=1, threshold=result['threshold'], alpha=result['alpha'])
            for index, probability in enumerate(result['cluster_p_values'])]
    pd.DataFrame(rows, columns=['category', 'cluster', 'p', 'n_cells', 'significant', 'tail', 'threshold', 'alpha']).to_csv(
        out / 'within_clusters.csv', index=False)


def _selected_subjects(root, subjects):
    if isinstance(subjects, dict):
        subjects = subjects.get(CATEGORY)
    selected = (list(subjects) if subjects is not None else
                sorted([p.name for p in root.iterdir() if p.is_dir() and re.fullmatch(r'sub\d+', p.name)],
                       key=lambda name: int(name[3:])))
    if (not selected or len(set(selected)) != len(selected)
            or any(re.fullmatch(r'sub\d+', name) is None for name in selected)):
        raise ValueError('Need unique discrete subject names')
    return selected


def _skipped_subject(path, subject):
    archive = _read(path)
    if _scalar(archive, 'status') != 'skipped':
        return None
    for key, value in dict(schema=core().SCHEMA, category=CATEGORY, subject=subject).items():
        if _scalar(archive, key) != value:
            raise ValueError('Invalid skipped subject identity')
    labels, keys = np.asarray(archive.get('labels', [])), np.asarray(archive.get('trial_keys', []))
    if labels.ndim != 1 or labels.shape != keys.shape or not np.isin(labels, [0, 1]).all():
        raise ValueError('Invalid skipped trial provenance')
    if len(labels) >= 4 and np.unique(labels).size == 2:
        from sklearn.model_selection import StratifiedShuffleSplit
        try:
            pairs = list(StratifiedShuffleSplit(n_splits=int(_scalar(archive, 'n_splits')),
                test_size=float(_scalar(archive, 'test_size')), random_state=int(_scalar(archive, 'random_state'))
                ).split(np.arange(len(labels)), labels))
            bad = any(np.unique(labels[tr]).size != 2 or np.unique(labels[te]).size != 2 for tr, te in pairs)
        except ValueError:
            bad = True
        if not bad:
            raise ValueError('Unjustified skipped subject')
    return str(archive.get('reason', ''))


def _run_group(discrete_root, result_dir=RESULT_DIR, figure_dir=FIGURE_DIR, *, n_permutations=10000,
               alpha=.05, seed=12345, subjects=None, expected_settings=None):
    root, out, figures = Path(discrete_root), Path(result_dir), Path(figure_dir)
    out.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    state = dict(schema=SCHEMA, statistics_schema=STATISTICS_SCHEMA, category=CATEGORY, status='pending')
    core().atomic_json(out / 'status.json', state)
    owned = [out / name for name in ('group.npz', 'subjects.csv', 'sensor_stage_statistics.csv',
             'within_clusters.csv', 'stage_roc_auc_summary.csv', 'subject_stage_roc_auc.csv')]
    owned += [figures / ('confidence_pfi_stages_discrete.' + suffix) for suffix in ('png', 'pdf')]
    for path in owned:
        path.unlink(missing_ok=True)
    rows, items, reference = [], [], None
    try:
        for subject in _selected_subjects(root, subjects):
            path = core().subject_path(root, subject, CATEGORY)
            try:
                skipped = _skipped_subject(path, subject)
                if skipped is not None:
                    rows.append(dict(category=CATEGORY, subject=subject, status='skipped', reason=skipped, file=str(path)))
                    continue
                item = load_subject(path, CATEGORY, subject)
                settings = expected_settings.get(CATEGORY, expected_settings) if expected_settings is not None else None
                if settings is not None and any(item['config'].get(k) != value for k, value in settings.items() if k != 'n_jobs'):
                    raise ValueError('Result parameters differ from the cohort manifest')
                if reference is None:
                    reference = item
                elif (item['config'] != reference['config'] or not np.array_equal(item['names'], reference['names'])
                      or not np.allclose(item['positions'], reference['positions'], atol=1e-6, rtol=0)):
                    raise ValueError('Mixed model, preprocessing or channel configuration')
                items.append(item)
                rows.append(dict(category=CATEGORY, subject=subject, status='included', reason='', file=str(path)))
            except Exception as error:
                rows.append(dict(category=CATEGORY, subject=subject, status='error', reason=str(error), file=str(path)))
        pd.DataFrame(rows).to_csv(out / 'subjects.csv', index=False)
        if any(row['status'] == 'error' for row in rows):
            raise ValueError('Missing, failed or incompatible discrete subjects; see subjects.csv')
        if len(items) < 3:
            raise ValueError('Need at least 3 valid discrete subjects')
        names = reference['names']
        info = mne.create_info(names.tolist(), 100., 'eeg')
        info.set_montage(mne.channels.make_dig_montage(ch_pos=dict(zip(names, reference['positions'])), coord_frame='head'))
        adjacency, ordered = mne.channels.find_ch_adjacency(info, 'eeg')
        order = [ordered.index(name) for name in names]
        adjacency = adjacency.tocsr()[order][:, order]
        maps = np.stack([item['maps'] for item in items])
        auc = np.stack([item['stage_roc_auc'] for item in items])
        auc_mean, auc_sd = _stage_roc_auc_statistics(auc, len(items))
        result = within_maps(maps, adjacency, n_permutations=n_permutations, alpha=alpha, seed=seed)
        result.update(schema=SCHEMA, statistics_schema=STATISTICS_SCHEMA, status='done', category=CATEGORY,
            maps=maps, mean_maps=maps.mean(axis=0), subjects=np.asarray([item['subject'] for item in items]),
            stage_roc_auc=auc, stage_roc_auc_mean=auc_mean, stage_roc_auc_sd=auc_sd,
            ch_names=names, ch_pos=reference['positions'], source_window=np.array([.15, .3]),
            target_windows=core().WINDOWS, config_json=core().json_text(reference['config']),
            sources_json=core().json_text([{key: item[key] for key in ('subject', 'category', 'path', 'sha256',
                                         'label_definition', 'confidence_polarity', 'positive_class')} for item in items]),
            statistical_unit='subject', correction_scope='joint spatial x three stages',
            inference='PFI > 0; one-sided subject-level sign-flip clusters')
        save_cluster_tables(result, out)
        pd.DataFrame([dict(category=CATEGORY, stage=stage, start_s=stage / 10, end_s=(stage + 1) / 10,
                          n=len(items), roc_auc_mean=auc_mean[stage], roc_auc_sd=auc_sd[stage])
                      for stage in range(3)]).to_csv(out / 'stage_roc_auc_summary.csv', index=False)
        pd.DataFrame([dict(category=CATEGORY, subject=item['subject'], stage=stage, start_s=stage / 10,
                          end_s=(stage + 1) / 10, roc_auc=item['stage_roc_auc'][stage])
                      for item in items for stage in range(3)]).to_csv(out / 'subject_stage_roc_auc.csv', index=False)
        figure = topomap_figure(maps, names, info, result['significant_mask'], stage_roc_auc=auc)
        try:
            for suffix in ('png', 'pdf'):
                figure.savefig(figures / ('confidence_pfi_stages_discrete.' + suffix), dpi=250)
        finally:
            plt.close(figure)
        if any(hashlib.sha256(Path(item['path']).read_bytes()).hexdigest() != item['sha256'] for item in items):
            raise ValueError('Subject input changed during group analysis')
        core().atomic_save(out / 'group.npz', result)
        state.update(status='done', n_subjects=len(items))
        core().atomic_json(out / 'status.json', state)
        return result
    except BaseException as error:
        for path in owned:
            if path.name != 'subjects.csv':
                path.unlink(missing_ok=True)
        state.update(status='error', reason=type(error).__name__ + ': ' + str(error))
        core().atomic_json(out / 'status.json', state)
        raise


def run_group(discrete_root, result_dir=RESULT_DIR, figure_dir=FIGURE_DIR, **settings):
    with core().input_lock(Path(discrete_root).resolve().parent):
        return _run_group(discrete_root, result_dir, figure_dir, **settings)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=PROJECT_ROOT)
    parser.add_argument('--discrete-root', type=Path)
    parser.add_argument('--discrete-cohort', type=Path)
    parser.add_argument('--result-dir', type=Path)
    parser.add_argument('--figure-dir', type=Path)
    parser.add_argument('--n-permutations', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=12345)
    parser.add_argument('--alpha', type=float, default=.05)
    args = parser.parse_args(argv)
    project = args.project_root.resolve()
    root = args.discrete_root or project / 'results' / 'confidence_pfi_three_stage_discrete'
    cohort = args.discrete_cohort or project / 'scripts' / 'py' / 'bash_confidence_pfi_stages_stage1_discrete' / 'subjects.json'
    manifest = read_manifest(cohort) if cohort.is_file() else None
    if args.discrete_cohort is not None and manifest is None:
        raise FileNotFoundError(str(cohort))
    return run_group(root, args.result_dir or project / 'results' / GROUP_NAME,
        args.figure_dir or project / 'figures' / GROUP_NAME, n_permutations=args.n_permutations,
        seed=args.seed, alpha=args.alpha, subjects=manifest['subjects'] if manifest else None,
        expected_settings=manifest['settings'] if manifest else None)


if __name__ == '__main__':
    main()

