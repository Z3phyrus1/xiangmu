"""Plot discrete group curves and preserve within-subject contrasts.

Numbered .1 filenames remain compatible with existing launch commands.
Cluster correction is within one condition/panel's complete time axis.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.stats import t, ttest_1samp
from group_plot_style import style_sliding_axis, save_sliding_figure, sliding_figure_path

FOLDER=Path(__file__).resolve().parent
PROJECT_ROOT=FOLDER.parents[2]
SCHEMA='sliding-discrete-group-v1'
GROUP_NAME='group_sliding_category_comparison'
PROFILES={
    'all':dict(number=4,stem='sliding_all',source='4.0.group_sliding_all_cluster.py',input='decoding_idsess'),
    'session':dict(number=8,stem='sliding_session_compare',source='8.0.group_sliding_session_compare_cluster.py',input='decoding_session_compare'),
    'confidence':dict(number=12,stem='sliding_confidence_conditioned',source='12.0.group_sliding_confidence_conditioned_paired_ttest.py',input='confidence_conditioned_auc'),
    'distance':dict(number=16,stem='sliding_confidence_distance',source='16.0.group_sliding_confidence_distance_cluster.py',input='decoding_confidence_distance_sliding'),
    'gate':dict(number=20,stem='sliding_gateabs2',source='20.0.group_sliding_gateabs2_cluster.py',input='decoding_idsess_abs2_gt1'),
    'difficulty':dict(number=24,stem='sliding_confidence_by_difficulty',source='24.0.group_sliding_confidence_by_difficulty_cluster.py',input='decoding_confidence_by_difficulty'),
    'dotline':dict(number=39,stem='dot_line_cross_decoding',source='39.0.group_dot_line_cross_decoding_cluster.py',input='decoding_dot_line_cross'),
    'dotline_within':dict(number=43,stem='dot_line_within_decoding',source='43.0.group_dot_line_within_decoding_cluster.py',input='decoding_dot_line_within'),
}
for _p in PROFILES.values():
    _p['entry']=f"{_p['number']}.1.group_{_p['stem']}_category_comparison.py"
_SOURCES={}


class GroupInputError(ValueError):
    """Keep the reader's per-subject exclusions when a group cannot be used."""
    def __init__(self,message,audit):
        super().__init__(message)
        self.subject_audit=audit


def _subject_audit(group,category):
    rows=[]
    for status in ('skipped','rejected','metadata_warnings'):
        values=group.get(status,[])
        if isinstance(values,dict):
            values=[dict(subject=k,reason=v) for k,v in values.items()]
        rows.extend(dict(row,category=category,status=status) for row in values)
    rows.extend(dict(category=category,status='included',subject=s,reason='included')
                for s in group['subjects'])
    return rows


def json_text(value):
    def convert(x):
        if isinstance(x,np.ndarray):
            return x.tolist()
        if isinstance(x,np.generic):
            return x.item()
        raise TypeError(type(x).__name__)
    return json.dumps(value,default=convert,sort_keys=True,allow_nan=False)


@contextmanager
def _private_dependencies(folder,namespace):
    names=('common_settings','eeg_baseline','utils','group_plot_style')
    saved={n:sys.modules.get(n) for n in names}
    try:
        for name in names:
            spec=importlib.util.spec_from_file_location(namespace+'_'+name,folder/(name+'.py'))
            mod=importlib.util.module_from_spec(spec)
            sys.modules[spec.name]=sys.modules[name]=mod
            spec.loader.exec_module(mod)
        yield
    finally:
        for name,old in saved.items():
            if old is None:
                sys.modules.pop(name,None)
            else:
                sys.modules[name]=old


def source_module(profile,category,project_root=PROJECT_ROOT):
    if profile not in PROFILES or category != 'discrete':
        raise ValueError('This group workflow requires the discrete category')
    cache_key=(profile,category,str(Path(project_root).resolve()))
    if cache_key not in _SOURCES:
        folder=FOLDER.parent/('3.decoding_'+category)
        namespace='_sliding_compare_'+profile+'_'+category+'_'+hashlib.sha256(str(folder).encode()).hexdigest()[:8]
        with _private_dependencies(folder,namespace):
            spec=importlib.util.spec_from_file_location(namespace,folder/PROFILES[profile]['source'])
            mod=importlib.util.module_from_spec(spec)
            sys.modules[namespace]=mod
            spec.loader.exec_module(mod)
        mod.INPUT_ROOT=Path(project_root)/'results'/(PROFILES[profile]['input']+'_'+category)
        _SOURCES[cache_key]=mod
    return _SOURCES[cache_key]


def condition_catalog(profile):
    if profile=='dotline_within':
        return [dict(key=f'{lock}_w1_{domain}_sliding',lock=lock,target='w1',domain=domain)
                for lock in ('s1','s2') for domain in ('dot','line')]
    if profile in ('all','session','gate'):
        return [dict(key=f'{lock}_{target}_sliding',lock=lock,target=target)
                for lock in ('s1','r1','s2') for target in ('acc1','acc2','w1')]
    if profile=='confidence':
        return [dict(key=f'{prefix}_{target}',lock=lock,target=target)
                for lock,prefix in [('s1','task1_stim'),('r1','task1_resp'),('s2','task2_stim')]
                for target in ('acc1','acc2')]
    if profile=='dotline':
        return [dict(key=f'{lock}_{target}_{direction}_sliding',lock=lock,target=target,direction=direction)
                for lock in ('s1','s2') for target in ('acc1','acc2','w1')
                for direction in ('dot_to_line','line_to_dot')]
    source=source_module(profile,'discrete')
    result=[]
    for key,info in source.CONDITIONS.items():
        lock='r1' if key.startswith('t1_resp') else 's2'
        target=(('abs1' if lock=='r1' else 'abs2') if '_abs_' in key else
                ('s1' if lock=='r1' else 's2'))+'_minus_w1' if profile=='distance' else 'w1'
        result.append(dict(key=key,lock=lock,target=target,info=info))
    return result


def normalize_group(profile,g):
    out=dict(subjects=list(g['subjects']),times=np.asarray(g['times'],float))
    if profile=='session':
        early,late=np.asarray(g['early'],float),np.asarray(g['late'],float)
        series=dict(early=early,late=late,late_minus_early=late-early)
    elif profile=='confidence':
        low,high=np.asarray(g['low_data'],float),np.asarray(g['high_data'],float)
        series=dict(low=low,high=high,high_minus_low=high-low)
    else:
        series={'r2' if profile=='distance' else 'auc':np.asarray(g['test_curves'] if profile=='dotline' else g['data'],float)}
    out.update(series=series,config={},sources=[],audit=[])
    return out


def _source_records(profile,source,g,condition):
    """Re-read included archives as byte snapshots, checking loaded curves too."""
    lock,target=condition['lock'],condition['target']
    if profile=='session':
        pairs,_=source.find_session_pairs(source.INPUT_ROOT,lock,target,'sliding')
        paths=[(s,part,p) for s in g['subjects'] for part,p in zip(('early','late'),pairs[s])]
    elif profile in ('all','gate'):
        suffix='scores' if profile=='all' else 'gateabs2_scores'
        files,_=source.utils.discover_standard_results(source.INPUT_ROOT,lock,target,'sliding',suffix)
        paths=[(p.name.split('_')[0],'',p) for p in files if p.name.split('_')[0] in g['subjects']]
    elif profile in ('dotline','dotline_within'):
        paths=[(r['subject'],'',Path(r['path'])) for r in g['included']]
    else:
        suffix={'confidence':'confidence_conditioned_auc','distance':'Task1Resp_Task2Stim_ConfidenceDistance_sliding_scores',
                'difficulty':'confidence_by_difficulty_scores'}[profile]
        files,_=source.utils.discover_specialized_results(source.INPUT_ROOT,suffix)
        paths=[(p.name.split('_')[0],'',p) for p in files if p.name.split('_')[0] in g['subjects']]
    reference=None
    records=[]
    for subject,part,path in paths:
        path=Path(path)
        content=path.read_bytes()
        original_label=None
        with np.load(io.BytesIO(content),allow_pickle=False) as d:
            if not path.name.endswith('_'+g['category']+'.npz'):
                raise ValueError('Wrong category file suffix')
            if 'category' in d and str(d['category'].item())!=g['category']:
                raise ValueError('Wrong archived category')
            if profile in ('all','session','gate'):
                fields=('baseline','crop','resample_hz','cv_description','label_definition')
                cfg={k:d[k].copy() for k in fields}
                original_label=str(d['label_definition'].item())
                if target=='w1':
                    cfg['label_definition']=source.utils.confidence_auc_partition_rule(original_label)
                cfg['preprocessing_schema']=d['preprocessing_schema'].copy() if 'preprocessing_schema' in d else None
                if profile=='gate':
                    cfg['gate_rule']=d['gate_rule'].copy()
                curve=d['scores_mean']; times=d['times']
                expected=g[part][g['subjects'].index(subject)] if part else g['data'][g['subjects'].index(subject)]
            elif profile in ('dotline','dotline_within'):
                if profile=='dotline_within':
                    source.load_subject(path,subject,lock,target,condition['domain'])
                cfg={k:d[k].copy() for k in source.CONFIG_FIELDS}
                original_label=str(d['label_rule'].item())
                if target=='w1':
                    cfg['label_rule']=source.utils.confidence_auc_partition_rule(original_label)
                curve=d['scores_test_raw'].mean(axis=0); times=d['times']
                expected=g['test_curves' if profile=='dotline' else 'data'][g['subjects'].index(subject)]
            else:
                extra={
                    'confidence':('analysis','confidence_rule','auc_label','auc_labels','fit_par_model','logreg_c','crop_s1','confidence_conditioned_schema'),
                    'distance':('metric','chance_level','ridge_alpha','fit_par_model','target_rule_t1_abs','target_rule_t1_s','target_rule_t2_abs','target_rule_t2_s'),
                    'difficulty':('metric','chance_level','logreg_c','model_json','difficulty_rule','difficulty_threshold','fit_par_model'),
                }[profile]
                cfg=source.utils.specialized_metadata(d,extra)
                if profile=='confidence':
                    info=source.LOCKS[condition['key']]
                    for prefix,key in [(info['low_prefix'],'low_data'),(info['high_prefix'],'high_data')]:
                        if not np.array_equal(d[prefix+'_scores_mean'],g[key][g['subjects'].index(subject)]):
                            raise ValueError('Source curve changed during loading')
                        if not np.array_equal(d[prefix+'_times'],g['times']):
                            raise ValueError('Source time axis changed during loading')
                    curve=g['low_data'][g['subjects'].index(subject)]; times=g['times']; expected=curve
                else:
                    curve=d[condition['key']+'_scores_mean'];times=d[condition['info']['time_key']]
                    expected=g['data'][g['subjects'].index(subject)]
            if not np.array_equal(curve,expected) or not np.array_equal(times,g['times']):
                raise ValueError('Source data changed during loading')
            config=json.loads(json_text(cfg))
            if reference is not None and config!=reference:
                keys=[k for k in config if config[k]!=reference.get(k)]
                raise ValueError(f'{subject}: included source configurations disagree: {keys}')
            reference=config
        records.append(dict(subject=subject,category=g['category'],part=part,path=str(path.resolve()),
                            sha256=hashlib.sha256(content).hexdigest(),label_definition=original_label,
                            confidence_polarity=source.utils.confidence_rule_polarity(original_label)
                                if target=='w1' and original_label else None))
    expected_count=len(g['subjects'])*(2 if profile=='session' else 1)
    if len(records)!=expected_count or reference is None:
        raise ValueError('Could not establish all included source files')
    return reference,records


def load_category(profile,category,condition,project_root=PROJECT_ROOT):
    source=source_module(profile,category,project_root)
    lock,target=condition['lock'],condition['target']
    try:
        if profile=='all':
            g=source.load_standard_group_data(source.INPUT_ROOT,lock,target,'sliding')
        elif profile=='session':
            g=source.load_standard_session_group(source.INPUT_ROOT,lock,target,'sliding')
        elif profile=='confidence':
            g=source.load_group_data(condition['key'],source.LOCKS[condition['key']])
        elif profile=='gate':
            g=source.load_group_data(source.INPUT_ROOT,lock,target)
        elif profile=='dotline':
            g=source.collect_condition(source.INPUT_ROOT,lock,target,condition['direction'])
        elif profile=='dotline_within':
            g=source.collect_condition(source.INPUT_ROOT,lock,target,condition['domain'])
        else:
            g=source.load_group_data(condition['key'],condition['info']['time_key'])
    except Exception as exc:
        audit=[dict(row,category=category) for row in getattr(exc,'subject_audit',[])]
        raise GroupInputError(f'{category}/{condition["key"]}: {exc}',audit) from exc
    audit=_subject_audit(g,category)
    if len(g['subjects'])==0:
        counts=Counter(row['status'] for row in audit)
        reasons=Counter(str(row.get('reason','unknown reason')) for row in audit)
        detail='; '.join(f'{n} x {reason}' for reason,n in reasons.most_common(3))
        raise GroupInputError(
            f'{category}/{condition["key"]}: No valid subject curves '
            f'(included=0, skipped={counts["skipped"]}, rejected={counts["rejected"]}); '
            f'input={source.INPUT_ROOT}; {detail or "no candidate subjects"}',audit)
    out=normalize_group(profile,g)
    g['category']=category
    try:
        out['config'],out['sources']=_source_records(profile,source,g,condition)
    except Exception as exc:
        raise GroupInputError(f'{category}/{condition["key"]}: source verification failed: {exc}',audit) from exc
    out['audit']=audit
    return out


def validate_group(group):
    subjects=group['subjects']; times=np.asarray(group['times'],float)
    if (len(subjects)<3 or len(set(subjects))!=len(subjects) or times.ndim!=1 or len(times)<2
            or not np.isfinite(times).all() or np.any(np.diff(times)<=0)
            or not np.allclose(np.diff(times),np.diff(times)[0],atol=1e-8,rtol=0)):
        raise ValueError('Need >=3 unique subjects and a complete regular time axis')
    if not group['series']:
        raise ValueError('No matched curves')
    for values in group['series'].values():
        if np.shape(values)!=(len(subjects),len(times)) or not np.isfinite(values).all():
            raise ValueError('Each row must be a finite subject-mean curve')


def _cluster_result(observed,clusters,p,h0,n_times,method,threshold):
    masks=np.zeros((len(clusters),n_times),bool)
    for i,cl in enumerate(clusters):
        indices=cl[0] if isinstance(cl,tuple) else cl
        masks[i,indices]=True
    return dict(t_obs=np.asarray(observed),cluster_masks=masks,p_values=np.asarray(p),
                H0=np.asarray(h0),method=method,threshold=threshold)


def _one_t(x):
    return np.mean(x,axis=0)/np.sqrt(np.maximum(np.var(x,axis=0,ddof=1),np.finfo(float).eps)/len(x))


def within_test(values,*,method='cluster_greater',reference=.5,n_permutations=5000,seed=12345,alpha=.05):
    x=np.asarray(values,float)-reference
    if method=='paired_fdr':
        observed,p=ttest_1samp(x,0.,axis=0,nan_policy='raise')
        # Original 12.0 excludes undefined p-values from the BH family.
        # Only normalize zero-contrast output AFTER correcting finite tests.
        finite=np.isfinite(p)
        reject=np.zeros(p.shape,bool);adjusted=np.ones(p.shape,float)
        if finite.any():
            reject[finite],adjusted[finite]=mne.stats.fdr_correction(p[finite],alpha=alpha)
        zero=np.all(x==0.,axis=0)
        observed=np.where(zero,0.,observed);p=np.where(zero,1.,p)
        return dict(t_obs=observed,p_values=p,p_fdr=adjusted,mask=reject,
            cluster_masks=np.empty((0,x.shape[1]),bool),H0=np.array([]),method='paired_t_BH_FDR',
            fdr_family_size=int(finite.sum()),threshold=np.nan)
    tail=0 if method=='cluster_two_sided' else 1
    threshold=float(t.ppf(1-.05/(2 if tail==0 else 1),len(x)-1))
    result=_cluster_result(*mne.stats.permutation_cluster_1samp_test(x,stat_fun=_one_t,
        threshold=threshold,tail=tail,n_permutations=n_permutations,seed=seed,n_jobs=1,
        out_type='indices',verbose=False),x.shape[1],method,threshold)
    result['mask']=np.any(result['cluster_masks'][result['p_values']<alpha],axis=0)
    return result


def panel_definitions(profile,keys):
    result={}
    for key in keys:
        contrast=key in ('late_minus_early','high_minus_low')
        result[key]=dict(reference=0. if contrast or profile=='distance' else .5,
            metric='R²' if profile=='distance' else ('ΔROC-AUC' if contrast else 'ROC-AUC'),
            within='paired_fdr' if key=='high_minus_low' else ('cluster_two_sided' if contrast else 'cluster_greater'))
    return result


def _sem(values):
    return np.std(values,axis=0,ddof=1)/np.sqrt(len(values))


def _segments(mask):
    indices=np.flatnonzero(mask)
    return [] if not len(indices) else np.split(indices,np.flatnonzero(np.diff(indices)>1)+1)


def plot_group(title,group,statistics,panels,*,lock=None,auc_ylim=(.45,.65)):
    fig,axes=plt.subplots(1,len(panels),figsize=(7*len(panels),5.5),squeeze=False)
    times=np.asarray(group['times']);half=np.diff(times)[0]/2
    for ax,(key,info) in zip(axes[0],panels.items()):
        values=group['series'][key];mean=values.mean(axis=0);sem=_sem(values)
        ax.plot(times,mean,color='#1f77b4',linewidth=2,label='discrete')
        ax.fill_between(times,mean-sem,mean+sem,color='#1f77b4',alpha=.18)
        ax.axhline(info['reference'],color='gray',linestyle=':',linewidth=1)
        ax.axvline(0,color='gray',linestyle=':',linewidth=1)
        if info['metric']=='ROC-AUC':
            if auc_ylim is None:
                lower,upper=min(.45,ax.dataLim.y0),max(.65,ax.dataLim.y1)
                padding=.02*(upper-lower)
                ax.set_ylim(lower-padding,upper+padding)
            else:
                ax.set_ylim(*auc_ylim)
        for i,indices in enumerate(_segments(statistics[key]['mask'])):
            ax.plot([times[indices[0]]-half,times[indices[-1]]+half],[1.025,1.025],
                transform=ax.get_xaxis_transform(),clip_on=False,color='yellow',linewidth=4,
                solid_capstyle='butt',label='discrete significant' if i==0 else '_nolegend_')
        ax.set_title(key.replace('_',' ')+'\n'+('Within: paired t / BH-FDR' if info['within']=='paired_fdr' else
            ('Within: two-sided cluster vs 0' if info['within']=='cluster_two_sided' else f"Within: one-sided cluster vs {info['reference']:g}")),pad=24,fontsize=11)
        style_sliding_axis(ax,times,lock,metric=info['metric'],title=title,
                           legend_kwargs=dict(fontsize=8))
    fig.suptitle(title,fontsize=14,y=.99)
    detail=('Cluster bars indicate membership; paired within bars indicate BH-FDR timepoints.'
            if any(p['within']=='paired_fdr' for p in panels.values()) else
            'Cluster-test bars indicate cluster membership, not independent timepoint p-values.')
    fig.text(.5,.015,'Yellow: discrete significance. '+detail+'\n'
        'Correction is within each condition/panel.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.14,1,.96),w_pad=2)
    return fig


def _atomic_npz(path,values):
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.npz',delete=False) as f:
        temp=Path(f.name)
        np.savez_compressed(f,**values)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _state(path,status,**extra):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,delete=False) as f:
        temp=Path(f.name);f.write(json_text(dict(schema=SCHEMA,status=status,**extra)))
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def analyze_condition(profile,condition,*,project_root=PROJECT_ROOT,result_root=None,figure_root=None,
                      n_permutations=5000,seed=12345,alpha=.05):
    key=condition['key']
    out=(Path(result_root) if result_root is not None else Path(project_root)/'results'/GROUP_NAME/profile)/key
    figdir=(Path(figure_root) if figure_root is not None else Path(project_root)/'figures'/GROUP_NAME/profile)/key
    out.mkdir(parents=True,exist_ok=True)
    (out/'subjects.csv').unlink(missing_ok=True)
    products=[out/'comparison.npz',out/'clusters.csv',out/'timepoint_statistics.csv',out/'sources.json',
              sliding_figure_path(figdir/'category_comparison.png'),sliding_figure_path(figdir/'category_comparison.pdf')]
    for path in products:
        path.unlink(missing_ok=True)
    _state(out/'status.json','pending',profile=profile,condition=key)
    audit=[]
    try:
        if not isinstance(n_permutations,int) or n_permutations<2 or not 0<alpha<1:
            raise ValueError('Need >=2 permutations and 0<alpha<1')
        group=load_category(profile,'discrete',condition,project_root)
        audit.extend(group['audit'])
        pd.DataFrame(audit).to_csv(out/'subjects.csv',index=False)
        validate_group(group)
        panels=panel_definitions(profile,group['series'])
        statistics={}
        for name,info in panels.items():
            statistics[name]=within_test(group['series'][name],method=info['within'],reference=info['reference'],
                n_permutations=n_permutations,seed=seed,alpha=alpha)
        sources=group['sources']
        payload=dict(schema=SCHEMA,status='done',category='discrete',profile=profile,condition=key,times=group['times'],
            discrete_subjects=np.asarray(group['subjects']),
            panel_names=np.asarray(list(panels)),config_json=json_text(group['config']),
            sources_json=json_text(sources),panels_json=json_text(panels),n_permutations=n_permutations,
            random_state=seed,alpha=alpha,statistical_unit='independent subject mean',
            correction_scope='within one condition/panel complete time axis')
        time_rows=[];cluster_rows=[]
        for name in panels:
            payload[name+'_discrete_data']=group['series'][name]
            result=statistics[name]
            for field,value in result.items():
                payload[name+'_discrete_'+field]=value
            if result['method']!='paired_t_BH_FDR':
                for i,mask in enumerate(result['cluster_masks']):
                    indices=np.flatnonzero(mask)
                    cluster_rows.append(dict(panel=name,comparison='discrete',cluster=i,p=result['p_values'][i],
                        significant=bool(result['p_values'][i]<alpha),start_s=group['times'][indices[0]],
                        end_s=group['times'][indices[-1]],
                        direction='positive' if result['t_obs'][indices].mean()>0 else 'negative'))
            for i,time in enumerate(group['times']):
                row=dict(panel=name,time_s=time,discrete_mean=group['series'][name][:,i].mean(),
                    discrete_sem=_sem(group['series'][name])[i],
                    discrete_significant=result['mask'][i],discrete_t=result['t_obs'][i])
                if result['method']=='paired_t_BH_FDR':
                    row['discrete_p_uncorrected']=result['p_values'][i]
                    row['discrete_p_fdr']=result['p_fdr'][i]
                time_rows.append(row)
        pd.DataFrame(time_rows).to_csv(out/'timepoint_statistics.csv',index=False)
        pd.DataFrame(cluster_rows,columns=['panel','comparison','cluster','p','significant','start_s','end_s','direction']).to_csv(out/'clusters.csv',index=False)
        fig=plot_group(f"{PROFILES[profile]['number']}.1 | discrete | {key}",group,statistics,panels,
            lock=condition['lock'],auc_ylim=None if profile=='dotline_within' else (.45,.65))
        try:
            for suffix in ('png','pdf'):
                save_sliding_figure(fig, figdir/('category_comparison.'+suffix),dpi=220)
        finally:
            plt.close(fig)
        if any(hashlib.sha256(Path(s['path']).read_bytes()).hexdigest()!=s['sha256'] for s in sources):
            raise ValueError('Single-subject inputs changed; finish subject jobs before group analysis')
        (out/'sources.json').write_text(json_text(sources),encoding='utf-8')
        _atomic_npz(out/'comparison.npz',payload)
        _state(out/'status.json','done',category='discrete',profile=profile,condition=key,n_discrete=len(group['subjects']))
        print('[DONE] '+key+' -> '+str(sliding_figure_path(figdir/'category_comparison.png')),flush=True)
        return payload
    except BaseException as exc:
        for path in products:
            path.unlink(missing_ok=True)
        if isinstance(exc,GroupInputError):
            audit.extend(exc.subject_audit)
            pd.DataFrame(audit,columns=['category','status','subject','path','file','reason']).to_csv(
                out/'subjects.csv',index=False)
        _state(out/'status.json','error',profile=profile,condition=key,reason=type(exc).__name__+': '+str(exc))
        raise


def main(profile,argv=None,*,default_locks=None,default_targets=None,default_directions=None,default_domains=None,n_permutations=5000):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--load-data',nargs='+',default=default_locks)
    p.add_argument('--decode-type',nargs='+',default=default_targets)
    p.add_argument('--direction',nargs='+',default=default_directions)
    p.add_argument('--domain',nargs='+',default=default_domains)
    p.add_argument('--condition',nargs='+')
    p.add_argument('--list-conditions',action='store_true')
    p.add_argument('--project-root',type=Path,default=PROJECT_ROOT)
    p.add_argument('--result-root',type=Path)
    p.add_argument('--figure-root',type=Path)
    p.add_argument('--n-permutations',type=int,default=n_permutations)
    p.add_argument('--seed',type=int,default=12345)
    p.add_argument('--alpha',type=float,default=.05)
    a=p.parse_args(argv)
    catalog=condition_catalog(profile)
    for values,key in [(a.load_data,'lock'),(a.decode_type,'target'),(a.direction,'direction'),(a.domain,'domain'),(a.condition,'key')]:
        if isinstance(values,str):
            values=[values]
        if values is not None:
            unknown=set(values)-{c.get(key) for c in catalog}
            if unknown:
                raise ValueError('Unknown '+key+': '+str(sorted(unknown)))
            catalog=[c for c in catalog if c.get(key) in values]
    if not catalog:
        raise ValueError('No matching conditions')
    if a.list_conditions:
        for c in catalog:
            print(c['key'])
        return 0
    root=a.result_root if a.result_root is not None else a.project_root/'results'/GROUP_NAME/profile
    root.mkdir(parents=True,exist_ok=True)
    summary=[]
    for c in catalog:
        try:
            payload=analyze_condition(profile,c,project_root=a.project_root,result_root=root,figure_root=a.figure_root,
                n_permutations=a.n_permutations,seed=a.seed,alpha=a.alpha)
            summary.append(dict(condition=c['key'],status='done',n_discrete=len(payload['discrete_subjects']),reason=''))
        except Exception as exc:
            summary.append(dict(condition=c['key'],status='error',reason=str(exc)))
            print('[ERROR] '+c['key']+': '+str(exc),file=sys.stderr,flush=True)
        pd.DataFrame(summary).to_csv(root/'summary.csv',index=False)
    return int(any(r['status']!='done' for r in summary))
