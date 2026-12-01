"""Trial-resolved S1/S2 Morlet power from original recordings and saved ICA.

Never fits ICA, pads missing samples, or changes existing clean FIFs.
"""
import hashlib
from contextlib import contextmanager
import configparser
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

FOLDER=Path(__file__).resolve().parent
PROJECT_ROOT=FOLDER.parents[2]
SCHEMA='raw-ica-trial-morlet-power-v1'
FREQS=np.arange(2,31,2,dtype=float)
N_CYCLES=FREQS.copy()
WINDOWS={'s1':(-.5,.3),'s2':(-.42,.3)}
LOCK_NAMES={'s1':'task1','s2':'task2'}
OUTPUT_SFREQ=100.
PADDING=.8
FILTER_ARGS=dict(filter_length='auto',method='fir',phase='zero',fir_window='hamming',fir_design='firwin',n_jobs=1,verbose=False)


def json_text(value):
    def convert(x):
        if isinstance(x,np.ndarray):
            return x.tolist()
        if isinstance(x,np.generic):
            return x.item()
        raise TypeError(type(x).__name__)
    return json.dumps(value,default=convert,sort_keys=True,allow_nan=False)


def atomic_json(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,delete=False) as f:
        tmp=Path(f.name);f.write(json_text(payload))
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_npz(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name);np.savez_compressed(f,**payload)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def publication_lock(project_root,category,wait=True):
    _validate_identity('sub1',category)
    folder=Path(project_root)/'results';folder.mkdir(parents=True,exist_ok=True)
    handle=(folder/('.tfr_power_'+category+'.lock')).open('a+b')
    acquired=False;deadline=time.monotonic()+600
    try:
        if os.name=='nt' and handle.seek(0,2)==0:
            handle.write(b'0');handle.flush()
        while True:
            try:
                handle.seek(0)
                if os.name=='nt':
                    import msvcrt
                    msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                acquired=True;break
            except OSError as exc:
                if not wait or time.monotonic()>=deadline:
                    raise RuntimeError('TFR publication lock busy; finish the other group operation') from exc
                time.sleep(.1)
        yield
    finally:
        if acquired:
            handle.seek(0)
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(),fcntl.LOCK_UN)
        handle.close()


def _validate_identity(subject,category):
    if re.fullmatch(r'sub\d+',subject) is None or category not in ('discrete','nondiscrete'):
        raise ValueError('Use sub<number> and discrete/nondiscrete')


def config():
    return dict(method='morlet',freqs=FREQS.tolist(),n_cycles=N_CYCLES.tolist(),average=False,
        return_itc=False,use_fft=True,zero_mean=False,output='power',output_sfreq=OUTPUT_SFREQ,
        padding_s=PADDING,windows=WINDOWS,power_baseline=None,voltage_baseline=None,
        power_unit='V^2',stored_trial_dtype='float32',mean_dtype='float64')


def compute_epoch_power(epochs,window,n_jobs=1):
    if not hasattr(epochs,'compute_tfr'):
        raise RuntimeError('Epochs.compute_tfr is unavailable. Use a separate tfr_env with MNE>=1.7; do not replace the running decoding environment.')
    sfreq=float(epochs.info['sfreq'])
    if FREQS[-1]>=sfreq/2.:
        raise ValueError('Sampling rate is too low for 30 Hz')
    times=epochs.times
    wanted=np.arange(round(window[0]*sfreq),round(window[1]*sfreq)+1)/sfreq
    indices=np.array([int(np.argmin(np.abs(times-v))) for v in wanted])
    if not np.allclose(times[indices],wanted,rtol=0,atol=1e-8):
        raise ValueError('Requested output time samples are missing')
    wavelets=mne.time_frequency.morlet(sfreq,FREQS,n_cycles=N_CYCLES,zero_mean=False)
    half=max((len(w)-1)//2 for w in wavelets)
    if indices[0]<half or len(times)-1-indices[-1]<half:
        raise ValueError('Insufficient real-signal padding for wavelet support; use longer epochs, never zero padding')
    tfr=epochs.compute_tfr(method='morlet',freqs=FREQS,n_cycles=N_CYCLES,
        average=False,return_itc=False,use_fft=True,zero_mean=False,
        output='power',picks=epochs.ch_names,n_jobs=n_jobs,verbose=False)
    values=np.asarray(tfr.data)[...,indices]
    if values.shape!=(len(epochs),len(epochs.ch_names),len(FREQS),len(indices)) or not np.isfinite(values).all() or np.any(values<0):
        raise ValueError('Invalid trial-wise power')
    return values,tfr.times[indices].copy()


def find_source(root,subject,recording,kind):
    root=Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f'Missing {kind} root: {root}')
    if kind=='ica':
        names=(recording+'-ica.fif',recording+'_ica.fif')
    elif kind=='raw':
        names=(recording+'-raw.vhdr',recording+'.vhdr',recording+'-raw.fif')
    else:
        raise ValueError('Unknown source kind')
    candidates=set()
    for name in names:
        for p in root.rglob(name):
            if subject in p.parts or root.name==subject:
                candidates.add(p.resolve())
    if len(candidates)!=1:
        raise ValueError(f'Need one unique {kind} for {subject}/{recording}, got {len(candidates)} under {root}: '+str(sorted(map(str,candidates))))
    return next(iter(candidates))


def fingerprint(path,digest=True):
    path=Path(path);s=path.stat()
    result=dict(path=str(path.resolve()),size=s.st_size,mtime_ns=s.st_mtime_ns)
    if digest:
        h=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''):
                h.update(chunk)
        result['sha256']=h.hexdigest()
    return result


def check_unchanged(sources):
    for source in sources:
        current=fingerprint(source['path'],digest='sha256' in source)
        if current!=source:
            raise ValueError('Input changed during processing: '+source['path'])


def brainvision_sources(header):
    header=Path(header)
    data=header.read_bytes()
    match=re.search(rb'(?im)^\s*Codepage\s*=\s*([^\r\n]+)',data)
    encoding=match.group(1).decode('ascii').strip() if match else 'utf-8'
    if encoding.upper()=='ANSI':
        encoding='cp1252'
    try:
        text=data.decode(encoding)
    except UnicodeDecodeError:
        text=data.decode('latin-1')
    text=text.split('\n',1)[1].split('[Comment]',1)[0]
    parser=configparser.ConfigParser(interpolation=None);parser.read_string(text)
    section=next((s for s in parser.sections() if s.lower()=='common infos'),None)
    if section is None:
        raise ValueError('BrainVision header lacks Common Infos')
    info=dict(path=str(header.resolve()),size=len(data),mtime_ns=header.stat().st_mtime_ns,
              sha256=hashlib.sha256(data).hexdigest())
    binary=header.parent/parser.get(section,'DataFile')
    marker=header.parent/parser.get(section,'MarkerFile')
    return [info,fingerprint(binary,digest=False),fingerprint(marker)]


def validate_acquisition_grid(sfreq):
    edges=np.array([edge for window in WINDOWS.values() for edge in
                    (window[0]-PADDING,window[1]+PADDING)])
    if not np.isfinite(sfreq) or sfreq<=60 or not np.allclose(edges*sfreq,np.rint(edges*sfreq),atol=1e-8,rtol=0):
        raise ValueError(f'Native sampling grid ({sfreq:g} Hz) cannot represent the padded windows exactly; '
                         'use a validated event-aligned preparation, do not relabel shifted samples')


def read_reference(path,subject,lock):
    ref=mne.read_epochs(path,preload=False,proj=False,verbose=False)
    md=ref.metadata
    required=('recording','trial_key','trial_id',lock+'_sample',lock+'_code')
    if md is None or any(k not in md for k in required) or md[list(required)].isna().any().any():
        raise ValueError('Missing original trial/recording/sample provenance: '+str(path))
    if len(md['recording'].unique())!=1 or md['trial_key'].duplicated().any():
        raise ValueError('Need one recording and unique trial keys per reference FIF')
    if not md['trial_key'].astype(str).str.startswith(subject+':').all():
        raise ValueError('Reference subject/trial-key mismatch')
    if 'subject' in md and not md['subject'].eq(subject).all():
        raise ValueError('Reference subject metadata mismatch')
    if 'lock' in md and not md['lock'].eq(lock).all():
        raise ValueError('Reference lock mismatch')
    if ref.baseline is not None or ('s1b_applied' in md and not md['s1b_applied'].isin([False,0]).all()):
        raise ValueError('Need baseline-free canonical epochs, not already-corrected copies')
    if any(p['active'] for p in ref.info['projs']):
        raise ValueError('Unexpected active projector in canonical reference')
    for i,key in [(0,lock+'_sample'),(2,lock+'_code')]:
        if not np.array_equal(ref.events[:,i],md[key].to_numpy()):
            raise ValueError('Reference events and trial metadata disagree')
    if any(kind!='eeg' for kind in ref.get_channel_types()):
        raise ValueError('Reference must contain only EEG channels')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+',str(md['recording'].iloc[0])):
        raise ValueError('Unsafe recording name')
    return ref


def reconstruct_raw(raw_path,ica_path,reference):
    raw_path,ica_path=Path(raw_path),Path(ica_path)
    dependencies=(brainvision_sources(raw_path) if raw_path.suffix.lower()=='.vhdr'
                  else [fingerprint(raw_path,digest=False)])
    dependencies.append(fingerprint(ica_path))
    reader=mne.io.read_raw_brainvision if raw_path.suffix.lower()=='.vhdr' else mne.io.read_raw_fif
    raw=reader(raw_path,preload=True,verbose=False)
    validate_acquisition_grid(raw.info['sfreq'])
    ica=mne.preprocessing.read_ica(ica_path,verbose=False)
    if not set(reference.ch_names).issubset(raw.ch_names) or not set(ica.ch_names).issubset(reference.ch_names):
        raise ValueError('ICA/raw/reference channel mismatch')
    raw.set_channel_types(dict(zip(reference.ch_names,reference.get_channel_types())),verbose=False)
    montage=reference.get_montage()
    if montage is not None:
        raw.set_montage(montage,on_missing='ignore',verbose=False)
    decision_path=ica_path.parent/'ica_decisions.json'
    if decision_path.is_file():
        dependencies.append(fingerprint(decision_path))
    diagnostic=json.loads(decision_path.read_text(encoding='utf-8')) if decision_path.is_file() else {}
    if 'applied_exclude' in diagnostic and sorted(diagnostic['applied_exclude'])!=sorted(ica.exclude):
        raise ValueError('Saved ICA exclusions differ from ICA decision log')
    inferred=sorted(set(reference.ch_names)-set(ica.ch_names))
    bads=diagnostic.get('bad_channels',inferred)
    if not set(bads).issubset(raw.ch_names):
        raise ValueError('ICA bad-channel metadata does not match raw')
    raw.info['bads']=list(bads)
    fmin=float(diagnostic.get('analysis_highpass_hz',reference.info['highpass']))
    fmax=float(diagnostic.get('analysis_lowpass_hz',reference.info['lowpass']))
    if not 0<fmin<fmax<raw.info['sfreq']/2. or fmax<30:
        raise ValueError('Invalid saved analysis filter for requested 2–30 Hz')
    picks=mne.pick_types(raw.info,eeg=True,exclude=[])
    notch=np.arange(50.,251.,50.);notch=notch[notch<raw.info['sfreq']/2.-1.]
    if len(notch):
        raw.notch_filter(notch,picks=picks,**FILTER_ARGS)
    raw.filter(fmin,fmax,picks=picks,**FILTER_ARGS)
    raw.set_eeg_reference('average',projection=False,verbose=False)
    ica.apply(raw,verbose=False)
    if raw.info['bads']:
        raw.interpolate_bads(reset_bads=True,verbose=False)
        raw.set_eeg_reference('average',projection=False,verbose=False)
    pipeline=dict(fmin=fmin,fmax=fmax,notch_hz=notch.tolist(),filter_args=FILTER_ARGS,
        reference='average',interpolation='spherical if persistent bads',voltage_baseline=None)
    details=dict(ica_exclude=list(map(int,ica.exclude)),bad_channels=list(bads),
        bad_source='ica_decisions.json' if diagnostic else 'inferred from ICA/reference channels; waveform verification required',
        source_sfreq=float(raw.info['sfreq']))
    # BrainVision binary data may be separate from the header.
    for p in raw.filenames:
        if p and str(Path(p).resolve()) not in {s['path'] for s in dependencies}:
            dependencies.append(fingerprint(p,digest=False))
    return raw,pipeline,details,dependencies


def _events(reference):
    return reference.events.copy(),{str(code):int(code) for code in np.unique(reference.events[:,2])}


def verify_reconstruction(raw,reference,lock):
    events,event_id=_events(reference)
    # Canonical preprocessing requested .3 s before any optional resampling.
    if abs(float(reference.times[-1])-.3)>1.01/reference.info['sfreq']:
        raise ValueError('Noncanonical reference end time; inspect original preprocessing')
    short=mne.Epochs(raw,events,event_id=event_id,tmin=float(reference.times[0]),tmax=.3,
        baseline=None,detrend=None,proj=False,picks=reference.ch_names,preload=True,
        reject_by_annotation=True,event_repeated='error',verbose=False)
    if not np.array_equal(short.selection,np.arange(len(reference))):
        raise ValueError('Cannot reconstruct canonical short trials: changed BAD/boundary annotations')
    if short.info['sfreq']!=reference.info['sfreq']:
        short.resample(reference.info['sfreq'],verbose=False)
    expected=reference.get_data(copy=False)
    observed=short.get_data(copy=False)
    if observed.shape!=expected.shape or not np.allclose(short.times,reference.times,atol=1e-8,rtol=0):
        raise ValueError('Reconstructed reference sampling/time grid differs')
    error=float(np.max(np.abs(observed-expected)))
    if not np.allclose(observed,expected,rtol=5e-5,atol=1e-10):
        raise ValueError(f'ICA/raw preprocessing reconstruction failed: max difference {error*1e6:.6g} uV; inspect filter/reference/bads/ICA source')
    return dict(lock=lock,max_difference_v=error,rtol=5e-5,atol_v=1e-10,n_trials=len(reference))


def long_epochs(raw,reference,lock):
    events,event_id=_events(reference)
    window=WINDOWS[lock]
    epochs=mne.Epochs(raw,events,event_id=event_id,tmin=window[0]-PADDING,tmax=window[1]+PADDING,
        baseline=None,detrend=None,proj=False,picks=reference.ch_names,metadata=reference.metadata.copy(),
        preload=True,reject_by_annotation=True,event_repeated='error',verbose=False)
    kept=set(epochs.selection)
    dropped=[dict(trial_key=str(reference.metadata.iloc[i]['trial_key']),reference_row=i,
                  reason=';'.join(epochs.drop_log[i])) for i in range(len(reference)) if i not in kept]
    if len(epochs):
        epochs.resample(OUTPUT_SFREQ,verbose=False)
    return epochs,dropped


def plot_power(mean_power,times,ch_names,title,folder,plot_channels=True):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    data=np.asarray(mean_power)*1e12
    limit=max(float(data.max()),np.finfo(float).tiny)
    selections=[('overview',data.mean(axis=0),'All EEG channels: mean of power')]
    if plot_channels:
        selections.extend((f'channels/{i+1:03d}_'+re.sub(r'[^A-Za-z0-9_.-]','_',str(name)),values,str(name))
                          for i,(name,values) in enumerate(zip(ch_names,data)))
    for filename,values,label in selections:
        fig,ax=plt.subplots(figsize=(7,4.5))
        im=ax.pcolormesh(times,FREQS,values,shading='auto',cmap='viridis',vmin=0,vmax=limit)
        ax.axvline(0,color='white',linestyle='--',linewidth=1)
        ax.set(xlabel='Time relative to event (s)',ylabel='Frequency (Hz)',title=title+'\n'+label,ylim=(2,30))
        fig.colorbar(im,ax=ax,label='Power (µV²; no baseline normalization)')
        fig.tight_layout()
        target=folder/filename;target.parent.mkdir(parents=True,exist_ok=True)
        for suffix in ('png','pdf'):
            fig.savefig(target.with_suffix('.'+suffix),dpi=160)
        plt.close(fig)


def clear_publication(folder):
    folder=Path(folder)
    for name in ('mean_power.npz','overview.png','overview.pdf'):
        (folder/name).unlink(missing_ok=True)
    channels=folder/'channels'
    if channels.is_dir():
        for suffix in ('*.png','*.pdf'):
            for p in channels.glob(suffix):
                p.unlink()


def invalidate_group(project_root,category,reason,status='stale'):
    root=Path(project_root)/'results'/('group_tfr_raw_power_'+category)
    path=root/'status.json'
    if not path.exists() and status!='error':
        return
    for lock in WINDOWS:
        clear_publication(root/lock)
        clear_publication(Path(project_root)/'figures'/('group_tfr_raw_power_'+category)/lock)
    if status=='error':
        (root/'subjects.csv').unlink(missing_ok=True)
    atomic_json(path,dict(schema=SCHEMA,status=status,category=category,reason=reason))


def reference_catalog(project_root,subject,category):
    records={};all_keys={lock:set() for lock in WINDOWS}
    for lock,label in LOCK_NAMES.items():
        files=sorted((Path(project_root)/'data'/('clean_'+category)/subject).rglob('clean_epochs_'+label+'_ICA_*.fif'))
        if not files:
            raise FileNotFoundError('No canonical '+lock+' clean FIF for '+subject)
        for path in files:
            ref=read_reference(path,subject,lock)
            recording=str(ref.metadata['recording'].iloc[0])
            if lock in records.setdefault(recording,{}):
                raise ValueError('Ambiguous duplicate canonical recording: '+recording+'/'+lock)
            keys=set(ref.metadata['trial_key'])
            if all_keys[lock]&keys:
                raise ValueError('Duplicate trial keys across recordings')
            all_keys[lock]|=keys
            records[recording][lock]=(path,ref)
    if any(set(refs)!=set(WINDOWS) for refs in records.values()):
        raise ValueError('Need both S1/S2 references for each recording')
    return records


def inspect_inputs(subject,category,*,project_root=PROJECT_ROOT,raw_root=None,ica_root=None):
    _validate_identity(subject,category)
    if not hasattr(mne.Epochs,'compute_tfr'):
        raise RuntimeError('MNE>=1.7 with Epochs.compute_tfr required; use tfr_env')
    project_root=Path(project_root)
    raw_root=Path(raw_root) if raw_root is not None else project_root/'data/eeg'
    ica_root=Path(ica_root) if ica_root is not None else project_root/'figures/preprocessing_dual'
    result=[]
    for recording,refs in sorted(reference_catalog(project_root,subject,category).items()):
        raw=find_source(raw_root,subject,recording,'raw');ica=find_source(ica_root,subject,recording,'ica')
        reader=mne.io.read_raw_brainvision if raw.suffix.lower()=='.vhdr' else mne.io.read_raw_fif
        header=reader(raw,preload=False,verbose=False)
        native_sfreq=float(header.info['sfreq']);header.close()
        validate_acquisition_grid(native_sfreq)
        result.append(dict(subject=subject,category=category,recording=recording,raw=str(raw),ica=str(ica),
            native_sfreq=native_sfreq,
            references={lock:dict(path=str(path),n_trials=len(ref),n_channels=len(ref.ch_names)) for lock,(path,ref) in refs.items()}))
    return result


def run_subject(subject,category,*,project_root=PROJECT_ROOT,raw_root=None,ica_root=None,
                n_jobs=4,batch_size=16,plot_channels=True,overwrite=False):
    _validate_identity(subject,category)
    project_root=Path(project_root)
    raw_root=Path(raw_root) if raw_root is not None else project_root/'data/eeg'
    ica_root=Path(ica_root) if ica_root is not None else project_root/'figures/preprocessing_dual'
    root=project_root/'results'/('tfr_raw_power_'+category)/subject
    figroot=project_root/'figures'/('tfr_raw_power_'+category)/subject
    if not isinstance(n_jobs,int) or n_jobs<1 or not isinstance(batch_size,int) or batch_size<1:
        raise ValueError('n_jobs/batch_size must be positive integers')
    if not hasattr(mne.Epochs,'compute_tfr'):
        raise RuntimeError('MNE>=1.7 with Epochs.compute_tfr required; use tfr_env')
    state=dict(schema=SCHEMA,status='pending',subject=subject,category=category,config=config(),mne_version=mne.__version__)
    with publication_lock(project_root,category):
        if root.exists() and not overwrite:
            raise FileExistsError('Existing TFR output; use --overwrite deliberately: '+str(root))
        root.mkdir(parents=True,exist_ok=True)
        invalidate_group(project_root,category,subject+' recomputation started')
        for lock in WINDOWS:
            clear_publication(root/lock);clear_publication(figroot/lock)
        atomic_json(root/'status.json',state)
    try:
        records=reference_catalog(project_root,subject,category)
        summaries={};sources=[];record_log=[];reference_pipeline=None
        for recording,refs in sorted(records.items()):
            if set(refs)!=set(WINDOWS):
                raise ValueError('Need both S1/S2 references for recording '+recording)
            raw_path=find_source(raw_root,subject,recording,'raw')
            ica_path=find_source(ica_root,subject,recording,'ica')
            raw,pipeline,details,deps=reconstruct_raw(raw_path,ica_path,refs['s1'][1])
            if reference_pipeline is not None and json_text(pipeline)!=json_text(reference_pipeline):
                raise ValueError('Recording preprocessing configurations differ')
            reference_pipeline=pipeline;sources.extend(deps)
            for lock,(ref_path,ref) in refs.items():
                sources.append(fingerprint(ref_path))
                checked=verify_reconstruction(raw,ref,lock)
                epochs,drops=long_epochs(raw,ref,lock)
                out=root/lock;out.mkdir(parents=True,exist_ok=True)
                pd.DataFrame(drops,columns=['trial_key','reference_row','reason']).to_csv(out/(recording+'_drops.csv'),index=False)
                record_log.append(dict(recording=recording,lock=lock,n_kept=len(epochs),n_dropped=len(drops),
                    reconstruction=checked,ica=details))
                if not len(epochs):
                    continue
                array=None
                for start in range(0,len(epochs),batch_size):
                    values,times=compute_epoch_power(epochs[start:start+batch_size],WINDOWS[lock],n_jobs=n_jobs)
                    if array is None:
                        array=np.lib.format.open_memmap(out/(recording+'_power.npy'),mode='w+',dtype='float32',
                            shape=(len(epochs),len(epochs.ch_names),len(FREQS),len(times)))
                    if lock not in summaries:
                        summaries[lock]=dict(total=np.zeros(values.shape[1:],float),n_trials=0,
                            times=times,ch_names=np.array(epochs.ch_names),parts=[])
                    s=summaries[lock]
                    if not np.array_equal(times,s['times']) or epochs.ch_names!=s['ch_names'].tolist():
                        raise ValueError('Channel/time axes differ across recordings')
                    array[start:start+len(values)]=values
                    s['total']+=values.sum(axis=0);s['n_trials']+=len(values)
                    print(f'[TFR] {subject} {category} {recording} {lock}: {min(start+batch_size,len(epochs))}/{len(epochs)} trials',flush=True)
                array.flush();del array
                epochs.metadata.to_csv(out/(recording+'_trials.csv'),index=False)
                summaries[lock]['parts'].append(dict(recording=recording,n_trials=len(epochs),file=recording+'_power.npy'))
            del raw
        if set(summaries)!=set(WINDOWS):
            raise ValueError('No usable padded trials for at least one lock; inspect drop CSVs')
        check_unchanged(sources)
        for lock,s in summaries.items():
            payload=dict(schema=SCHEMA,status='done',subject=subject,category=category,lock=lock,
                mean_power=s['total']/s['n_trials'],n_trials=s['n_trials'],times=s['times'],ch_names=s['ch_names'],
                freqs=FREQS,n_cycles=N_CYCLES,average=False,use_fft=True,zero_mean=False,power_baseline_applied=False,
                config_json=json_text(config()),pipeline_json=json_text(reference_pipeline),mne_version=mne.__version__,
                parts_json=json_text(s['parts']),sources_json=json_text(sources))
            atomic_npz(root/lock/'mean_power.npz',payload)
            plot_power(payload['mean_power'],s['times'],s['ch_names'],f'{subject} | {category} | {lock.upper()}',figroot/lock,plot_channels)
        check_unchanged(sources)
        state.update(status='done',records=record_log,sources=sources,pipeline=reference_pipeline)
        with publication_lock(project_root,category):
            invalidate_group(project_root,category,subject+' recomputation completed; rerun group')
            atomic_json(root/'status.json',state)
        return state
    except BaseException as exc:
        for lock in WINDOWS:
            clear_publication(root/lock);clear_publication(figroot/lock)
        state.update(status='error',reason=type(exc).__name__+': '+str(exc))
        with publication_lock(project_root,category):
            atomic_json(root/'status.json',state)
        raise


def equal_subject_mean(items):
    if not items:
        raise ValueError('No completed subjects')
    return np.mean(np.stack([i['mean_power'] for i in items]),axis=0)


def read_subject_mean(project_root,subject,category,lock):
    root=Path(project_root)/'results'/('tfr_raw_power_'+category)/subject
    state=json.loads((root/'status.json').read_text(encoding='utf-8'))
    if any(state.get(k)!=v for k,v in dict(schema=SCHEMA,status='done',subject=subject,category=category).items()):
        raise ValueError('Subject status/identity is not done')
    path=root/lock/'mean_power.npz'
    data=path.read_bytes()
    with np.load(io.BytesIO(data),allow_pickle=False) as f:
        d={k:f[k] for k in f.files}
    for k,v in dict(schema=SCHEMA,status='done',subject=subject,category=category,lock=lock,
                    average=False,use_fft=True,zero_mean=False,power_baseline_applied=False).items():
        if d[k].item()!=v:
            raise ValueError('Incompatible '+k)
    if json.loads(d['config_json'].item())!=json.loads(json_text(config())):
        raise ValueError('Different TFR parameters')
    if not np.array_equal(d['freqs'],FREQS) or not np.array_equal(d['n_cycles'],N_CYCLES):
        raise ValueError('Different frequency/cycle grid')
    mean=d['mean_power'];times=d['times'];names=d['ch_names']
    window=WINDOWS[lock]
    expected_times=np.arange(round(window[0]*OUTPUT_SFREQ),round(window[1]*OUTPUT_SFREQ)+1)/OUTPUT_SFREQ
    if (mean.shape!=(len(names),15,len(times)) or not np.isfinite(mean).all() or np.any(mean<0)
            or names.ndim!=1 or len(names)<1 or names.dtype.kind not in 'US' or len(set(names))!=len(names) or times.ndim!=1 or len(times)<2
            or not np.isfinite(times).all() or not np.allclose(np.diff(times),1/OUTPUT_SFREQ,atol=1e-8,rtol=0)
            or d['n_trials'].ndim!=0 or d['n_trials'].item()<1):
        raise ValueError('Invalid subject power/axes/count')
    if times.shape!=expected_times.shape or not np.allclose(times,expected_times,rtol=0,atol=1e-8):
        raise ValueError('Wrong display time window')
    parts=json.loads(d['parts_json'].item())
    if sum(p['n_trials'] for p in parts)!=d['n_trials'].item():
        raise ValueError('Part counts disagree')
    for part in parts:
        p=root/lock/part['file']
        if p.parent!=root/lock or Path(part['file']).name!=part['file']:
            raise ValueError('Invalid power part path')
        values=np.load(p,mmap_mode='r',allow_pickle=False)
        if values.shape!=(part['n_trials'],)+mean.shape or values.dtype!=np.float32:
            raise ValueError('Missing/incompatible trial archive')
        del values
    d.update(source_file=str(path),source_sha256=hashlib.sha256(data).hexdigest())
    return d


def _run_group(category,subjects,*,project_root=PROJECT_ROOT,plot_channels=True):
    _validate_identity('sub1',category)
    if not subjects or len(set(subjects))!=len(subjects):
        raise ValueError('Declare a nonempty unique cohort')
    for s in subjects:
        _validate_identity(s,category)
    project_root=Path(project_root)
    root=project_root/'results'/('group_tfr_raw_power_'+category)
    figroot=project_root/'figures'/('group_tfr_raw_power_'+category)
    root.mkdir(parents=True,exist_ok=True)
    (root/'subjects.csv').unlink(missing_ok=True)
    for lock in WINDOWS:
        clear_publication(root/lock);clear_publication(figroot/lock)
    state=dict(schema=SCHEMA,status='pending',category=category,subjects=subjects)
    atomic_json(root/'status.json',state)
    rows=[];all_sources=[]
    try:
        for lock in WINDOWS:
            items=[]
            for subject in subjects:
                try:
                    d=read_subject_mean(project_root,subject,category,lock)
                    if items and (any(not np.array_equal(d[k],items[0][k]) for k in ('ch_names','times','freqs','n_cycles'))
                            or any(d[k].item()!=items[0][k].item() for k in ('pipeline_json','mne_version'))):
                        raise ValueError('Mixed channel/time/filter/MNE configuration')
                    items.append(d);rows.append(dict(subject=subject,lock=lock,status='included',n_trials=d['n_trials'].item(),reason=''))
                except Exception as exc:
                    rows.append(dict(subject=subject,lock=lock,status='error',reason=str(exc)))
            pd.DataFrame(rows).to_csv(root/'subjects.csv',index=False)
            if any(r['status']=='error' for r in rows):
                raise ValueError('Declared cohort incomplete/incompatible; see subjects.csv')
            mean=equal_subject_mean(items);ref=items[0]
            sources=[dict(subject=s,path=d['source_file'],sha256=d['source_sha256']) for s,d in zip(subjects,items)]
            all_sources.extend(sources)
            out=root/lock;out.mkdir(parents=True,exist_ok=True)
            atomic_npz(out/'mean_power.npz',dict(schema=SCHEMA,status='done',category=category,lock=lock,subjects=np.array(subjects),
                n_subjects=len(subjects),n_trials_per_subject=np.array([d['n_trials'].item() for d in items]),
                mean_power=mean,times=ref['times'],freqs=FREQS,n_cycles=N_CYCLES,ch_names=ref['ch_names'],
                average=False,power_baseline_applied=False,config_json=ref['config_json'],
                weighting='equal subject; trials first averaged within subject',sources_json=json_text(sources)))
            plot_power(mean,ref['times'],ref['ch_names'],f'{category} | {lock.upper()} | n={len(subjects)} subjects',figroot/lock,plot_channels)
        if any(hashlib.sha256(Path(s['path']).read_bytes()).hexdigest()!=s['sha256'] for s in all_sources):
            raise ValueError('Subject means changed during group generation')
        state.update(status='done',sources=all_sources)
        atomic_json(root/'status.json',state)
        return state
    except BaseException as exc:
        for lock in WINDOWS:
            clear_publication(root/lock);clear_publication(figroot/lock)
        state.update(status='error',reason=type(exc).__name__+': '+str(exc))
        atomic_json(root/'status.json',state)
        raise


def run_group(category,subjects,*,project_root=PROJECT_ROOT,plot_channels=True):
    with publication_lock(project_root,category):
        return _run_group(category,subjects,project_root=project_root,plot_channels=plot_channels)
