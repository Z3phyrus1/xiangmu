import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

import mne
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def load():
    spec=importlib.util.spec_from_file_location('test_tfr_common',ROOT/'tfr_common.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


class PowerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=load()

    def test_real_compute_tfr_keeps_trials_and_exact_parameters(self):
        info=mne.create_info(['Cz','Pz'],100.,'eeg')
        times=np.arange(301)/100.-1.5
        x=np.sin(2*np.pi*10*times)*1e-6
        data=np.array([[x,x*.5],[x*2,-x]])
        epochs=mne.EpochsArray(data,info,tmin=-1.5,baseline=None,verbose=False)
        with patch.object(epochs,'compute_tfr',wraps=epochs.compute_tfr) as call:
            power,t=self.m.compute_epoch_power(epochs,(-.5,.3),n_jobs=1)
        kw=call.call_args.kwargs
        self.assertEqual(kw['method'],'morlet');self.assertFalse(kw['average'])
        self.assertFalse(kw['return_itc']);self.assertFalse(kw['zero_mean']);self.assertTrue(kw['use_fft'])
        np.testing.assert_array_equal(kw['freqs'],np.arange(2,31,2))
        np.testing.assert_array_equal(kw['n_cycles'],np.arange(2,31,2))
        self.assertNotIn('tmin',kw);self.assertNotIn('tmax',kw)
        self.assertEqual(power.shape,(2,2,15,81))
        np.testing.assert_allclose(t[[0,-1]],[-.5,.3])
        self.assertEqual(np.arange(2,31,2)[power.mean(axis=(0,1,3)).argmax()],10)
        # Squared voltage scaling and opposing phases survive trial-wise power.
        np.testing.assert_allclose(power[1,0],power[0,0]*4,rtol=1e-12,atol=1e-28)
        np.testing.assert_allclose(power[1,1],power[0,0],rtol=1e-12,atol=1e-28)

    def test_short_or_edge_contaminated_epochs_are_rejected(self):
        info=mne.create_info(['Cz'],100.,'eeg')
        for n,tmin in [(73,-.42),(151,-1.2),(201,-1.)]:
            e=mne.EpochsArray(np.zeros((1,1,n)),info,tmin=tmin,baseline=None,verbose=False)
            with self.subTest(n=n),self.assertRaisesRegex(ValueError,'support|padding|wavelet'):
                self.m.compute_epoch_power(e,(-.42,.3) if n==73 else (-.5,.3),n_jobs=1)

    def test_group_subjects_have_equal_weight_not_trial_weight(self):
        a=dict(mean_power=np.ones((2,15,81)),n_trials=2)
        b=dict(mean_power=np.full((2,15,81),3.),n_trials=200)
        np.testing.assert_allclose(self.m.equal_subject_mean([a,b]),2.)

    def test_native_sampling_grid_is_explicitly_validated(self):
        self.m.validate_acquisition_grid(1000.)
        with self.assertRaisesRegex(ValueError,'sampling grid'):
            self.m.validate_acquisition_grid(512.)

    def test_brainvision_marker_file_is_fingerprinted(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            header=root/'record.vhdr'
            header.write_text('Brain Vision Data Exchange Header File Version 1.0\n[Common Infos]\n'
                'Codepage=UTF-8\nDataFile=payload.eeg\nMarkerFile=events_custom.vmrk\n',encoding='utf-8')
            (root/'payload.eeg').write_bytes(b'raw data')
            marker=root/'events_custom.vmrk';marker.write_bytes(b'event A')
            sources=self.m.brainvision_sources(header)
            self.assertEqual({Path(s['path']).name for s in sources},{'record.vhdr','payload.eeg','events_custom.vmrk'})
            self.assertIn('sha256',next(s for s in sources if s['path']==str(marker.resolve())))
            marker.write_bytes(b'event B')
            with self.assertRaisesRegex(ValueError,'changed'):
                self.m.check_unchanged(sources)


def make_recording(root,subject='sub1',category='discrete',sfreq=100.):
    names=['Cz','Pz','Oz']
    info=mne.create_info(names,sfreq,'eeg').set_montage('standard_1020')
    rng=np.random.RandomState(31);t=np.arange(round(22*sfreq))/sfreq
    x=np.array([np.sin(2*np.pi*f*t)*1e-5 for f in (6,10,18)])+rng.normal(0,1e-6,(3,len(t)))
    raw=mne.io.RawArray(x,info,verbose=False)
    recording=subject+'_sess1'
    s1=np.rint(np.array([4.,10.,16.])*sfreq).astype(int);s2=s1+round(1.2*sfreq)
    raw.set_annotations(mne.Annotations(np.r_[s1,s2]/sfreq,np.zeros(6),['Stimulus/S 11']*3+['Stimulus/S 22']*3))
    rawfolder=Path(root)/'data/eeg'/subject;rawfolder.mkdir(parents=True)
    raw.save(rawfolder/(recording+'-raw.fif'),overwrite=True,verbose=False)
    filtered=raw.copy()
    notch=np.arange(50.,251.,50.);notch=notch[notch<sfreq/2.-1.]
    if len(notch):
        filtered.notch_filter(notch,verbose=False)
    filtered.filter(1.,30.,verbose=False).set_eeg_reference('average',projection=False,verbose=False)
    ica=mne.preprocessing.ICA(n_components=2,method='fastica',random_state=2,max_iter=1000)
    ica.fit(filtered,verbose=False);ica.exclude=[0]
    icafolder=Path(root)/'figures/preprocessing_dual'/subject/recording;icafolder.mkdir(parents=True)
    ica.save(icafolder/(recording+'-ica.fif'),overwrite=True,verbose=False)
    (icafolder/'ica_decisions.json').write_text(json.dumps(dict(analysis_highpass_hz=1.,analysis_lowpass_hz=30.,
        bad_channels=[],applied_exclude=[0])))
    cleaned=ica.apply(filtered.copy(),verbose=False)
    folder=Path(root)/'data'/('clean_'+category)/subject;folder.mkdir(parents=True)
    md=pd.DataFrame(dict(subject=subject,recording=recording,session=1,trial_id=np.arange(3),
        trial_key=[f'{subject}:sess1:{recording}:{i}' for i in range(3)],s1_sample=s1,s2_sample=s2,
        s1_code=11,s2_code=22,s1b_applied=False))
    for lock,samples,code,window,label in [('s1',s1,11,(-1.2,.3),'task1'),('s2',s2,22,(-.42,.3),'task2')]:
        events=np.c_[samples,np.zeros(3,int),np.full(3,code)]
        epochs=mne.Epochs(cleaned,events,event_id={label:code},tmin=window[0],tmax=window[1],
            baseline=None,detrend=None,proj=False,metadata=md.assign(lock=lock),preload=True,verbose=False)
        epochs.save(folder/f'clean_epochs_{label}_ICA_{subject}_{recording}-epo.fif',overwrite=True,verbose=False)
    return recording


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=load()

    def test_raw_ica_reconstruction_and_batched_trial_archive(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);recording=make_recording(root)
            result=self.m.run_subject('sub1','discrete',project_root=root,n_jobs=1,batch_size=2,plot_channels=False)
            self.assertEqual(result['status'],'done')
            for lock,nt in [('s1',81),('s2',73)]:
                out=root/'results/tfr_raw_power_discrete/sub1'/lock
                with np.load(out/'mean_power.npz',allow_pickle=False) as f:
                    self.assertEqual(f['mean_power'].shape,(3,15,nt))
                    self.assertEqual(f['n_trials'].item(),3)
                    self.assertFalse(f['average'].item());self.assertFalse(f['power_baseline_applied'].item())
                    power=np.load(out/(recording+'_power.npy'),mmap_mode='r')
                    self.assertEqual(power.shape,(3,3,15,nt))
                    np.testing.assert_allclose(power.mean(axis=0),f['mean_power'],rtol=2e-6,atol=1e-25)
                    del power
                self.assertEqual(len(pd.read_csv(out/(recording+'_trials.csv'))),3)
            self.assertEqual(json.loads((root/'results/tfr_raw_power_discrete/sub1/status.json').read_text())['status'],'done')
            with self.assertRaises(FileExistsError):
                self.m.run_subject('sub1','discrete',project_root=root,n_jobs=1)

    def test_changed_ica_exclusions_reject_false_reconstruction(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);recording=make_recording(root)
            folder=root/'figures/preprocessing_dual/sub1'/recording
            path=folder/(recording+'-ica.fif')
            ica=mne.preprocessing.read_ica(path,verbose=False);ica.exclude=[]
            ica.save(path,overwrite=True,verbose=False)
            with self.assertRaisesRegex(ValueError,'ICA|exclude|reconstruct'):
                self.m.run_subject('sub1','discrete',project_root=root,n_jobs=1,plot_channels=False)
            self.assertEqual(json.loads((root/'results/tfr_raw_power_discrete/sub1/status.json').read_text())['status'],'error')

    def test_native_1000_hz_preflight_padding_drops_and_channel_figures(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);recording=make_recording(root,sfreq=1000.)
            path=root/'data/eeg/sub1'/(recording+'-raw.fif')
            raw=mne.io.read_raw_fif(path,preload=True,verbose=False)
            # Only the extended S1 padding overlaps this annotation; the saved
            # canonical short epochs remain valid and must still reproduce.
            raw.set_annotations(raw.annotations+mne.Annotations([2.71],[.02],['BAD_padding']))
            raw.save(path,overwrite=True,verbose=False)
            inspected=self.m.inspect_inputs('sub1','discrete',project_root=root)
            self.assertEqual(inspected[0]['native_sfreq'],1000.)
            self.assertFalse((root/'results/tfr_raw_power_discrete').exists())
            result=self.m.run_subject('sub1','discrete',project_root=root,n_jobs=1,batch_size=2,plot_channels=True)
            self.assertEqual(result['status'],'done')
            for lock,count in [('s1',2),('s2',3)]:
                out=root/'results/tfr_raw_power_discrete/sub1'/lock
                with np.load(out/'mean_power.npz',allow_pickle=False) as f:
                    self.assertEqual(f['n_trials'].item(),count)
                self.assertEqual(len(list((root/'figures/tfr_raw_power_discrete/sub1'/lock/'channels').glob('*.png'))),3)
            drops=pd.read_csv(root/'results/tfr_raw_power_discrete/sub1/s1'/(recording+'_drops.csv'))
            self.assertEqual(len(drops),1)
            self.assertIn('BAD_padding',drops['reason'].iloc[0])

    def test_marker_dependency_is_used_by_raw_reconstruction(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);recording=make_recording(root)
            folder=root/'data/eeg/sub1';header=folder/(recording+'.vhdr')
            header.write_text('Brain Vision Data Exchange Header File Version 1.0\n[Common Infos]\n'
                'Codepage=UTF-8\nDataFile=payload.eeg\nMarkerFile=events_custom.vmrk\n',encoding='utf-8')
            (folder/'payload.eeg').write_bytes(b'placeholder binary')
            marker=folder/'events_custom.vmrk';marker.write_bytes(b'placeholder marker')
            raw=mne.io.read_raw_fif(folder/(recording+'-raw.fif'),preload=True,verbose=False)
            ica=root/'figures/preprocessing_dual/sub1'/recording/(recording+'-ica.fif')
            ref=self.m.read_reference(root/'data/clean_discrete/sub1'/f'clean_epochs_task1_ICA_sub1_{recording}-epo.fif','sub1','s1')
            ref.load_data()
            with patch.object(mne.io,'read_raw_brainvision',return_value=raw):
                _,_,_,sources=self.m.reconstruct_raw(header,ica,ref)
            self.assertTrue(any(s['path']==str(marker.resolve()) and 'sha256' in s for s in sources))
            del ref,raw

    def test_unique_source_lookup_refuses_duplicates(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            for folder in ('a','b'):
                p=root/'sub1'/folder;p.mkdir(parents=True)
                (p/'sub1_sess1-ica.fif').write_bytes(b'not needed for discovery')
            with self.assertRaisesRegex(ValueError,'unique|ambiguous|one'):
                self.m.find_source(root,'sub1','sub1_sess1','ica')

    def test_subject_failure_invalidates_old_category_group(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            group=root/'results/group_tfr_raw_power_discrete'
            figures=root/'figures/group_tfr_raw_power_discrete/s1'
            group.mkdir(parents=True);figures.mkdir(parents=True)
            (group/'status.json').write_text(json.dumps(dict(schema=self.m.SCHEMA,status='done')))
            old=figures/'overview.png';old.write_bytes(b'old plot')
            with self.assertRaises(FileNotFoundError):
                self.m.run_subject('sub1','discrete',project_root=root,n_jobs=1,plot_channels=False)
            self.assertFalse(old.exists())
            self.assertEqual(json.loads((group/'status.json').read_text())['status'],'stale')

    def test_missing_manifest_invalidates_old_group(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            group=root/'results/group_tfr_raw_power_discrete'
            figures=root/'figures/group_tfr_raw_power_discrete/s1'
            group.mkdir(parents=True);figures.mkdir(parents=True)
            (group/'status.json').write_text(json.dumps(dict(schema=self.m.SCHEMA,status='done')))
            old=figures/'overview.png';old.write_bytes(b'old plot')
            spec=importlib.util.spec_from_file_location('tfr_group_entry',ROOT/'2.0.group_tfr.py')
            entry=importlib.util.module_from_spec(spec)
            with patch.dict(sys.modules,{'tfr_common':self.m}):
                spec.loader.exec_module(entry)
            self.assertEqual(entry.main(['--category','discrete','--project-root',str(root)]),1)
            self.assertFalse(old.exists())
            self.assertEqual(json.loads((group/'status.json').read_text())['status'],'error')

    def test_generator_emits_custom_python_shell_and_separate_cohorts(self):
        spec=importlib.util.spec_from_file_location('tfr_generator_test',ROOT/'1.1.generate_jobs_tfr.py')
        generator=importlib.util.module_from_spec(spec);spec.loader.exec_module(generator)
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            for category in ('discrete','nondiscrete'):
                out=generator.generate(category,['sub1','sub2'],root/category)
                self.assertEqual(len(list(out.glob('tfr_sub*.py'))),2)
                self.assertEqual(len(list(out.glob('proc_sub*.sh'))),2)
                self.assertTrue((out/'tfr_common.py').exists())
                for shell in out.glob('proc_sub*.sh'):
                    text=shell.read_text()
                    self.assertTrue(text.startswith('#!/bin/bash -l\n'))
                    self.assertIn('/envs/tfr_env',text)
                manifest=json.loads((out/'subjects.json').read_text())
                self.assertEqual(manifest['category'],category)
                self.assertEqual(manifest['subjects'],['sub1','sub2'])
                with self.assertRaises(FileExistsError):
                    generator.generate(category,['sub1'],out)

    def test_project_root_override_does_not_keep_old_default_raw_paths(self):
        spec=importlib.util.spec_from_file_location('tfr_single_entry',ROOT/'1.0.single_subject_tfr.py')
        entry=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,{'tfr_common':self.m}):
            spec.loader.exec_module(entry)
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            with patch.object(entry,'run_subject',return_value={}) as run:
                entry.main(['--project-root',str(root)])
            self.assertIn(run.call_args.kwargs['raw_root'],(None,root/'data/eeg'))
            self.assertIn(run.call_args.kwargs['ica_root'],(None,root/'figures/preprocessing_dual'))

    def test_subject_waits_for_category_publication_lock(self):
        import threading
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);started=threading.Event();failures=[]
            def run():
                started.set()
                try:
                    self.m.run_subject('sub1','discrete',project_root=root,n_jobs=1,plot_channels=False)
                except FileNotFoundError:
                    pass
                except BaseException as exc:
                    failures.append(exc)
            worker=threading.Thread(target=run)
            with self.m.publication_lock(root,'discrete'):
                worker.start();self.assertTrue(started.wait(2));worker.join(.2)
                self.assertTrue(worker.is_alive())
                self.assertFalse((root/'results/tfr_raw_power_discrete/sub1/status.json').exists())
            worker.join(10)
            self.assertFalse(worker.is_alive());self.assertEqual(failures,[])


def write_mean(m,root,subject,category,value,n_trials):
    base=Path(root)/'results'/('tfr_raw_power_'+category)/subject
    base.mkdir(parents=True)
    m.atomic_json(base/'status.json',dict(schema=m.SCHEMA,status='done',subject=subject,category=category))
    for lock,window in m.WINDOWS.items():
        out=base/lock;out.mkdir()
        times=np.arange(round(window[0]*100),round(window[1]*100)+1)/100.
        shape=(2,15,len(times))
        np.save(out/'record_power.npy',np.full((n_trials,)+shape,value,dtype=np.float32))
        m.atomic_npz(out/'mean_power.npz',dict(schema=m.SCHEMA,status='done',subject=subject,category=category,lock=lock,
            mean_power=np.full(shape,value),times=times,ch_names=np.array(['Cz','Pz']),freqs=m.FREQS,n_cycles=m.N_CYCLES,
            average=False,use_fft=True,zero_mean=False,power_baseline_applied=False,n_trials=n_trials,
            config_json=m.json_text(m.config()),pipeline_json='{}',mne_version=mne.__version__,
            parts_json=m.json_text([dict(file='record_power.npy',recording='record',n_trials=n_trials)])))


class GroupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=load()

    def test_real_group_exports_equal_subject_power(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            write_mean(self.m,root,'sub1','discrete',1e-12,2)
            write_mean(self.m,root,'sub2','discrete',3e-12,20)
            self.m.run_group('discrete',['sub1','sub2'],project_root=root,plot_channels=False)
            for lock in self.m.WINDOWS:
                with np.load(root/'results/group_tfr_raw_power_discrete'/lock/'mean_power.npz',allow_pickle=False) as f:
                    np.testing.assert_allclose(f['mean_power'],2e-12)
                    np.testing.assert_array_equal(f['n_trials_per_subject'],[2,20])

    def test_wrong_shared_time_window_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);write_mean(self.m,root,'sub1','discrete',1e-12,2)
            path=root/'results/tfr_raw_power_discrete/sub1/s1/mean_power.npz'
            with np.load(path,allow_pickle=False) as f:
                d={k:f[k] for k in f.files}
            d['times']=d['times']+.01
            self.m.atomic_npz(path,d)
            with self.assertRaises(ValueError):
                self.m.run_group('discrete',['sub1'],project_root=root,plot_channels=False)

    def test_failed_subject_cannot_silently_shrink_declared_cohort(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);write_mean(self.m,root,'sub1','discrete',1e-12,2)
            with self.assertRaises(ValueError):
                self.m.run_group('discrete',['sub1','sub2'],project_root=root,plot_channels=False)
            fig=root/'figures/group_tfr_raw_power_discrete/s1/overview.png'
            self.assertFalse(fig.exists())


if __name__=='__main__':
    unittest.main()
