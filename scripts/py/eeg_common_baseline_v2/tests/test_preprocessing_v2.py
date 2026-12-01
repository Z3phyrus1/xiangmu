import importlib.util
from pathlib import Path
import sys
import mne
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def pipeline():
    path = ROOT/'preprocessing'/'2.0.preprocessing_aftersoto.py'
    text = path.read_text('utf-8-sig')
    assert 'def build_trial_table(' in text, 'Missing validated six-marker parser'
    spec = importlib.util.spec_from_file_location('preprocessing_v2_test', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def event_fixture():
    # Known onset/response codes; 15/25 are synthetic offset codes, NOT assumptions for real data.
    times = np.array([2, 2.3, 2.8, 3.22, 3.52, 4., 6., 6.3, 7.3, 7.72, 8.02, 9.])
    codes = np.array([11, 15, 1, 22, 25, 2, 12, 15, 2, 21, 25, 1])
    return np.column_stack([np.rint(times*1000).astype(int), np.zeros(12, int), codes])


def table(p, events=None):
    return p.build_trial_table(event_fixture() if events is None else events, 1000.,
                               {'right': 11, 'left': 12}, {'right': 22, 'left': 21},
                               'sub25', 1, 'sub25_sess1', idi=.42, tolerance=.05)


def test_marker_roles_and_variable_response_times():
    p = pipeline(); df = table(p)
    assert df.trial_id.tolist() == [0, 1]
    np.testing.assert_array_equal(df.r1_sample, [2800, 7300])
    np.testing.assert_allclose(df.idi_s, [.42, .42])
    assert df.trial_key.is_unique


def test_missing_marker_stops_not_truncates():
    p = pipeline()
    with pytest.raises(ValueError, match='six|6'):
        table(p, np.delete(event_fixture(), 4, axis=0))


def test_wrong_response_marker_stops():
    p = pipeline(); ev = event_fixture(); ev[2, 2] = 22
    with pytest.raises(ValueError, match='R1|r1'):
        table(p, ev)


def test_wrong_idi_stops():
    p = pipeline(); ev = event_fixture(); ev[3:6, 0] += 200
    with pytest.raises(ValueError, match='IDI|idi'):
        table(p, ev)


def test_marker_codec_ignores_only_explicit_system_annotations():
    p = pipeline()
    assert p.brainvision_marker_code('Stimulus/S 11') == 11
    assert p.brainvision_marker_code('Response/R  2') == 2
    assert p.brainvision_marker_code('New Segment/') is None
    assert p.brainvision_marker_code('SyncStatus/Sync On') is None
    with pytest.raises(ValueError, match='annotation'):
        p.brainvision_marker_code('Comment/Unexpected')


def test_extracted_epochs_keep_true_zero_and_original_trial_selection():
    p = pipeline(); df = table(p)
    raw = mne.io.RawArray(np.random.default_rng(1).normal(size=(3, 12000))*1e-6,
                         mne.create_info(['Fz', 'Cz', 'Pz'], 1000., 'eeg'), verbose=False)
    out = p.make_task_epochs(raw, df, {'right': 11, 'left': 12}, {'right': 22, 'left': 21})
    for lock, tmin in [('s1', -1.2), ('r1', -.5), ('s2', -.42), ('r2', -.5)]:
        ep = out[lock]
        np.testing.assert_allclose(ep.times[0], tmin)
        np.testing.assert_array_equal(ep.selection, [0, 1])
        assert ep.detrend is None
        assert ep.baseline is None
        assert ep.metadata.trial_key.tolist() == df.trial_key.tolist()
        np.testing.assert_array_equal(ep.events[:, 0], df[f'{lock}_sample'])
        for row in range(2):
            np.testing.assert_array_equal(ep.get_data()[row, :, ep.time_as_index(0)[0]], raw.get_data()[:, df[f'{lock}_sample'].iloc[row]])


def test_bad_annotation_never_silently_shifts_behavior_rows():
    p = pipeline(); df = table(p)
    raw = mne.io.RawArray(np.ones((3, 12000))*1e-6, mne.create_info(['Fz','Cz','Pz'], 1000., 'eeg'), verbose=False)
    raw.set_annotations(mne.Annotations([3.3], [.05], ['BAD_motion']))
    with pytest.raises(RuntimeError, match='dropped|Dropped|complete'):
        p.make_task_epochs(raw, df, {'right': 11, 'left': 12}, {'right': 22, 'left': 21})


def write_synthetic_brainvision(directory):
    sfreq = 200.
    channels = ['Fp1','Fp2','Fz','Cz','Pz','Oz','F3','F4']
    n = 6000
    rng = np.random.default_rng(5)
    t = np.arange(n)/sfreq
    sources = np.array([np.sin(2*np.pi*f*t) for f in [2.1,4.3,8.7,12.1,18.3,23.7,27.1]])
    data_uv = rng.normal(size=(8,7)) @ sources + rng.normal(scale=.4, size=(8,n))
    stem = 'sub25_sess1'
    data_uv.T.astype('<f4').tofile(directory/(stem+'.eeg'))
    header = ('Brain Vision Data Exchange Header File Version 1.0\n'
              '[Common Infos]\nCodepage=UTF-8\n'
              f'DataFile={stem}.eeg\nMarkerFile={stem}.vmrk\n'
              'DataFormat=BINARY\nDataOrientation=MULTIPLEXED\nNumberOfChannels=8\n'
              'SamplingInterval=5000\n[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n[Channel Infos]\n')
    header += ''.join(f'Ch{i+1}={name},,1,\u00b5V\n' for i,name in enumerate(channels))
    (directory/(stem+'.vhdr')).write_text(header, encoding='utf-8')
    times=[2.,2.3,2.8,3.22,3.52,4.,6.,6.3,7.3,7.72,8.02,9.]
    codes=[21,25,1,12,15,2,22,25,2,11,15,1]
    markers=('Brain Vision Data Exchange Marker File, Version 1.0\n'
             f'[Common Infos]\nCodepage=UTF-8\nDataFile={stem}.eeg\n'
             '[Marker Infos]\nMk1=New Segment,,1,1,0,20260101120000000000\n')
    for i,(time,code) in enumerate(zip(times,codes)):
        kind,letter=('Response','R') if i%6 in [2,5] else ('Stimulus','S')
        markers += f'Mk{i+2}={kind},{letter} {code},{round(time*sfreq)+1},1,0\n'
    (directory/(stem+'.vmrk')).write_text(markers, encoding='utf-8')
    return directory/(stem+'.vhdr')


def test_end_to_end_real_brainvision_ica_fif_and_legacy_logs(tmp_path, monkeypatch):
    import json
    import eeg_baseline as B
    p = pipeline()
    raw_file = write_synthetic_brainvision(tmp_path)
    monkeypatch.setattr(p.CS, 'filter_args', dict(p.CS.filter_args, n_jobs=1))
    monkeypatch.setattr(p.CS, 'ica_args', dict(p.CS.ica_args, max_iter=100))
    monkeypatch.setattr(p.CS, 'MANUAL_ICA_EXCLUDE', {'sub25_sess1': [0]})
    output = tmp_path/'clean'
    status = p.process_recording(raw_file, 'sub25', output, tmp_path/'figures',
                                 run_autoreject=False, make_plots=False)
    assert status['status'] == 'complete'
    assert status['n_trials'] == 2
    files = list(output.glob('clean_epochs_*-epo.fif'))
    assert len(files) == 4
    loaded = {lock: B.read_epochs_checked(output/name) for lock,name in status['clean_files'].items()}
    for lock, ep in loaded.items():
        assert not ep.metadata[B.APPLIED_COL].any()
        assert ep.selection.tolist() == [0, 1]
        assert ep.metadata.trial_id.tolist() == [0, 1]
        legacy_log = output/f'sub25_sub25_sess1_{p.LOCK_NAMES[lock]}_drop_log.csv'
        assert legacy_log.exists(), 'Legacy 1.1 reader still requires the original drop-log filename.'
        assert len(pd.read_csv(legacy_log)) == 2
    r1 = B.apply_analysis_baseline(loaded['r1'], (-1.2,0.), copy=True)
    s2 = B.apply_analysis_baseline(loaded['s2'], (-1.2,0.), copy=True)
    np.testing.assert_allclose(r1.copy().crop(0.,.3).get_data(), s2.copy().crop(-.42,-.12).get_data(), atol=1e-15)
    manifest = json.loads((output/'preprocessing_audit'/'sub25_sess1'/'manifest.json').read_text())
    assert manifest['canonical_clean_status'] == 'complete'
    assert manifest['ica_exclude'] == [0]
    assert (output/'preprocessing_audit'/'sub25_sess1'/'s1_baseline_mean.npz').exists()


def test_unspecified_offset_codes_are_not_invented_or_excluded():
    p = pipeline(); ev = event_fixture()
    # A hardware setup may reuse the onset code at offset. Six-event position
    # plus timing, not an unsupported code assumption, must distinguish them.
    ev[1, 2] = ev[0, 2]
    ev[4, 2] = ev[3, 2]
    assert len(table(p, ev)) == 2
