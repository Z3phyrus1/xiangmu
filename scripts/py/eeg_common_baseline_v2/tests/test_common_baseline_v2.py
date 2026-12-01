"""Real MNE tests for the common S1 baseline storage/reader contract."""
import importlib.util
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def core():
    spec = importlib.util.find_spec('eeg_baseline')
    assert spec is not None, 'Missing common-baseline implementation'
    import eeg_baseline
    return eeg_baseline


def epochs(keys=(0, 1, 2), tmin=-1.2, sfreq=100., channels=('Fz', 'Cz', 'Pz'), lock='s1'):
    n_times = int(round((.3 - tmin) * sfreq)) + 1
    data = np.random.default_rng(42).normal(size=(len(keys), len(channels), n_times)) * 1e-6
    events = np.column_stack([np.arange(len(keys)) * 1000 + 200, np.zeros(len(keys), int), np.ones(len(keys), int)])
    metadata = pd.DataFrame({'trial_id': keys, 'trial_key': [f'sub25:sess1:file:{i}' for i in keys],
                             'session': 1, 'recording': 'file', 'lock': lock})
    return mne.EpochsArray(data, mne.create_info(channels, sfreq, 'eeg'), events=events,
                           event_id={'left': 1}, tmin=tmin, baseline=None, metadata=metadata, verbose=False)


def attach(ep, source=None):
    c = core()
    source = epochs() if source is None else source
    return c.attach_baseline_metadata(ep, c.compute_s1_baseline(source, (-1.2, 0.)))


def test_direct_mean_preserves_data_until_requested_and_keeps_real_times():
    c = core(); source = epochs(); target = epochs(tmin=-.5, lock='r1')
    original = target.get_data().copy(); times = target.times.copy(); events = target.events.copy()
    tagged = attach(target, source)
    np.testing.assert_array_equal(tagged.get_data(), original)
    out = c.apply_analysis_baseline(tagged, (-1.2, 0.), copy=True)
    expected = original - source.copy().crop(-1.2, 0.).get_data().mean(-1, keepdims=True)
    np.testing.assert_allclose(out.get_data(), expected, rtol=0, atol=1e-18)
    np.testing.assert_array_equal(out.times, times)
    np.testing.assert_array_equal(out.events, events)
    np.testing.assert_array_equal(out.selection, target.selection)
    assert out.baseline is None  # No fictitious local baseline in MNE metadata.
    np.testing.assert_array_equal(tagged.get_data(), original)


def test_match_keys_not_row_numbers_and_reorder_channels():
    c = core(); source = epochs(); target = epochs(keys=(2, 0), tmin=-.42, lock='s2')
    target.reorder_channels(['Pz', 'Fz', 'Cz'])
    b = source.copy().crop(-1.2, 0.).get_data().mean(-1)
    original = target.get_data().copy()
    out = c.apply_analysis_baseline(attach(target, source), (-1.2, 0.))
    np.testing.assert_allclose(out.get_data(), original - b[[2, 0]][:, [2, 0, 1], None], atol=1e-18)


def test_repeated_correction_is_idempotent():
    c = core(); ep = attach(epochs(tmin=-.5, lock='r1'))
    c.apply_analysis_baseline(ep, (-1.2, 0.)); once = ep.get_data().copy()
    c.apply_analysis_baseline(ep, (-1.2, 0.))
    np.testing.assert_array_equal(ep.get_data(), once)


def test_none_remains_no_baseline_on_canonical_clean_file():
    c = core(); ep = attach(epochs(tmin=-.5, lock='r1')); original = ep.get_data().copy()
    c.apply_analysis_baseline(ep, None)
    np.testing.assert_array_equal(ep.get_data(), original)


def test_none_does_not_silently_undo_already_corrected_data():
    c = core(); ep = attach(epochs(tmin=-.5, lock='r1'))
    c.apply_analysis_baseline(ep, (-1.2, 0.))
    with pytest.raises(c.BaselineDataError, match='already'):
        c.apply_analysis_baseline(ep, None)


def test_missing_key_is_error_not_length_truncation():
    c = core()
    with pytest.raises(c.BaselineDataError, match='Missing'):
        attach(epochs(keys=(0, 3), tmin=-.5, lock='r1'), epochs())


def test_duplicate_keys_are_rejected():
    c = core()
    with pytest.raises(c.BaselineDataError, match='Duplicate'):
        c.compute_s1_baseline(epochs(keys=(0, 0)), (-1.2, 0.))


def test_old_files_refused_even_without_baseline_request():
    c = core()
    with pytest.raises(c.BaselineDataError, match='schema'):
        c.apply_analysis_baseline(epochs(tmin=-.5, lock='r1'), None)


def test_native_local_baseline_is_not_mistaken_for_common_baseline():
    c = core(); ep = attach(epochs(tmin=-.5, lock='r1'))
    ep.apply_baseline((-.2, 0.))
    with pytest.raises(c.BaselineDataError, match='local'):
        c.apply_analysis_baseline(ep, (-1.2, 0.))


def test_wrong_requested_window_is_rejected():
    c = core(); ep = attach(epochs(tmin=-.5, lock='r1'))
    with pytest.raises(c.BaselineDataError, match='window'):
        c.apply_analysis_baseline(ep, (-.2, 0.))


def test_fif_roundtrip_keeps_baseline_means_and_trial_keys(tmp_path):
    c = core(); source = epochs(); ep = attach(epochs(tmin=-.5, lock='r1'), source)
    path = tmp_path/'clean_epochs_response1_ICA_sub25_sess1-epo.fif'
    ep.save(path, fmt='double', verbose=False)
    reloaded = mne.read_epochs(path, preload=True, verbose=False)
    b = source.copy().crop(-1.2, 0.).get_data().mean(-1, keepdims=True)
    np.testing.assert_allclose(c.apply_analysis_baseline(reloaded, (-1.2, 0.)).get_data(), ep.get_data()-b, atol=1e-15)
    assert reloaded.metadata.trial_key.tolist() == ep.metadata.trial_key.tolist()


def test_channel_selection_before_baseline_is_safe():
    c = core(); ep = attach(epochs(tmin=-.5, lock='r1')).pick(['Cz', 'Fz'])
    c.apply_analysis_baseline(ep, (-1.2, 0.))
    assert ep.get_data().shape[1] == 2


def test_source_baseline_window_must_exist_in_full():
    c = core()
    with pytest.raises(c.BaselineDataError, match='window'):
        c.compute_s1_baseline(epochs(tmin=-.5), (-1.2, 0.))


def test_nonfinite_data_is_rejected():
    c = core(); source = epochs(); source._data[0, 0, 0] = np.nan
    with pytest.raises(c.BaselineDataError, match='finite'):
        c.compute_s1_baseline(source, (-1.2, 0.))


def test_metadata_schema_is_same_across_sessions_and_concat_works():
    c = core(); a = attach(epochs(tmin=-.5, lock='r1')); b = attach(epochs(tmin=-.5, lock='r1'))
    b.metadata['trial_key'] = b.metadata.trial_key.str.replace('sess1', 'sess2')
    b.metadata['session'] = 2
    joined = mne.concatenate_epochs([a, b], verbose=False)
    c.apply_analysis_baseline(joined, (-1.2, 0.))
    assert len(joined) == 6


def test_correct_concat_equivalence_without_an_artificial_time_axis():
    c = core(); source = epochs(); target = epochs(tmin=-.42, lock='s2')
    b = source.copy().crop(-1.2, 0.).get_data()
    x = target.get_data()
    joined = np.concatenate([b, x], axis=2)
    corrected = joined - joined[:, :, :b.shape[-1]].mean(-1, keepdims=True)
    out = c.apply_analysis_baseline(attach(target, source), (-1.2, 0.))
    np.testing.assert_allclose(out.get_data(), corrected[:, :, b.shape[-1]:], atol=1e-18)
