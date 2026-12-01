"""Load actual FIFs through the independent reader functions in user scripts."""
import ast
from pathlib import Path
import sys
import types
import mne
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import common_settings as CS
import utils
import eeg_baseline as B
from test_common_baseline_v2 import epochs, attach


def load_functions(filename, names):
    path = ROOT/'3.decoding'/filename
    nodes = [node for node in ast.parse(path.read_text('utf-8-sig')).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    ns = {'mne': mne, 'np': np, 'pd': pd, 'utils': utils, 'CS': CS,
          'read_epochs_checked': B.read_epochs_checked, 'apply_analysis_baseline': B.apply_analysis_baseline}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), ns)
    return types.SimpleNamespace(**ns)


@pytest.fixture
def fif(tmp_path):
    source = epochs(); target = epochs(tmin=-.5, lock='r1')
    path = tmp_path/'clean_epochs_response1_ICA_sub25_sess1-epo.fif'
    tagged = attach(target, source)
    tagged.save(path, fmt='double', verbose=False)
    return path, tagged


@pytest.mark.parametrize('filename', [
    '1.0.decoding.py', '8.0.server_single_subject_decoding_session_compare.py',
    '19.0.decoding_sliding_gateabs2.py', '20.0.server_single_subject_idi_c.py'])
def test_local_readers_use_stored_source_baseline(filename, fif):
    path, original = fif
    module = load_functions(filename, ['read_concat_epochs'])
    kwargs = {'baseline': (-1.2, 0.)}
    if filename.startswith('1.0'):
        kwargs['crop'] = (-.4, .2)
    else:
        kwargs.update(crop_tmin=-.4, crop_tmax=.2)
    got = module.read_concat_epochs([str(path)], **kwargs)
    expected = B.apply_analysis_baseline(original, (-1.2, 0.), copy=True).crop(-.4, .2)
    np.testing.assert_allclose(got.get_data(), expected.get_data(), atol=1e-15)
    assert got.metadata is not None
    assert got.metadata[B.APPLIED_COL].all()


def test_session_compare_reader_preserves_selection(fif):
    path, original = fif
    module = load_functions('6.0.server_single_subject_generalization_session_compare.py', ['read_one_session_epoch'])
    got, selection = module.read_one_session_epoch(path, 'r1')
    expected = B.apply_analysis_baseline(original, CS.LOCK_CONFIGS['r1']['baseline'], copy=True)
    expected.crop(*CS.LOCK_CONFIGS['r1']['crop']).resample(100., npad='auto')
    np.testing.assert_allclose(got.get_data(), expected.get_data(), atol=1e-15)
    np.testing.assert_array_equal(selection, original.selection)


def test_19_session_reader_uses_common_baseline(fif):
    path, original = fif
    module = load_functions('19.0.decoding_sliding_gateabs2.py', ['read_selected_epochs_by_session', 'validate_selected_session_lengths'])
    behavior = pd.DataFrame({'id_sess': ['25cl01']*3})
    got = module.read_selected_epochs_by_session([str(path)], behavior, ['25cl01'], baseline=(-1.2, 0.))
    expected = B.apply_analysis_baseline(original, (-1.2, 0.), copy=True)
    np.testing.assert_allclose(got.get_data(), expected.get_data(), atol=1e-15)


@pytest.mark.parametrize('filename', ['1.0.decoding.py','8.0.server_single_subject_decoding_session_compare.py',
                                     '19.0.decoding_sliding_gateabs2.py','20.0.server_single_subject_idi_c.py'])
def test_local_no_baseline_rejects_legacy_fif(filename, tmp_path):
    path = tmp_path/'old-epo.fif'; epochs(tmin=-.5, lock='r1').save(path, verbose=False)
    module = load_functions(filename, ['read_concat_epochs'])
    with pytest.raises(B.BaselineDataError, match='schema'):
        module.read_concat_epochs([str(path)], baseline=None)


def test_shared_reader_protects_modern_3_10_17_without_script_edits(fif):
    path, original = fif
    got = utils.read_concat_epochs([str(path)], baseline=(-1.2, 0.), crop_tmin=-.42, crop_tmax=.3, resample_hz=100)
    expected = B.apply_analysis_baseline(original, (-1.2, 0.), copy=True).crop(-.42, .3).resample(100)
    np.testing.assert_allclose(got.get_data(), expected.get_data(), atol=1e-15)


def test_none_and_common_mean_remain_different_without_changing_time_samples(fif):
    path, original = fif
    module = load_functions('20.0.server_single_subject_idi_c.py', ['read_concat_epochs'])
    a = module.read_concat_epochs([str(path)], baseline=None)
    b = module.read_concat_epochs([str(path)], baseline=(-1.2, 0.))
    np.testing.assert_allclose(a.get_data(), original.get_data(), atol=1e-15)
    assert not np.allclose(a.get_data(), b.get_data(), rtol=0, atol=1e-15)
    np.testing.assert_array_equal(a.times, b.times)


def test_group_baseline_metadata_remains_finite_not_none_or_nan():
    for lock in ['s1','r1','s2']:
        values = np.asarray(CS.LOCK_CONFIGS[lock]['baseline'], dtype=float)
        assert values.shape == (2,) and np.isfinite(values).all()
        np.testing.assert_array_equal(values, [-1.2, 0.])


def test_legacy_1_1_nan_filter_keeps_original_feature_rows():
    import textwrap
    path = ROOT/'3.decoding'/'1.1decoding_leftright.py'
    source = path.read_text('utf-8-sig')
    start = source.index('        idx_valid = ')
    end = source.index("        beh_keep['subject']", start)
    block = textwrap.dedent(source[start:end])
    ns = {'np': np, 'beh_keep': pd.DataFrame({'abs1': [1., 2.]}, index=[0, 2]),
          'eeg_mean': np.asarray([10., 20., 30.]), 'eeg_std': np.asarray([1., 2., 3.]),
          'eeg_rms': np.asarray([100., 200., 300.])}
    exec(compile(block, str(path), 'exec'), ns)
    np.testing.assert_array_equal(ns['eeg_mean_use'], [10., 30.])


def test_legacy_2_0_rejects_mismatched_lengths_instead_of_truncating():
    path = ROOT/'3.decoding'/'2.0.decoding_id.py'
    tree = ast.parse(path.read_text('utf-8-sig'))
    bad_assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == 'n_min' for t in node.targets)]
    assert not bad_assignments, 'Legacy decoding must not repair trial mismatches by truncating rows.'


def test_19_generator_copies_baseline_helper_to_isolated_job_folder(tmp_path):
    import importlib.util
    import subprocess
    filename = ROOT/'3.decoding'/'19.1.generate_sliding_gateabs2_generate.py'
    spec = importlib.util.spec_from_file_location('generator19_baseline_v2_test', filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.load_data = ('r1',)
    module.decode_type = ('acc1',)
    target = module.generate_subject_bundle(['sub25'], target_dir=tmp_path/'isolated_jobs')
    for shared in ['common_settings.py', 'utils.py', 'eeg_baseline.py']:
        assert (target/shared).is_file(), f'Generated jobs are missing runtime dependency: {shared}'
        assert (target/shared).read_bytes() == (ROOT/'3.decoding'/shared).read_bytes()
    result = subprocess.run([sys.executable, str(target/'decode_sub25_r1_acc1.py'), '--help'],
                            cwd=target, text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
