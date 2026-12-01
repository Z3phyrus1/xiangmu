"""Single authoritative bank of shared utility implementations.

This is an AST source bank, not an import-time runtime wrapper.
Render profile-specific standalone files before use.
Scientific definitions and intentionally different profile values are retained.
"""

from io import StringIO
from pathlib import Path
import glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedShuffleSplit
import os
import numpy as np
import mne
import common_settings as CS
from eeg_baseline import SCHEMA as PREPROCESSING_SCHEMA, BaselineDataError, compute_s1_baseline, attach_baseline_metadata, apply_analysis_baseline, validate_common_epochs, read_epochs_checked, save_baseline_bank
from mne.decoding import SlidingEstimator, cross_val_multiscore, Scaler, Vectorizer, LinearModel, GeneralizingEstimator
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
import pandas as pd
from sklearn.linear_model import LogisticRegression
from mne.decoding import get_coef
import re

def get_session_number(filename):
    import re
    match = re.search('sess(\\d+)', filename)
    if match:
        return int(match.group(1))
    return None

def determine_event_id(subject, session_num):
    sub_num = int(subject.replace('sub', ''))
    if (sub_num + session_num) % 2 == 0:
        event_id_task1 = CS.event_id_line
        event_id_task2 = CS.event_id_dot
    else:
        event_id_task1 = CS.event_id_dot
        event_id_task2 = CS.event_id_line
    return {'task1': event_id_task1, 'task2': event_id_task2}

def brainvision_marker_code(description):
    """Convert BrainVision Stimulus/S and Response/R markers to integers."""
    text = str(description).strip()
    lower = text.lower()
    if lower.startswith(('new segment', 'bad', 'edge')):
        return None
    if lower == 'syncstatus/sync on':
        return None
    match = re.fullmatch('(?:Stimulus/S|Response/R)\\s*(\\d+)', text, re.I)
    if match is None:
        raise ValueError(f'Unsupported annotation: {description!r}')
    return int(match.group(1))

def build_trial_table(events, sfreq, event_id_task1, event_id_task2, subject, session_num, file_stem):
    """Strictly validate 6-marker trial identity/order and create trial IDs.

    Nominal timing is intentionally not used as an exclusion criterion here.
    Timing differences are handled later as descriptive QC.
    """
    events = np.asarray(events)
    if events.ndim != 2 or events.shape[1] != 3 or len(events) == 0:
        raise ValueError('events must be a non-empty (n_events, 3) array')
    if len(events) % CS.events_per_trial != 0:
        raise ValueError(f'{len(events)} markers cannot form complete {CS.events_per_trial}-marker trials')
    s1_codes = set(event_id_task1.values())
    s2_codes = set(event_id_task2.values())
    response_codes = set(CS.response_id.values())
    rows = []
    trial_blocks = events.reshape(-1, CS.events_per_trial, 3)
    for trial_id, block in enumerate(trial_blocks):
        samples = block[:, 0].astype(int)
        codes = block[:, 2].astype(int)
        for pos, allowed, name in [(0, s1_codes, 'S1'), (2, response_codes, 'R1'), (3, s2_codes, 'S2'), (5, response_codes, 'R2')]:
            if codes[pos] not in allowed:
                raise ValueError(f'Trial {trial_id}: {name} marker={codes[pos]}, expected {sorted(allowed)}')
        if np.any(np.diff(samples) <= 0):
            raise ValueError(f'Trial {trial_id}: marker samples must be strictly increasing; got {samples.tolist()}')
        expected_s1_offset = codes[0] + 6
        expected_s2_offset = codes[3] + 6
        if codes[1] != expected_s1_offset:
            raise ValueError(f'Trial {trial_id}: S1 offset marker={codes[1]}, expected {expected_s1_offset} for S1 marker {codes[0]}')
        if codes[4] != expected_s2_offset:
            raise ValueError(f'Trial {trial_id}: S2 offset marker={codes[4]}, expected {expected_s2_offset} for S2 marker {codes[3]}')
        s1_duration = (samples[1] - samples[0]) / sfreq
        r1_to_s2 = (samples[3] - samples[2]) / sfreq
        s2_duration = (samples[4] - samples[3]) / sfreq
        row = {'trial_id': trial_id, 'trial_key': f'{subject}:sess{session_num}:{file_stem}:{trial_id}', 'subject': subject, 'session': session_num, 'recording': file_stem, 'n_trials': len(trial_blocks), 's1_duration_s': s1_duration, 's1_offset_to_r1_s': (samples[2] - samples[1]) / sfreq, 'r1_to_s2_s': r1_to_s2, 'idi_s': r1_to_s2, 's2_duration_s': s2_duration, 's2_offset_to_r2_s': (samples[5] - samples[4]) / sfreq, 's1_to_r1_s': (samples[2] - samples[0]) / sfreq, 's2_to_r2_s': (samples[5] - samples[3]) / sfreq}
        for pos, name in enumerate(['s1', 's1off', 'r1', 's2', 's2off', 'r2']):
            row[f'{name}_sample'] = samples[pos]
            row[f'{name}_code'] = codes[pos]
        rows.append(row)
    trial_table = pd.DataFrame(rows)
    if len(trial_table) > 1:
        baseline_starts = trial_table['s1_sample'].to_numpy()[1:] + int(round(CS.S1_BASELINE_WINDOW[0] * sfreq))
        previous_r2 = trial_table['r2_sample'].to_numpy()[:-1]
        if np.any(baseline_starts < previous_r2):
            raise ValueError('S1 baseline overlaps the previous trial')
    return trial_table

def summarize_trial_timing(trial_table, expected_stimulus_duration=0.3, expected_r1_to_s2=0.42, tolerance=0.05):
    """Return session-level timing QC without rejecting trials by nominal timing.

    Marker identity/order is validated in ``build_trial_table``.  These timing
    values are descriptive QC only because display hardware/program timing can
    differ across acquisition batches.  ``r1_to_s2_s`` is deliberately named
    by the two observed markers; it is not assumed to be the pure experimental
    IDI.
    """
    metrics = [('s1_duration_s', 'S1 onset -> offset', expected_stimulus_duration), ('s1_offset_to_r1_s', 'S1 offset -> R1', np.nan), ('r1_to_s2_s', 'R1 marker -> S2 onset', expected_r1_to_s2), ('s2_duration_s', 'S2 onset -> offset', expected_stimulus_duration), ('s2_offset_to_r2_s', 'S2 offset -> R2', np.nan)]
    rows = []
    for metric, label, expected in metrics:
        if metric not in trial_table.columns:
            raise ValueError(f'trial_table missing timing column: {metric}')
        values = pd.to_numeric(trial_table[metric], errors='coerce').to_numpy(dtype=float)
        if len(values) == 0 or not np.all(np.isfinite(values)):
            raise ValueError(f'{metric} contains no finite timing values')
        if np.isfinite(expected):
            outside = np.abs(values - float(expected)) > float(tolerance)
            n_outside = int(outside.sum())
            warning = bool(n_outside > 0)
            tolerance_value = float(tolerance)
        else:
            n_outside = 0
            warning = False
            tolerance_value = np.nan
        rows.append({'metric': metric, 'label': label, 'n': int(len(values)), 'mean_s': float(np.mean(values)), 'std_s': float(np.std(values, ddof=1)) if len(values) > 1 else 0.0, 'min_s': float(np.min(values)), 'max_s': float(np.max(values)), 'expected_s': float(expected) if np.isfinite(expected) else np.nan, 'tolerance_s': tolerance_value, 'n_outside_tolerance': n_outside, 'outside_fraction': float(n_outside / len(values)), 'warning': warning})
    return pd.DataFrame(rows)

def print_timing_summary(summary):
    """Print session timing QC; warnings are informational, never fatal."""
    print('\n===== TIMING QC =====')
    for _, row in summary.iterrows():
        line = f"{row['label']}: mean={row['mean_s']:.4f}s, std={row['std_s']:.4f}s, min={row['min_s']:.4f}s, max={row['max_s']:.4f}s"
        if np.isfinite(row['expected_s']):
            line += f", nominal={row['expected_s']:.4f}s, outside={int(row['n_outside_tolerance'])}/{int(row['n'])}"
            if bool(row['warning']):
                line = '[WARN] ' + line
        print(line)

def run_ica_cleaning_raw(raw, figures_dir, file_stem, subject):
    """Fit one ICA to the whole recording and apply it once."""
    picks = mne.pick_types(raw.info, eeg=True, exclude='bads')
    cov = mne.compute_raw_covariance(raw, picks=picks, reject_by_annotation=True, verbose=False)
    ica = mne.preprocessing.ICA(noise_cov=cov, **CS.ica_args)
    ica.fit(raw, picks=picks, reject_by_annotation=True)
    eog_channels = [ch for ch in CS.ICA_EOG_CHANNELS if ch in raw.ch_names and ch not in raw.info['bads']]
    if len(eog_channels) == 0:
        raise ValueError('No available EOG proxy channels for ICA cleaning')
    eog_idx, _ = ica.find_bads_eog(raw, ch_name=eog_channels, threshold=CS.ICA_EOG_THRESHOLD, measure='correlation')
    muscle_idx, _ = ica.find_bads_muscle(raw, threshold=CS.ICA_MUSCLE_THRESHOLD)
    automatic_exclude = sorted(set(eog_idx + muscle_idx))
    manual_key = file_stem if file_stem in CS.MANUAL_ICA_EXCLUDE else subject
    ica.exclude = list(CS.MANUAL_ICA_EXCLUDE.get(manual_key, automatic_exclude))
    if len(ica.exclude) > 0:
        figures = ica.plot_properties(raw, picks=ica.exclude, show=False)
        for fig, idx in zip(figures, ica.exclude):
            fig.savefig(os.path.join(figures_dir, f'{file_stem}_ICA{idx}.png'), dpi=300, bbox_inches='tight')
    clean_raw = raw.copy()
    ica.apply(clean_raw)
    return (clean_raw, ica)

def make_one_epoch(raw, trial_table, lock, event_id, tmin, tmax):
    """Create one lock while preserving the original trial identity."""
    events = np.column_stack([trial_table[f'{lock}_sample'].to_numpy(dtype=int), np.zeros(len(trial_table), dtype=int), trial_table[f'{lock}_code'].to_numpy(dtype=int)])
    metadata = trial_table.copy()
    metadata['lock'] = lock
    epochs = mne.Epochs(raw, events=events, event_id=event_id, tmin=tmin, tmax=tmax, baseline=None, detrend=None, picks=mne.pick_types(raw.info, eeg=True), preload=True, proj=False, reject_by_annotation=True, metadata=metadata, on_missing='ignore', event_repeated='error', verbose=False)
    if not np.array_equal(epochs.selection, np.arange(len(trial_table))):
        raise RuntimeError(f'{lock}: some trials were dropped. Stop instead of shifting trial alignment.')
    return epochs

def make_task_epochs(raw, trial_table, event_id_task1, event_id_task2):
    """Return all four locks on their real time axes."""
    return {'s1': make_one_epoch(raw, trial_table, 's1', event_id_task1, CS.tmin_task1, CS.tmax_task1), 'r1': make_one_epoch(raw, trial_table, 'r1', CS.response_id, CS.tmin_response, CS.tmax_response), 's2': make_one_epoch(raw, trial_table, 's2', event_id_task2, CS.tmin_task2, CS.tmax_task2), 'r2': make_one_epoch(raw, trial_table, 'r2', CS.response_id, CS.tmin_response, CS.tmax_response)}

def save_clean_epochs(epochs, results_dir, task_name, subject, file_stem):
    """Save canonical clean epochs and the legacy alignment log."""
    fname = f'clean_epochs_{task_name}_ICA_{subject}_{file_stem}-epo.fif'
    epochs.save(os.path.join(results_dir, fname), overwrite=True)
    pd.DataFrame({'Subject': subject, 'File': file_stem, 'Task': task_name, 'Trial_ID': epochs.metadata['trial_id'], 'Status': 'OK', 'trial_key': epochs.metadata['trial_key'], 'schema': PREPROCESSING_SCHEMA}).to_csv(os.path.join(results_dir, f'{subject}_{file_stem}_{task_name}_drop_log.csv'), index=False)
    return fname

def plot_common_baseline_erp(epochs, event_id, figures_dir, session_num, task_name):
    """Plot a corrected copy without changing canonical clean data."""
    plot_epochs = apply_analysis_baseline(epochs, CS.S1_BASELINE_WINDOW, copy=True)
    plot_and_save_joint(plot_epochs, event_id, figures_dir, session_num, task_name)

def run_autoreject_branch(epochs, figures_dir, session_num, task_name, subject, file_stem, results_dir):
    """Optional secondary output; clean_epochs_* is never replaced."""
    ar_input = apply_analysis_baseline(epochs, CS.S1_BASELINE_WINDOW, copy=True)
    picks = mne.pick_types(ar_input.info, eeg=True)
    ar_epochs, reject_log = run_autoreject(ar_input, picks, figures_dir, session_num, task_name)
    base = f'{task_name}_ICA_{subject}_{file_stem}'
    ar_epochs.save(os.path.join(results_dir, f'AR_epochs_{base}-epo.fif'), overwrite=True)
    reject_log.save(os.path.join(results_dir, f'reject_log_{base}.npz'), overwrite=True)

def run_ica_cleaning(epochs, picks, figures_dir, session_num, task_name, threshold_eog=0.3, threshold_muscle=0.9):
    cov = mne.compute_covariance(epochs, tmin=epochs.tmin, tmax=epochs.tmax)
    ica = mne.preprocessing.ICA(noise_cov=cov, **CS.ica_args)
    ica.fit(epochs, picks=picks)
    eog_idx, _ = ica.find_bads_eog(epochs, ch_name=['Fp1', 'Fp2'], threshold=threshold_eog, measure='correlation')
    muscle_idx, _ = ica.find_bads_muscle(epochs, threshold=threshold_muscle)
    ica.exclude.extend(eog_idx + muscle_idx)
    ica.exclude = list(set(ica.exclude))
    if len(ica.exclude) > 0:
        figures = ica.plot_properties(epochs, picks=ica.exclude)
        for fig, idx in zip(figures, ica.exclude):
            fig.savefig(os.path.join(figures_dir, f'session{session_num}_{task_name}_ICA{idx}.png'), dpi=300, bbox_inches='tight')
    else:
        print(f'{task_name}: 本次没有需要排除的 ICA 成分，跳过成分可视化')
    clean_epochs = ica.apply(epochs)
    return clean_epochs

def run_autoreject(epochs, picks, figures_dir, session_num, task_name):
    from autoreject import AutoReject
    ar = AutoReject(picks=picks, **CS.autoreject_args)
    ar.fit(epochs)
    ar_epochs, reject_log = ar.transform(epochs, return_log=True)
    fig_reject = reject_log.plot('horizontal')
    fig_reject.savefig(os.path.join(figures_dir, f'session{session_num}_{task_name}_reject.png'), dpi=300, bbox_inches='tight')
    return (ar_epochs, reject_log)

def save_epochs(clean_epochs, ar_epochs, reject_log, results_dir, file_base):
    clean_epochs.save(os.path.join(results_dir, f'clean_epochs_{file_base}-epo.fif'), overwrite=True)
    ar_epochs.save(os.path.join(results_dir, f'AR_epochs_{file_base}-epo.fif'), overwrite=True)
    reject_log.save(os.path.join(results_dir, f'reject_log_{file_base}.npz'), overwrite=True)

def plot_and_save_joint(epochs, event_id, figures_dir, session_num, task_name):
    for key in event_id.keys():
        fig = epochs[key].average().plot_joint()
        fig.savefig(os.path.join(figures_dir, f'session{session_num}_{task_name}_clean_{key}.png'), dpi=300, bbox_inches='tight')

def concatenate_baseline(epochs_data, baseline_data):
    raise RuntimeError('Waveform baseline concatenation is disabled in v2. Use the updated preprocessing and utils.apply_analysis_baseline with trial metadata.')

def get_event_indices(events, events_per_trial, position, num_trials):
    indices = [trial_idx * events_per_trial + position for trial_idx in range(num_trials) if trial_idx * events_per_trial + position < len(events)]
    return indices

def compute_accuracy_from_epochs(epochs_task, epochs_response):
    task_events = epochs_task.events[:, 2]
    response_events = epochs_response.events[:, 2]
    if len(task_events) != len(response_events):
        print(f'[WARN] 事件数量不匹配! task: {len(task_events)}, response: {len(response_events)}')
    accuracy = np.array([1 if t % 10 == r % 10 else 0 for t, r in zip(task_events, response_events)])
    return accuracy

def plot_time_decoding(times, scores, title, save_path=None, chance_level=0.5):
    plt.figure(figsize=(10, 5))
    plt.plot(times, scores, label='Decoding score (AUC)', linewidth=2)
    plt.axhline(chance_level, color='k', linestyle='--', label='Chance level')
    plt.axvline(0, color='k', linestyle='-', label='Stimulus onset')
    plt.fill_between(times, chance_level, scores, where=scores > chance_level, alpha=0.3, color='green')
    plt.fill_between(times, chance_level, scores, where=scores < chance_level, alpha=0.3, color='red')
    plt.xlabel('Time (s)')
    plt.ylabel('AUC')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def save_preprocessing_log(subject, file_identifier, task_name, total_trials, ica_epochs, ar_epochs, output_dir):
    current_status = []
    if ica_epochs.drop_log is not None:
        for d in ica_epochs.drop_log:
            if len(d) == 0 or (len(d) == 1 and d[0] == 'IGNORED'):
                current_status.append('OK')
            else:
                current_status.append('Dropped_ICA')
    else:
        current_status = ['OK'] * len(ica_epochs)
    ok_indices = [i for i, s in enumerate(current_status) if s == 'OK']
    if ar_epochs.drop_log is not None:
        limit = min(len(ok_indices), len(ar_epochs.drop_log))
        for k in range(limit):
            original_idx = ok_indices[k]
            d = ar_epochs.drop_log[k]
            if len(d) > 0 and (not (len(d) == 1 and d[0] == 'IGNORED')):
                current_status[original_idx] = 'Dropped_AutoReject'
    df_log = pd.DataFrame({'Subject': subject, 'File': file_identifier, 'Task': task_name, 'Trial_ID': range(len(current_status)), 'Status': current_status})
    log_name = f'{subject}_{file_identifier}_{task_name}_drop_log.csv'
    df_log.to_csv(os.path.join(output_dir, log_name), index=False)
    print(f'  --> 日志已保存: {log_name}')

def plot_post_autoreject_erp(ar_epochs, event_id, figures_dir, session_num, task_name, subject, file_stem):
    """
    在 AutoReject 处理后绘制 ERP 图
    """
    print(f'  绘制 AutoReject 后 ERP 图...')
    post_ar_fig_dir = os.path.join(figures_dir, 'post_AutoReject_ERPs')
    if not os.path.exists(post_ar_fig_dir):
        os.makedirs(post_ar_fig_dir)
    epochs_copy = ar_epochs.copy()
    apply_analysis_baseline(epochs_copy, CS.S1_BASELINE_WINDOW)
    fig_erp = epochs_copy.plot_image(picks=['Fz', 'Cz', 'Pz', 'Oz'], combine='mean', show=False, title=f'{subject} {file_stem} Task{task_name} - AutoReject后 ERP')
    erp_fig_path = os.path.join(post_ar_fig_dir, f'{subject}_{file_stem}_{task_name}_POST_AR_ERP.png')
    fig_erp[0].savefig(erp_fig_path, dpi=300, bbox_inches='tight')
    print(f'    已保存:  {erp_fig_path}')
    evoked = epochs_copy.average()
    fig_all = evoked.plot(spatial_colors=True, show=False)
    fig_all.suptitle(f'{subject} {file_stem} Task{task_name} - AutoReject后 全通道 ERP', fontsize=14, fontweight='bold')
    all_fig_path = os.path.join(post_ar_fig_dir, f'{subject}_{file_stem}_{task_name}_POST_AR_allchannels.png')
    fig_all.savefig(all_fig_path, dpi=300, bbox_inches='tight')
    print(f'    已保存:  {all_fig_path}')
    fig_topo1 = evoked.plot_topomap(times='auto', show=False)
    fig_topo1.suptitle(f'{subject} {file_stem} Task{task_name} - AutoReject后 地形图（自动时间点）', fontsize=12, fontweight='bold')
    topo_fig_path1 = os.path.join(post_ar_fig_dir, f'{subject}_{file_stem}_{task_name}_POST_AR_topomap_auto.png')
    fig_topo1.savefig(topo_fig_path1, dpi=300, bbox_inches='tight')
    print(f'    已保存: {topo_fig_path1}')
    tmin, tmax = (epochs_copy.tmin, epochs_copy.tmax)
    n_times = 5
    times_equally_spaced = np.linspace(tmin + 0.1, tmax - 0.1, n_times)
    times_equally_spaced = times_equally_spaced[(times_equally_spaced >= tmin) & (times_equally_spaced <= tmax)]
    if len(times_equally_spaced) > 0:
        fig_topo2 = evoked.plot_topomap(times=times_equally_spaced, show=False)
        fig_topo2.suptitle(f'{subject} {file_stem} Task{task_name} - AutoReject后 地形图（等间隔时间点）', fontsize=12, fontweight='bold')
        topo_fig_path2 = os.path.join(post_ar_fig_dir, f'{subject}_{file_stem}_{task_name}_POST_AR_topomap_equally_spaced.png')
        fig_topo2.savefig(topo_fig_path2, dpi=300, bbox_inches='tight')
        print(f'    已保存: {topo_fig_path2}')
    if len(event_id) > 1:
        fig_compare, axes = plt.subplots(1, len(event_id), figsize=(15, 4))
        for idx, (key, _) in enumerate(event_id.items()):
            evoked_cond = epochs_copy[key].average()
            evoked_cond.plot(spatial_colors=True, show=False, axes=axes[idx] if len(event_id) > 1 else axes)
            axes[idx].set_title(f'{key}', fontweight='bold')
        fig_compare.suptitle(f'{subject} {file_stem} Task{task_name} - AutoReject后 条件对比', fontsize=14, fontweight='bold')
        compare_fig_path = os.path.join(post_ar_fig_dir, f'{subject}_{file_stem}_{task_name}_POST_AR_conditions.png')
        fig_compare.savefig(compare_fig_path, dpi=300, bbox_inches='tight')
        print(f'    已保存:  {compare_fig_path}')
    plt.close('all')
    return post_ar_fig_dir

def get_idsess_w_threshold(fit_par_path, sub_id):
    try:
        with open(fit_par_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        cleaned = ''.join([ln.replace('"', '') for ln in lines])
        df = pd.read_table(StringIO(cleaned), sep='\\s+', engine='python', dtype=str, keep_default_na=False)
        df = df.applymap(lambda x: x.strip() if isinstance(x, str) else x)
        df.columns = df.columns.str.strip()
        id_prefix = df['id'].astype(str).str.split('_').str[0]
        row = df[(df['model'] == 'sub2') & (id_prefix == str(int(sub_id)))]
        if row.empty:
            print(f'[DEBUG] 没有找到 model=sub2 且 id前缀={sub_id}')
            return None
        if 'w1' in row.columns:
            w_col = 'w1'
        elif 'w' in row.columns:
            w_col = 'w'
        else:
            print('[DEBUG] fit_par里没有 w1/w 列')
            return None
        w_str = row[w_col].iloc[0]
        if w_str in ['', 'NA', 'nan', 'NaN']:
            print(f'[DEBUG] 找到了行，但 {w_col} 是空/NA')
            return None
        return float(w_str)
    except Exception as e:
        print(f'[get_idsess_w_threshold ERROR] {e}')
        return None

def plot_temporal_generalization(scores, times_train, times_test, title, save_path, vmin=0.4, vmax=0.6):
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(scores, interpolation='lanczos', origin='lower', cmap='RdBu_r', extent=[times_test[0], times_test[-1], times_train[0], times_train[-1]], vmin=vmin, vmax=vmax, aspect='auto')
    ax.axhline(0, color='k', linestyle='-', linewidth=1)
    ax.axvline(0, color='k', linestyle='-', linewidth=1)
    ax.set_xlabel('Testing Time - Task2 Stimulus (s)', fontsize=12)
    ax.set_ylabel('Training Time - Task1 Response (s)', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    plt.colorbar(im, ax=ax, label='AUC')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'图形已保存至: {save_path}')
    plt.close()
    return fig

def plot_with_cluster_highlight(times, scores_mean, scores_sem, permutation_result, title, save_path=None, chance_level=0.5, alpha=0.05):
    if len(permutation_result) == 4:
        t_vals, clusters, cluster_p_vals, _ = permutation_result
    elif len(permutation_result) == 3:
        clusters, cluster_p_vals, _ = permutation_result
        t_vals = None
    else:
        raise ValueError('permutation_result 必须是长度 3 或 4 的 tuple')
    if clusters is None:
        clusters = []
    if cluster_p_vals is None:
        cluster_p_vals = np.array([])
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(times, scores_mean, color='C0', lw=2, label='AUC')
    ax.fill_between(times, scores_mean - scores_sem, scores_mean + scores_sem, color='C0', alpha=0.25, linewidth=0)
    ax.axhline(chance_level, color='k', linestyle='--', lw=1, label='Chance')
    ax.axvline(0, color='k', linestyle='-', lw=1, alpha=0.6)

    def _cluster_to_mask(clu, n_t):
        arr = np.asarray(clu)
        if arr.dtype == bool and arr.ndim == 1 and (arr.shape[0] == n_t):
            return arr.copy()
        if isinstance(clu, (tuple, list)):
            if len(clu) == 1:
                first = clu[0]
                if isinstance(first, slice):
                    m = np.zeros(n_t, dtype=bool)
                    m[first] = True
                    return m
                idx = np.asarray(first)
                if idx.ndim == 1 and np.issubdtype(idx.dtype, np.integer):
                    m = np.zeros(n_t, dtype=bool)
                    idx = idx[(idx >= 0) & (idx < n_t)]
                    m[idx] = True
                    return m
            try:
                idx_last = np.asarray(clu[-1])
                if idx_last.ndim == 1 and np.issubdtype(idx_last.dtype, np.integer):
                    m = np.zeros(n_t, dtype=bool)
                    idx_last = idx_last[(idx_last >= 0) & (idx_last < n_t)]
                    m[idx_last] = True
                    return m
            except Exception:
                pass
        return np.zeros(n_t, dtype=bool)
    n_times = len(times)
    sig_count = 0
    n_iter = min(len(clusters), len(cluster_p_vals))
    for i in range(n_iter):
        p_val = cluster_p_vals[i]
        if p_val < alpha:
            mask = _cluster_to_mask(clusters[i], n_times)
            if np.any(mask):
                ax.axvspan(times[mask][0], times[mask][-1], color='orange', alpha=0.25)
                sig_count += 1
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Decoding performance (AUC)')
    ax.set_title(title)
    ax.set_ylim(bottom=min(chance_level - 0.05, np.min(scores_mean - scores_sem) - 0.02))
    ax.legend(loc='best')
    ax.grid(alpha=0.2)
    print(f'[plot_with_cluster_highlight] total clusters={len(clusters)}, highlighted={sig_count}')
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'  图形已保存至: {save_path}')
    plt.close()

def plot_sliding_auc_with_sem(times, scores_mean, scores_sem, title, save_path=None, chance_level=0.5):
    """Plot one subject's mean AUC and SEM without inferential shading."""
    times = np.asarray(times, dtype=float)
    scores_mean = np.asarray(scores_mean, dtype=float)
    scores_sem = np.asarray(scores_sem, dtype=float)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(times, scores_mean, color='C0', lw=2, label='Mean AUC')
    ax.fill_between(times, scores_mean - scores_sem, scores_mean + scores_sem, color='C0', alpha=0.25, linewidth=0, label='SEM')
    ax.axhline(chance_level, color='k', linestyle='--', lw=1, label='Chance')
    ax.axvline(0, color='k', linestyle='-', lw=1, alpha=0.6)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Decoding performance (AUC)')
    ax.set_title(title)
    ax.legend(loc='best')
    ax.grid(alpha=0.2)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'  Figure saved to: {save_path}')
    plt.close(fig)

def read_concat(files, baseline, crop_tmin, crop_tmax):
    eps = [read_epochs_checked(f, verbose=False) for f in files]
    for e in eps:
        apply_analysis_baseline(e, baseline)
    epochs = mne.concatenate_epochs(eps)
    epochs.crop(crop_tmin, crop_tmax).resample(500)
    return epochs

def clean_column_names(df):
    df = df.copy()
    df.columns = df.columns.astype(str).str.replace('\ufeff', '', regex=False).str.strip().str.strip('"').str.strip("'").str.strip()
    return df

def read_table_auto(path):
    if not os.path.exists(path):
        raise RuntimeError(f'文件不存在: {os.path.abspath(path)}')
    attempts = [{'sep': ';', 'engine': 'python'}, {'sep': '\t', 'engine': 'python'}, {'sep': ',', 'engine': 'python'}, {'sep': '\\s+', 'engine': 'python'}]
    errors = []
    for kwargs in attempts:
        try:
            df = pd.read_csv(path, quotechar='"', **kwargs)
            df = clean_column_names(df)
            if df.shape[1] > 1:
                return df
        except Exception as e:
            errors.append((kwargs, repr(e)))
    raise RuntimeError(f'无法读取表格文件: {os.path.abspath(path)}\nerrors = {errors}')

def read_behavior(path):
    df = read_table_auto(path)
    required_cols = ['id', 'id_sess']
    missing = [c for c in required_cols if c not in df.columns]
    if len(missing) > 0:
        raise RuntimeError(f'behavior 表缺少必要列: {missing}\n当前列名: {df.columns.tolist()}')
    return df

def read_fit_par(path):
    if not os.path.exists(path):
        raise RuntimeError(f'fit_par 文件不存在: {os.path.abspath(path)}')
    df = pd.read_csv(path, sep='\\s+', engine='python', quotechar='"')
    df = clean_column_names(df)
    required_cols = ['model', 'id', 'w1']
    missing = [c for c in required_cols if c not in df.columns]
    if len(missing) > 0:
        raise RuntimeError(f'fit_par 文件缺少必要列: {missing}\n当前列名: {df.columns.tolist()}')
    df['model'] = df['model'].astype(str).str.strip().str.strip('"')
    df['id'] = pd.to_numeric(df['id'], errors='coerce')
    df['w1'] = pd.to_numeric(df['w1'], errors='coerce')
    return df

def get_subject_w1(df_fit_par, sub_id_int, model='sub2'):
    df_fit_par = clean_column_names(df_fit_par)
    for col in ['model', 'id', 'w1']:
        if col not in df_fit_par.columns:
            raise RuntimeError(f'fit_par 缺少必要列: {col}\n当前列名: {df_fit_par.columns.tolist()}')
    df_fit_par['model'] = df_fit_par['model'].astype(str).str.strip().str.strip('"')
    df_fit_par['id'] = pd.to_numeric(df_fit_par['id'], errors='coerce')
    df_fit_par['w1'] = pd.to_numeric(df_fit_par['w1'], errors='coerce')
    fit_sub = df_fit_par[(df_fit_par['id'] == int(sub_id_int)) & (df_fit_par['model'] == model)].copy()
    if fit_sub.empty:
        available = df_fit_par[df_fit_par['id'] == int(sub_id_int)][['model', 'id', 'w1']]
        raise RuntimeError(f'fit_par 中未找到 id={sub_id_int} 且 model=="{model}" 的 w1。\n该被试可用记录为:\n{available}')
    if not np.isfinite(fit_sub['w1'].to_numpy(dtype=float)).all():
        raise RuntimeError(f'fit_par 中 id={sub_id_int}, model=="{model}" 的 w1 存在 NaN 或非有限值。\n{fit_sub}')
    unique_w1 = fit_sub['w1'].drop_duplicates().values
    if len(unique_w1) != 1:
        raise RuntimeError(f'fit_par 中 id={sub_id_int}, model=="{model}" 对应多个不同 w1。\n{fit_sub}')
    return float(unique_w1[0])

def make_confidence_label(beh_aligned, w1, abs_col='abs1'):
    """Return high=1 iff abs1 >= w1; equality belongs to high confidence."""
    if abs_col not in beh_aligned.columns:
        raise RuntimeError(f'behavior 表中没有 {abs_col} 列，无法定义 confidence label。')
    try:
        threshold = float(w1)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('confidence w1 必须是有限数字。') from error
    if not np.isfinite(threshold):
        raise ValueError('confidence w1 必须是有限数字。')
    abs_values = pd.to_numeric(beh_aligned[abs_col], errors='coerce')
    if not np.isfinite(abs_values.to_numpy(dtype=float)).all():
        raise RuntimeError(f'behavior 表中 {abs_col} 存在 NaN、非数字或非有限值，无法定义 confidence label。')
    y_conf = (abs_values >= threshold).astype(int).values
    return (y_conf, abs_values.values)

def confidence_rule_polarity(rule):
    """Recognize only audited abs1/w1 rules, without rewriting source metadata.

    ``legacy_low_lt`` identifies the former low-positive coding even when old
    metadata called that class "high". Unknown rules never become compatible.
    """
    text = re.sub('\\s+', '', str(rule)).lower()
    suffix = re.search('\\(w1=([^()]*)\\)$', text)
    if suffix is not None:
        try:
            threshold = float(suffix.group(1))
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f'Invalid confidence w1 suffix: {rule!r}') from error
        if not np.isfinite(threshold):
            raise ValueError(f'Nonfinite confidence w1 suffix: {rule!r}')
        text = text[:suffix.start()]
    for threshold in ('w1', 'sub2.w1', 'subject_w1', 'fit_parfirstvalidsubjectw1', 'fit_par[model=="sub2"].w1', "fit_par[model=='sub2'].w1"):
        high_rules = {f'abs1>={threshold}', f'highconfidence=abs1>={threshold}', f'high=1ifabs1>={threshold};low=0ifabs1<{threshold}'}
        low_rules = {f'abs1<{threshold}', f'highconfidence=abs1<{threshold}', f'highconfidence={threshold}>abs1', f'high=1ifabs1<{threshold};low=0ifabs1>={threshold}', f'high=1if{threshold}>abs1;low=0if{threshold}<=abs1'}
        if text in high_rules:
            return 'high_ge'
        if text in low_rules:
            return 'legacy_low_lt'
    raise ValueError(f'Unknown confidence label rule: {rule!r}')

def confidence_auc_partition_rule(rule):
    """Describe the known unordered partition for *pure* ROC-AUC comparisons.

    This does not authorize reusing high/low subsets, probabilities, signed
    patterns, or mixed-target generalization, nor relabel an old model fit.
    Keep the original rule and polarity with each accepted source archive.
    """
    confidence_rule_polarity(rule)
    return 'abs1 < sub2.w1 | abs1 >= sub2.w1'

def get_behavior_binary_label(beh_aligned, col_name, label_name='binary label'):
    """Read and validate a 0/1 label column from an aligned behavior table."""
    if col_name not in beh_aligned.columns:
        raise RuntimeError(f'behavior 表中没有 {col_name} 列，无法定义 {label_name}。')
    y = pd.to_numeric(beh_aligned[col_name], errors='coerce')
    if y.isna().any():
        raise RuntimeError(f'behavior 表中 {col_name} 存在 NaN 或非数字值。')
    bad_vals = sorted(set(y.tolist()) - {0, 1})
    if len(bad_vals) > 0:
        raise RuntimeError(f'{col_name} 中存在非 0/1 标签: {bad_vals}。请先确认 behavior 表中的编码。')
    return y.astype(int).values

def get_behavior_accuracy_label(beh_aligned, col_name, label_name='accuracy'):
    """
    Accuracy label must come from behavior table.
    Do not use EEG events to infer accuracy in decoding scripts.
    """
    return get_behavior_binary_label(beh_aligned, col_name, label_name=f'{label_name} label')

def resolve_decoding_request(sub, load_data, decode_type, decode_method):
    """Validate the four user-facing decoding variables before data loading."""
    sub = str(sub)
    load_data = str(load_data).lower()
    decode_type = str(decode_type).lower()
    decode_method = str(decode_method).lower()
    if re.fullmatch('sub\\d+', sub) is None:
        raise ValueError(f'被试必须形如 sub18，收到 {sub!r}')
    if load_data not in CS.LOCK_CONFIGS:
        raise ValueError(f'load_data 必须是 {tuple(CS.LOCK_CONFIGS)}')
    if decode_type not in CS.VALID_DECODE_TYPES:
        raise ValueError(f'decode_type 必须是 {CS.VALID_DECODE_TYPES}')
    if decode_method not in CS.VALID_DECODE_METHODS:
        raise ValueError(f'decode_method 必须是 {CS.VALID_DECODE_METHODS}')
    if decode_type == 'c':
        raise NotImplementedError("decode_type='c' 尚未定义，已在加载 EEG 和拟合模型前停止")
    lock_config = dict(CS.LOCK_CONFIGS[load_data])
    if decode_type == 'acc':
        label_definition = lock_config['accuracy_column']
    elif decode_type in ('acc1', 'acc2'):
        label_definition = decode_type
        lock_config['accuracy_column'] = decode_type
    else:
        label_definition = CS.CONFIDENCE_LABEL_DEFINITION
    return {'sub': sub, 'load_data': load_data, 'decode_type': decode_type, 'decode_method': decode_method, 'label_definition': label_definition, 'preprocessing_schema': CS.PREPROCESSING_SCHEMA, 'baseline_source': 'S1 preparation', **({'confidence_label_schema': CS.CONFIDENCE_LABEL_SCHEMA, 'positive_class': 'high', 'positive_class_value': CS.CONFIDENCE_HIGH_VALUE, 'negative_class': 'low', 'negative_class_value': CS.CONFIDENCE_LOW_VALUE} if decode_type == 'w1' else {}), **lock_config}

def build_decoding_core_name(sub, load_data, decode_type, decode_method):
    """Return the stable prefix shared by all outputs from one decoding run."""
    return f'{sub}_{load_data}_{decode_type}_{decode_method}'

def select_sliding_label(behavior, request, w1=None):
    """Resolve the concrete sliding label and return it with a readable rule."""
    decode_type = request['decode_type']
    if decode_type in ('acc', 'acc1', 'acc2'):
        column = request['accuracy_column'] if decode_type == 'acc' else decode_type
        return (get_behavior_accuracy_label(behavior, column, column), column)
    if decode_type != 'w1':
        raise ValueError(f'不支持的 sliding decode_type: {decode_type!r}')
    if w1 is None or not np.isfinite(float(w1)):
        raise ValueError("decode_type='w1' 需要有效的 sub2.w1")
    w1 = float(w1)
    confidence_result = make_confidence_label(behavior, w1, abs_col='abs1')
    y_confidence = confidence_result[0] if isinstance(confidence_result, tuple) else confidence_result
    rule = f'{CS.CONFIDENCE_LABEL_DEFINITION} (w1={w1:g})'
    return (np.asarray(y_confidence, dtype=int), rule)

def save_standard_sliding_npz(path, result, request, metadata):
    """Save a sliding result with metadata required by group analyses."""
    protected = {'sub', 'load_data', 'decode_type', 'decode_method'}
    overlap = protected.intersection(metadata)
    if overlap:
        raise ValueError(f'metadata 不得覆盖核心字段: {sorted(overlap)}')
    scores_raw = np.asarray(result['scores_raw'])
    payload = {**metadata, **request, 'scores_raw': scores_raw, 'scores_mean': np.asarray(result.get('scores_mean', scores_raw.mean(axis=0))), 'times': np.asarray(result['times'])}
    if 'scores_sem' in result:
        payload['scores_sem'] = np.asarray(result['scores_sem'])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)

def _npz_scalar_text(bundle, key):
    if key not in bundle:
        raise ValueError(f'缺少元数据 {key}')
    values = np.asarray(bundle[key]).reshape(-1)
    if len(values) != 1:
        raise ValueError(f'元数据 {key} 必须是标量')
    return str(values[0])

def discover_standard_results(input_root, load_data, decode_type, decode_method, suffix):
    """Find one unambiguous, metadata-matching result per subject."""
    root = Path(input_root)
    pattern = f'sub*_{load_data}_{decode_type}_{decode_method}_{suffix}.npz'
    expected = {'load_data': load_data, 'decode_type': decode_type, 'decode_method': decode_method}
    grouped = {}
    rejected = {}
    for path in sorted(root.rglob(pattern)):
        try:
            with np.load(path, allow_pickle=False) as bundle:
                subject = _npz_scalar_text(bundle, 'sub')
                if path.name != f'{subject}_{load_data}_{decode_type}_{decode_method}_{suffix}.npz':
                    raise ValueError('filename and subject metadata disagree')
                if 'label_definition' in bundle:
                    label = _npz_scalar_text(bundle, 'label_definition')
                    expected_label = CS.LOCK_CONFIGS[load_data]['accuracy_column'] if decode_type == 'acc' else decode_type
                    if expected_label in ('acc1', 'acc2') and label != expected_label:
                        raise ValueError('label_definition disagrees with selected target')
                    if expected_label == 'w1':
                        polarity = confidence_rule_polarity(label)
                        auc_suffixes = ('scores', 'gateabs2_scores', 'early_scores', 'late_scores')
                        if suffix in auc_suffixes:
                            confidence_auc_partition_rule(label)
                        elif polarity != 'high_ge':
                            raise ValueError('legacy confidence polarity cannot supply directional results')
                elif decode_type == 'w1':
                    raise ValueError('missing confidence label_definition provenance')
                mismatches = [key for key, expected_value in expected.items() if _npz_scalar_text(bundle, key) != expected_value]
        except (OSError, ValueError, KeyError) as error:
            subject_match = re.search('(sub\\d+)', path.name)
            subject = subject_match.group(1) if subject_match else path.stem
            rejected[subject] = f'无法读取或验证结果: {error}'
            continue
        if mismatches:
            rejected[subject] = '元数据不匹配: ' + ', '.join(mismatches)
            continue
        grouped.setdefault(subject, []).append(path)

    def subject_number(item):
        match = re.search('\\d+', item[0])
        return int(match.group()) if match else float('inf')
    accepted = []
    for subject, paths in sorted(grouped.items(), key=subject_number):
        if len(paths) != 1:
            rejected[subject] = f'重复结果: {len(paths)} 个'
        elif subject not in rejected:
            accepted.append(paths[0])
    return (accepted, rejected)

def discover_specialized_results(input_root, suffix):
    """One exact specialized bundle per subject; duplicates never count twice."""
    grouped, rejected = ({}, {})
    for path in sorted(Path(input_root).rglob('sub*_' + suffix + '.npz')):
        match = re.fullmatch('(sub\\d+)_' + re.escape(suffix) + '\\.npz', path.name)
        if match:
            grouped.setdefault(match.group(1), []).append(path)
    accepted = []
    for subject, paths in sorted(grouped.items()):
        if len(paths) != 1:
            rejected[subject] = f'duplicate results: {len(paths)}'
            continue
        path = paths[0]
        try:
            with np.load(path, allow_pickle=False) as bundle:
                if _npz_scalar_text(bundle, 'subject') != subject:
                    raise ValueError('filename/subject metadata mismatch')
            accepted.append(path)
        except (OSError, ValueError, KeyError) as error:
            rejected[subject] = str(error)
    return (accepted, rejected)

def specialized_metadata(bundle, extra_keys):
    keys = ('preprocessing_schema', 'baseline', 'crop_r1', 'crop_s2', 'resample_hz', 'n_splits', 'test_size', 'random_state', *extra_keys)
    missing = [key for key in keys if key not in bundle]
    if missing:
        raise ValueError(f'missing analysis metadata: {missing}')
    if _npz_scalar_text(bundle, 'preprocessing_schema') != CS.PREPROCESSING_SCHEMA:
        raise ValueError('unsupported preprocessing schema')
    return {key: np.asarray(bundle[key]).copy() for key in keys}

def matching_metadata(left, right):
    return all((np.array_equal(left[key], right[key]) for key in left))

class TrialAlignmentError(RuntimeError):
    """Raised when EEG epoch provenance cannot prove trial alignment."""

def crop_generalization_epochs(epochs, window):
    """Reject incomplete requested windows instead of accepting MNE's truncation."""
    window = np.asarray(window, dtype=float)
    tol = 0.51 / float(epochs.info['sfreq'])
    if window.shape != (2,) or not np.isfinite(window).all() or window[0] >= window[1] or (window[0] < epochs.times[0] - tol) or (window[1] > epochs.times[-1] + tol):
        raise TrialAlignmentError(f'Requested window {window} outside epoch window [{epochs.times[0]}, {epochs.times[-1]}]')
    return epochs.crop(tmin=float(window[0]), tmax=float(window[1]))

def validate_generalization_pair(left, right, behavior, session):
    """Align matched v2 trial IDs to original within-session behavior row order."""
    if left.ch_names != right.ch_names or left.get_channel_types() != right.get_channel_types():
        raise TrialAlignmentError(f'{session}: r1/s2 channel names/order/types differ')
    block = behavior.copy().reset_index(drop=True)
    if {'block', 'trial'}.issubset(block.columns):
        keys = block[['block', 'trial']].apply(pd.to_numeric, errors='raise')
        rows = list(keys.itertuples(index=False, name=None))
        if keys.isna().any().any() or keys.duplicated().any() or rows != sorted(rows):
            raise TrialAlignmentError(f'{session}: duplicate/reordered behavior trials')
    selections, trial_keys = ([], [])
    for epochs, lock in ((left, 'r1'), (right, 's2')):
        md = epochs.metadata
        required = {'trial_id', 'trial_key', 'n_trials', 'recording'}
        if md is None or not required.issubset(md.columns):
            raise TrialAlignmentError(f'{session}: missing v2 trial provenance')
        if 'subject' in md and 'id' in block:
            subject_ids = pd.to_numeric(block['id'], errors='coerce')
            if subject_ids.isna().any() or subject_ids.nunique() != 1 or (not md['subject'].eq(f'sub{int(subject_ids.iloc[0])}').all()):
                raise TrialAlignmentError(f'{session}: EEG/behavior subject mismatch')
        if 'session' in md:
            number = re.fullmatch('(?:sess)?(\\d+)', str(session))
            if number is None or not pd.to_numeric(md['session'], errors='coerce').eq(int(number.group(1))).all():
                raise TrialAlignmentError(f'{session}: saved session metadata mismatch')
        ids = pd.to_numeric(md.trial_id, errors='coerce').to_numpy(dtype=float)
        if not len(ids) or not np.isfinite(ids).all() or np.any(ids != np.floor(ids)) or np.any(np.diff(ids) <= 0) or (ids.min() < 0) or (ids.max() >= len(block)):
            raise TrialAlignmentError(f'{session}: invalid/reordered trial_id')
        if not pd.to_numeric(md.n_trials, errors='coerce').eq(len(block)).all():
            raise TrialAlignmentError(f'{session}: original trial count differs from behavior')
        if md.recording.isna().any() or md.recording.nunique() != 1:
            raise TrialAlignmentError(f'{session}: ambiguous recording')
        if 'lock' in md and (not md['lock'].eq(lock).all()):
            raise TrialAlignmentError(f'{session}: wrong lock metadata, expected {lock}')
        keys = md.trial_key.astype(str).tolist()
        if md.trial_key.isna().any() or len(set(keys)) != len(keys) or any((not k.strip() for k in keys)):
            raise TrialAlignmentError(f'{session}: missing/duplicate trial_key')
        selections.append(ids.astype(int))
        trial_keys.append(keys)
    if not np.array_equal(*selections) or trial_keys[0] != trial_keys[1] or left.metadata.recording.iloc[0] != right.metadata.recording.iloc[0]:
        raise TrialAlignmentError(f'{session}: r1/s2 trial IDs/keys/recordings differ')
    aligned = block.iloc[selections[0]].copy()
    aligned['_behavior_session'] = str(session)
    aligned['_epoch_selection'] = selections[0]
    aligned['_epoch_trial_key'] = trial_keys[0]
    return aligned.reset_index(drop=True)

def read_generalization_pairs(r1_files, s2_files, behavior_blocks):
    """Read each session as a pair, never align concatenated arrays by length."""
    if not behavior_blocks or set(r1_files) != set(behavior_blocks) or set(s2_files) != set(behavior_blocks):
        raise TrialAlignmentError('Generalization session keys differ or are empty')
    r1_epochs, s2_epochs, aligned = ([], [], [])
    for session, block in behavior_blocks.items():
        left = read_epochs_checked(str(r1_files[session]), preload=True, verbose=False)
        right = read_epochs_checked(str(s2_files[session]), preload=True, verbose=False)
        aligned.append(validate_generalization_pair(left, right, block, session))
        for ep, lock in ((left, 'r1'), (right, 's2')):
            config = CS.LOCK_CONFIGS[lock]
            crop_generalization_epochs(ep, config['crop'])
            apply_analysis_baseline(ep, config['baseline'])
            ep.resample(config['resample_hz'])
        r1_epochs.append(left)
        s2_epochs.append(right)
    left = mne.concatenate_epochs(r1_epochs)
    right = mne.concatenate_epochs(s2_epochs)
    if left.metadata.trial_key.duplicated().any():
        raise TrialAlignmentError('Duplicate trial keys across sessions')
    return (left, right, pd.concat(aligned, ignore_index=True))

def generalization_result_metadata(left, right, cv_description):
    """Explicit pipeline identity, excluding subject-specific labels/trial counts."""
    out = dict(generalization_schema='paired-cross-stage-v1', preprocessing_schema=CS.PREPROCESSING_SCHEMA, alignment_method='v2_trial_id_behavior_row_order', train_lock='r1', test_lock='s2', label_accuracy='acc1', label_confidence=CS.CONFIDENCE_LABEL_DEFINITION, confidence_label_schema=CS.CONFIDENCE_LABEL_SCHEMA, correct_trials_rule='acc1 == 1', cv_description=cv_description, ch_names=np.asarray(left.ch_names))
    for ep, lock in ((left, 'r1'), (right, 's2')):
        out[lock + '_baseline'] = np.asarray(CS.LOCK_CONFIGS[lock]['baseline'])
        out[lock + '_crop'] = np.asarray(CS.LOCK_CONFIGS[lock]['crop'])
        out[lock + '_actual_window'] = ep.times[[0, -1]]
        out[lock + '_resample_hz'] = float(ep.info['sfreq'])
    return out

def validate_generalization_result(bundle, subject, session_set=None, *, allow_legacy_confidence_auc=False, confidence_target_used=True):
    """Validate identity/provenance; keep unverified legacy results separate."""
    for key, expected in (('subject', subject), ('session_set', session_set)):
        if expected is not None and key in bundle and (_npz_scalar_text(bundle, key) != expected):
            raise ValueError(f'{key} metadata differs from requested {expected}')
    keys = ('generalization_schema', 'preprocessing_schema', 'alignment_method', 'train_lock', 'test_lock', 'label_accuracy', 'label_confidence', 'correct_trials_rule', 'cv_description', 'ch_names', 'r1_baseline', 's2_baseline', 'r1_crop', 's2_crop', 'r1_actual_window', 's2_actual_window', 'r1_resample_hz', 's2_resample_hz', 'n_splits', 'test_size', 'random_state', 'confidence_rule', 'accuracy_rule_task1', 'accuracy_rule_task2', 'fit_par_model', 'confidence_label_schema')
    modern = 'generalization_schema' in bundle
    if modern:
        required = keys[:18] + ('subject',) + (('session_set',) if session_set else ())
        missing = [key for key in required if key not in bundle]
        if missing:
            raise ValueError(f'Missing generalization metadata: {missing}')
        for key, value in (('generalization_schema', 'paired-cross-stage-v1'), ('train_lock', 'r1'), ('test_lock', 's2'), ('label_accuracy', 'acc1'), ('correct_trials_rule', 'acc1 == 1')):
            if _npz_scalar_text(bundle, key) != value:
                raise ValueError(f'Unexpected {key}')
    warning = '' if modern else 'Legacy result: alignment/preprocessing provenance not fully verified; do not mix with new results.'
    if confidence_target_used and 'label_confidence' in bundle:
        polarity = confidence_rule_polarity(_npz_scalar_text(bundle, 'label_confidence'))
        if polarity != 'high_ge':
            if not allow_legacy_confidence_auc:
                raise ValueError('Legacy confidence polarity requires explicit pure-AUC compatibility')
            if 'confidence_rule' not in bundle:
                raise ValueError('Legacy confidence AUC requires confidence_rule provenance')
            if confidence_rule_polarity(_npz_scalar_text(bundle, 'confidence_rule')) != polarity:
                raise ValueError('Conflicting confidence label provenance')
            warning = (warning + ' Legacy low-positive confidence fit retained only for explicit pure-AUC use; original label provenance preserved.').strip()
    elif confidence_target_used and allow_legacy_confidence_auc:
        raise ValueError('Confidence AUC requires label_confidence provenance')
    return ({key: np.asarray(bundle[key]).copy() if key in bundle else np.asarray('__missing__') for key in keys}, warning)

def validate_generalization_matrix(matrix, train_times, test_times):
    for times in (train_times, test_times):
        if times.ndim != 1 or len(times) < 2 or (not np.isfinite(times).all()) or np.any(np.diff(times) <= 0):
            raise ValueError('Generalization times must be finite, increasing 1D arrays')
    if matrix.shape != (len(train_times), len(test_times)) or not np.isfinite(matrix).all() or np.any((matrix < 0) | (matrix > 1)):
        raise ValueError('Invalid generalization AUC matrix or time dimensions')

def align_paired_session_trials(behavior_blocks, r1_selections, s2_selections):
    """Align paired r1/s2 epochs to behavior from per-session selections."""
    behavior_keys = set(behavior_blocks)
    r1_keys = set(r1_selections)
    s2_keys = set(s2_selections)
    if behavior_keys != r1_keys or behavior_keys != s2_keys:
        raise TrialAlignmentError(f'session 键不一致: behavior={sorted(behavior_keys)}, r1={sorted(r1_keys)}, s2={sorted(s2_keys)}')
    aligned_blocks = []
    for session in sorted(behavior_keys):
        block = behavior_blocks[session].reset_index(drop=True)
        r1 = np.asarray(r1_selections[session], dtype=int)
        s2 = np.asarray(s2_selections[session], dtype=int)
        detail = f'behavior_trials={len(block)}, r1_selection={r1.tolist()}, s2_selection={s2.tolist()}'
        if r1.ndim != 1 or s2.ndim != 1 or len(np.unique(r1)) != len(r1) or (len(np.unique(s2)) != len(s2)):
            raise TrialAlignmentError(f'session {session}: selection 必须是一维且无重复; {detail}')
        if not np.array_equal(r1, s2):
            limit = min(len(r1), len(s2))
            unequal = np.flatnonzero(r1[:limit] != s2[:limit])
            first_difference = int(unequal[0]) if len(unequal) else limit
            raise TrialAlignmentError(f'session {session}: r1/s2 trial selection 不一致; first_difference={first_difference}; {detail}')
        if np.any(r1 < 0) or np.any(r1 >= len(block)):
            raise TrialAlignmentError(f'session {session}: selection 超出行为 trial 范围; {detail}')
        if len(r1) > 1 and np.any(np.diff(r1) <= 0):
            raise TrialAlignmentError(f'session {session}: trial selection 次序异常; {detail}')
        aligned = block.iloc[r1].copy()
        aligned['_behavior_session'] = session
        aligned['_epoch_selection'] = r1
        aligned_blocks.append(aligned)
    if not aligned_blocks:
        raise TrialAlignmentError('没有可对齐的 session')
    return pd.concat(aligned_blocks, ignore_index=True)

def read_selected_session_epochs(subject_dir, request, behavior_blocks, eeg_sessions):
    """Match each session using v2 trial IDs, then apply the saved S1 baseline."""
    if len(behavior_blocks) != len(eeg_sessions) or not behavior_blocks:
        raise TrialAlignmentError('behavior/EEG session counts differ or are empty')
    epoch_blocks, aligned_blocks = ([], [])
    candidates = list(Path(subject_dir).glob(request['epoch_pattern']))
    for block, session in zip(behavior_blocks, eeg_sessions):
        files = [path for path in candidates if file_has_exact_session(str(path), session)]
        if len(files) != 1:
            raise TrialAlignmentError(f"{session}: expected one {request['epoch_pattern']}, got {len(files)}")
        epochs = mne.read_epochs(str(files[0]), preload=True, verbose=False)
        md = epochs.metadata
        required = {'trial_id', 'trial_key', 'n_trials'}
        if md is None or not required.issubset(md.columns):
            raise TrialAlignmentError(f'{session}: missing v2 trial provenance {sorted(required)}')
        ids = pd.to_numeric(md['trial_id'], errors='coerce').to_numpy(dtype=float)
        if not np.isfinite(ids).all() or not np.equal(ids, np.floor(ids)).all() or len(ids) == 0 or np.any(np.diff(ids) <= 0):
            raise TrialAlignmentError(f'{session}: invalid/reordered trial_id')
        if not pd.to_numeric(md['n_trials'], errors='coerce').eq(len(block)).all():
            raise TrialAlignmentError(f'{session}: n_trials differs from behavior count {len(block)}')
        ids = ids.astype(int)
        if ids.min() < 0 or ids.max() >= len(block):
            raise TrialAlignmentError(f'{session}: trial_id outside behavior range')
        if 'recording' in md and md['recording'].nunique() != 1:
            raise TrialAlignmentError(f'{session}: mixed recordings in one session')
        block = block.copy().reset_index(drop=True)
        if {'block', 'trial'}.issubset(block.columns):
            keys = block[['block', 'trial']].apply(pd.to_numeric, errors='raise')
            if keys.duplicated().any() or list(keys.itertuples(index=False, name=None)) != sorted(keys.itertuples(index=False, name=None)):
                raise TrialAlignmentError(f'{session}: duplicate/reordered behavioral trials')
        selected = block.iloc[ids].copy()
        selected['_eeg_session'] = str(session)
        selected['_epoch_trial_id'] = ids
        selected['_epoch_trial_key'] = md['trial_key'].astype(str).to_numpy()
        apply_analysis_baseline(epochs, request['baseline'])
        aligned_blocks.append(selected)
        epoch_blocks.append(epochs)
    epochs = mne.concatenate_epochs(epoch_blocks)
    epochs.crop(tmin=request['crop'][0], tmax=request['crop'][1])
    epochs.resample(request['resample_hz'])
    return (epochs, pd.concat(aligned_blocks, ignore_index=True))

def load_selected_subject(subject, request, behavior_path=None, fit_par_path=None):
    """Load only the selected EEG family; accuracy has no fitted-model dependency."""
    subject_id = int(re.fullmatch('sub(\\d+)', subject).group(1))
    behavior_path = behavior_path or Path(CS.BEHAVIOR_DIR) / CS.BEHAVIOR_FILENAME
    frame = read_behavior(behavior_path)
    sessions = get_behavior_sessions_for_subject(frame, subject_id)
    behavior = get_behavior_blocks_by_sessions(frame, subject_id, sessions)
    blocks = [behavior.loc[behavior['id_sess'].astype(str) == str(s)].copy() for s in sessions]
    eeg_sessions = behavior_sessions_to_eeg_sessions(sessions)
    epochs, aligned = read_selected_session_epochs(Path(CS.CLEAN_EEG_ROOT) / subject, request, blocks, eeg_sessions)
    w1 = None
    if request['decode_type'] == 'w1':
        fit_par_path = fit_par_path or Path(CS.BEHAVIOR_DIR) / CS.FIT_PAR_FILENAME
        w1 = get_subject_w1(read_fit_par(fit_par_path), subject_id, model=CS.FIT_PAR_MODEL)
    return {'subject': subject, 'epochs': epochs, 'beh_aligned': aligned, 'w1': w1, 'behavior_sessions': sessions, 'keep_sessions': eeg_sessions}

def make_difficulty_label(beh_aligned, threshold=1.0, abs_col='abs1'):
    """
    Difficulty definition.

    hard = 1 if abs1 > threshold
    easy = 0 if abs1 <= threshold

    This is not confidence.
    """
    if abs_col not in beh_aligned.columns:
        raise RuntimeError(f'behavior 表中没有 {abs_col} 列，无法定义 difficulty label。')
    abs_values = pd.to_numeric(beh_aligned[abs_col], errors='coerce')
    if abs_values.isna().any():
        raise RuntimeError(f'behavior 表中 {abs_col} 存在 NaN 或非数字值，无法定义 difficulty label。')
    y_difficulty = (abs_values > threshold).astype(int).values
    return (y_difficulty, abs_values.values)

def print_label_counts(name, y, require_two_classes=True):
    y = np.asarray(y)
    vals, counts = np.unique(y, return_counts=True)
    print(f'\n{name} label counts:')
    for v, c in zip(vals, counts):
        print(f'  {v}: {c}')
    if require_two_classes and len(vals) < 2:
        raise RuntimeError(f'{name} 只有一个类别，无法计算 ROC-AUC。')
    return dict(zip(vals, counts))

def get_behavior_sessions_for_subject(df_pred, sub_id_int):
    for col in ['id', 'id_sess']:
        if col not in df_pred.columns:
            raise RuntimeError(f'behavior 表中没有 {col} 列。')
    df_sub = df_pred[df_pred['id'].astype(int) == int(sub_id_int)].copy()
    if df_sub.empty:
        raise RuntimeError(f'behavior 表中未找到 id={sub_id_int} 的数据。')
    return df_sub['id_sess'].astype(str).drop_duplicates().tolist()

def get_behavior_blocks_by_sessions(df_pred, sub_id_int, behavior_sessions):
    df_sub = df_pred[df_pred['id'].astype(int) == int(sub_id_int)].copy()
    if df_sub.empty:
        raise RuntimeError(f'behavior 表中未找到 id={sub_id_int} 的数据。')
    available_sessions = df_sub['id_sess'].astype(str).unique().tolist()
    missing = [sid for sid in behavior_sessions if sid not in available_sessions]
    if len(missing) > 0:
        raise RuntimeError(f'behavior 表中缺少这些 id_sess: {missing}')
    blocks = []
    for sid in behavior_sessions:
        block = df_sub[df_sub['id_sess'].astype(str) == str(sid)].copy()
        blocks.append(block)
    return pd.concat(blocks, axis=0, ignore_index=True)

def id_sess_to_eeg_sess(id_sess):
    sid = str(id_sess)
    m = re.search('(\\d+)$', sid)
    if m is None:
        raise RuntimeError(f'无法从 id_sess={sid} 中提取 session 编号。')
    return f'sess{int(m.group(1))}'

def behavior_sessions_to_eeg_sessions(behavior_sessions):
    return [id_sess_to_eeg_sess(sid) for sid in behavior_sessions]

def file_has_exact_session(fname, sess):
    base = os.path.basename(fname)
    pattern = f'(?<!\\d){re.escape(sess)}(?!\\d)'
    return re.search(pattern, base) is not None

def select_files_by_sessions(files, keep_sessions, name='EEG files', verbose=True):
    selected = []
    if verbose:
        print(f'\n{name}:')
        print(f'  all files found: {len(files)}')
        for f in sorted(files):
            print(f'    ALL: {os.path.basename(f)}')
    for sess in keep_sessions:
        matches = [f for f in files if file_has_exact_session(f, sess)]
        if len(matches) == 0:
            raise RuntimeError(f'{name}: 未找到 {sess} 对应的 EEG 文件。')
        if len(matches) > 1:
            if verbose:
                print(f'\n{name}: {sess} matched multiple files:')
                for f in matches:
                    print(f'  {os.path.basename(f)}')
            raise RuntimeError(f'{name}: {sess} 匹配到多个文件，请检查文件名。')
        selected.append(matches[0])
    if verbose:
        print(f'  selected files: {len(selected)}')
        for f in selected:
            print(f'    USE: {os.path.basename(f)}')
    return selected

def read_concat_epochs(files, baseline=None, crop_tmin=None, crop_tmax=None, resample_hz=None):
    epochs_list = [read_epochs_checked(f, verbose=False) for f in files]
    for ep in epochs_list:
        apply_analysis_baseline(ep, baseline)
    epochs = mne.concatenate_epochs(epochs_list)
    if crop_tmin is not None or crop_tmax is not None:
        epochs.crop(crop_tmin, crop_tmax)
    if resample_hz is not None:
        epochs.resample(resample_hz)
    return epochs

def get_selection_array(epochs):
    if hasattr(epochs, 'selection') and epochs.selection is not None:
        return np.asarray(epochs.selection)
    return None

def strict_length_check(**objects):
    lengths = {}
    for name, obj in objects.items():
        lengths[name] = len(obj)
    print('\n===== LENGTH CHECK =====')
    for k, v in lengths.items():
        print(f'  {k}: {v}')
    if len(set(lengths.values())) != 1:
        msg = '长度不一致，停止分析。\n'
        msg += '\n'.join([f'{k}: {v}' for k, v in lengths.items()])
        raise RuntimeError(msg)
    return lengths

def min_class_count(y):
    vals, counts = np.unique(np.asarray(y), return_counts=True)
    if len(vals) < 2:
        return 0
    return int(counts.min())

def make_fixed_logreg_classifier(random_state=12345, c_value=1.0, max_iter=3000):
    """Fast binary classifier for time-resolved outer-CV decoding.

    The regularization strength is fixed before the outer CV so that each
    time point/split does not launch another nested hyperparameter CV.
    """
    return make_pipeline(StandardScaler(), LogisticRegression(C=float(c_value), solver='liblinear', penalty='l1', class_weight='balanced', random_state=random_state, max_iter=max_iter))

def run_sliding_decoding_core(X, y, times, random_state=12345, test_size=0.2, n_splits=100, n_jobs=1):
    """Time-resolved ROC-AUC with outer CV only.

    Performance-critical design:
    - fixed-C LogisticRegression inside each outer split/time point
    - SlidingEstimator itself stays single-threaded
    - parallelism is applied across outer CV splits via cross_val_multiscore
    """
    print(f'X shape = {X.shape}')
    print(f'y length = {len(y)}')
    print_label_counts('decoding label', y)
    c_value = float(getattr(CS, 'DEFAULT_LOGREG_C', 1.0))
    outer_jobs = max(1, int(n_jobs))
    print(f'Using fixed LogisticRegression C = {c_value}')
    print(f'Outer CV parallel jobs = {outer_jobs}')
    clf = make_fixed_logreg_classifier(random_state=random_state, c_value=c_value, max_iter=getattr(CS, 'DEFAULT_MAX_ITER', 3000))
    slider = SlidingEstimator(clf, scoring='roc_auc', n_jobs=1, verbose=False)
    cv = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=random_state)
    scores = cross_val_multiscore(slider, X, y, cv=cv, n_jobs=outer_jobs, verbose=1)
    scores_mean = scores.mean(axis=0)
    scores_sem = scores.std(axis=0) / np.sqrt(scores.shape[0])
    return {'scores': scores, 'scores_mean': scores_mean, 'scores_sem': scores_sem, 'times': times, 'logreg_c': c_value, 'outer_cv_n_jobs': outer_jobs}

def run_generalization_core(X_train, y_train, X_test, y_test, n_jobs=-1):
    print_label_counts('train label', y_train)
    print_label_counts('test label', y_test)
    clf = make_pipeline(StandardScaler(), LogisticRegressionCV(solver='liblinear', class_weight='balanced', penalty='l1', Cs=np.logspace(-3, 3, 7), cv=5, scoring='roc_auc', max_iter=3000, n_jobs=1, verbose=0))
    gen = GeneralizingEstimator(clf, scoring='roc_auc', n_jobs=n_jobs, verbose=True)
    gen.fit(X_train, y_train)
    scores = gen.score(X_test, y_test)
    return scores

def discover_standard_results__preprocessing(input_root, load_data, decode_type, decode_method, suffix):
    """Find one unambiguous, metadata-matching result per subject."""
    root = Path(input_root)
    pattern = f'sub*_{load_data}_{decode_type}_{decode_method}_{suffix}.npz'
    expected = {'load_data': load_data, 'decode_type': decode_type, 'decode_method': decode_method}
    grouped = {}
    rejected = {}
    for path in sorted(root.rglob(pattern)):
        try:
            with np.load(path, allow_pickle=False) as bundle:
                subject = _npz_scalar_text(bundle, 'sub')
                if 'label_definition' in bundle:
                    label = _npz_scalar_text(bundle, 'label_definition')
                    expected_label = CS.LOCK_CONFIGS[load_data]['accuracy_column'] if decode_type == 'acc' else decode_type
                    if expected_label in ('acc1', 'acc2') and label != expected_label:
                        raise ValueError('label_definition disagrees with selected target')
                    if expected_label == 'w1':
                        polarity = confidence_rule_polarity(label)
                        auc_suffixes = ('scores', 'gateabs2_scores', 'early_scores', 'late_scores')
                        if suffix in auc_suffixes:
                            confidence_auc_partition_rule(label)
                        elif polarity != 'high_ge':
                            raise ValueError('legacy confidence polarity cannot supply directional results')
                elif decode_type == 'w1':
                    raise ValueError('missing confidence label_definition provenance')
                mismatches = [key for key, expected_value in expected.items() if _npz_scalar_text(bundle, key) != expected_value]
        except (OSError, ValueError, KeyError) as error:
            subject_match = re.search('(sub\\d+)', path.name)
            subject = subject_match.group(1) if subject_match else path.stem
            rejected[subject] = f'无法读取或验证结果: {error}'
            continue
        if mismatches:
            rejected[subject] = '元数据不匹配: ' + ', '.join(mismatches)
            continue
        grouped.setdefault(subject, []).append(path)

    def subject_number(item):
        match = re.search('\\d+', item[0])
        return int(match.group()) if match else float('inf')
    accepted = []
    for subject, paths in sorted(grouped.items(), key=subject_number):
        if len(paths) != 1:
            rejected[subject] = f'重复结果: {len(paths)} 个'
        else:
            accepted.append(paths[0])
    return (accepted, rejected)

def run_ica_cleaning__statistical_analysis(epochs, picks, figures_dir, session_num, task_name, threshold_eog=0.3, threshold_muscle=0.9):
    cov = mne.compute_covariance(epochs, tmin=epochs.tmin, tmax=epochs.tmax)
    ica = mne.preprocessing.ICA(noise_cov=cov, **CS.ica_args)
    ica.fit(epochs, picks=picks)
    eog_idx, _ = ica.find_bads_eog(epochs, ch_name=['Fp1', 'Fp2', 'AF7', 'AF3', 'AFz', 'AF4', 'AF8'], threshold=threshold_eog, measure='correlation')
    muscle_idx, _ = ica.find_bads_muscle(epochs, threshold=threshold_muscle)
    ica.exclude.extend(eog_idx + muscle_idx)
    ica.exclude = list(set(ica.exclude))
    if len(ica.exclude) > 0:
        figures = ica.plot_properties(epochs, picks=ica.exclude)
        for fig, idx in zip(figures, ica.exclude):
            fig.savefig(os.path.join(figures_dir, f'session{session_num}_{task_name}_ICA{idx}.png'), dpi=300, bbox_inches='tight')
    else:
        print(f'{task_name}: 本次没有需要排除的 ICA 成分，跳过成分可视化')
    clean_epochs = ica.apply(epochs)
    return clean_epochs

def run_autoreject__statistical_analysis(epochs, picks, figures_dir, session_num, task_name):
    ar = AutoReject(picks=picks, **CS.autoreject_args)
    ar.fit(epochs)
    ar_epochs, reject_log = ar.transform(epochs, return_log=True)
    fig_reject = reject_log.plot('horizontal')
    fig_reject.savefig(os.path.join(figures_dir, f'session{session_num}_{task_name}_reject.png'), dpi=300, bbox_inches='tight')
    return (ar_epochs, reject_log)

def concatenate_baseline__statistical_analysis(epochs_data, baseline_data):
    return np.concatenate([baseline_data, epochs_data], axis=2)

def get_accuracy_labels_for_epochs(epochs, raw_events, task='task1', events_per_trial=6):
    task1_accuracy, task2_accuracy = compute_accuracy_labels_from_raw_events(raw_events, events_per_trial)
    if task == 'task1':
        accuracy_list = task1_accuracy
    elif task == 'task2':
        accuracy_list = task2_accuracy
    else:
        raise ValueError(f'Unknown task: {task}')
    n_epochs = len(epochs)
    if len(accuracy_list) >= n_epochs:
        labels = np.array(accuracy_list[:n_epochs])
    else:
        labels = np.array(accuracy_list + [-1] * (n_epochs - len(accuracy_list)))
    return labels

def get_task2_lr_labels(epochs_task2):
    events = epochs_task2.events[:, -1]
    labels = np.array([0 if e % 10 == 1 else 1 for e in events])
    return labels

def get_lr_labels_from_events(epochs):
    events = epochs.events[:, -1]
    labels = np.array([0 if e % 10 == 1 else 1 for e in events])
    return labels

def filter_valid_samples(X, y):
    valid_mask = y != -1
    return (X[valid_mask], y[valid_mask])

def balance_classes(X, y, random_state=12345):
    np.random.seed(random_state)
    classes, counts = np.unique(y, return_counts=True)
    min_count = counts.min()
    indices = []
    for cls in classes:
        cls_indices = np.where(y == cls)[0]
        selected = np.random.choice(cls_indices, size=min_count, replace=False)
        indices.extend(selected)
    indices = np.array(sorted(indices))
    return (X[indices], y[indices])

def run_cv_decoding(X, y, epochs_info):
    sliding_estimator = make_sliding_estimator(epochs_info)
    cv = StratifiedKFold(n_splits=CS.decoding_args['n_splits'], shuffle=True, random_state=CS.decoding_args['random_state'])
    scores = cross_val_multiscore(sliding_estimator, X, y, cv=cv, n_jobs=CS.decoding_args['n_jobs'])
    return scores

def run_cross_task_decoding(X_train, y_train, X_test, y_test, epochs_info):
    sliding_estimator = make_sliding_estimator(epochs_info)
    sliding_estimator.fit(X_train, y_train)
    scores = sliding_estimator.score(X_test, y_test)
    return scores

def plot_time_decoding__statistical_analysis(times, scores, title, save_path=None, chance_level=0.5):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 5))
    plt.plot(times, scores, label='Decoding score (AUC)', linewidth=2)
    plt.axhline(chance_level, color='k', linestyle='--', label='Chance level')
    plt.axvline(0, color='k', linestyle='-', label='Stimulus onset')
    plt.fill_between(times, chance_level, scores, where=scores > chance_level, alpha=0.3, color='green')
    plt.fill_between(times, chance_level, scores, where=scores < chance_level, alpha=0.3, color='red')
    plt.xlabel('Time (s)')
    plt.ylabel('AUC')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_temporal_generalization__statistical_analysis(times_train, times_test, scores, title, save_path=None, vmin=0.3, vmax=0.7):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 8))
    im = plt.imshow(scores, interpolation='lanczos', origin='lower', extent=[times_test[0], times_test[-1], times_train[0], times_train[-1]], cmap='RdBu_r', vmin=vmin, vmax=vmax)
    plt.colorbar(im, label='AUC')
    plt.xlabel('Test time (s)')
    plt.ylabel('Train time (s)')
    plt.title(title)
    plt.axhline(0, color='k', linestyle='-')
    plt.axvline(0, color='k', linestyle='-')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def concatenate_baseline__remote(epochs_data, baseline_data):
    if baseline_data.shape[0] != epochs_data.shape[0]:
        n_min = min(baseline_data.shape[0], epochs_data.shape[0])
        print(f'[WARN] concatenate_baseline: baseline={baseline_data.shape[0]}, epochs={epochs_data.shape[0]} -> 截断到 {n_min}')
        baseline_data = baseline_data[:n_min]
        epochs_data = epochs_data[:n_min]
    if baseline_data.shape[1] != epochs_data.shape[1]:
        raise ValueError(f'通道数不一致: baseline={baseline_data.shape[1]}, epochs={epochs_data.shape[1]}')
    return np.concatenate([baseline_data, epochs_data], axis=2)

def plot_post_autoreject_erp__remote(ar_epochs, event_id, figures_dir, session_num, task_name, subject, file_stem):
    """
    在 AutoReject 处理后绘制 ERP 图
    """
    print(f'  绘制 AutoReject 后 ERP 图...')
    post_ar_fig_dir = os.path.join(figures_dir, 'post_AutoReject_ERPs')
    if not os.path.exists(post_ar_fig_dir):
        os.makedirs(post_ar_fig_dir)
    epochs_copy = ar_epochs.copy()
    epochs_copy.apply_baseline(CS.baseline_task1)
    fig_erp = epochs_copy.plot_image(picks=['Fz', 'Cz', 'Pz', 'Oz'], combine='mean', show=False, title=f'{subject} {file_stem} Task{task_name} - AutoReject后 ERP')
    erp_fig_path = os.path.join(post_ar_fig_dir, f'{subject}_{file_stem}_{task_name}_POST_AR_ERP.png')
    fig_erp[0].savefig(erp_fig_path, dpi=300, bbox_inches='tight')
    print(f'    已保存:  {erp_fig_path}')
    evoked = epochs_copy.average()
    fig_all = evoked.plot(spatial_colors=True, show=False)
    fig_all.suptitle(f'{subject} {file_stem} Task{task_name} - AutoReject后 全通道 ERP', fontsize=14, fontweight='bold')
    all_fig_path = os.path.join(post_ar_fig_dir, f'{subject}_{file_stem}_{task_name}_POST_AR_allchannels.png')
    fig_all.savefig(all_fig_path, dpi=300, bbox_inches='tight')
    print(f'    已保存:  {all_fig_path}')
    fig_topo1 = evoked.plot_topomap(times='auto', show=False)
    fig_topo1.suptitle(f'{subject} {file_stem} Task{task_name} - AutoReject后 地形图（自动时间点）', fontsize=12, fontweight='bold')
    topo_fig_path1 = os.path.join(post_ar_fig_dir, f'{subject}_{file_stem}_{task_name}_POST_AR_topomap_auto.png')
    fig_topo1.savefig(topo_fig_path1, dpi=300, bbox_inches='tight')
    print(f'    已保存: {topo_fig_path1}')
    tmin, tmax = (epochs_copy.tmin, epochs_copy.tmax)
    n_times = 5
    times_equally_spaced = np.linspace(tmin + 0.1, tmax - 0.1, n_times)
    times_equally_spaced = times_equally_spaced[(times_equally_spaced >= tmin) & (times_equally_spaced <= tmax)]
    if len(times_equally_spaced) > 0:
        fig_topo2 = evoked.plot_topomap(times=times_equally_spaced, show=False)
        fig_topo2.suptitle(f'{subject} {file_stem} Task{task_name} - AutoReject后 地形图（等间隔时间点）', fontsize=12, fontweight='bold')
        topo_fig_path2 = os.path.join(post_ar_fig_dir, f'{subject}_{file_stem}_{task_name}_POST_AR_topomap_equally_spaced.png')
        fig_topo2.savefig(topo_fig_path2, dpi=300, bbox_inches='tight')
        print(f'    已保存: {topo_fig_path2}')
    if len(event_id) > 1:
        fig_compare, axes = plt.subplots(1, len(event_id), figsize=(15, 4))
        for idx, (key, _) in enumerate(event_id.items()):
            evoked_cond = epochs_copy[key].average()
            evoked_cond.plot(spatial_colors=True, show=False, axes=axes[idx] if len(event_id) > 1 else axes)
            axes[idx].set_title(f'{key}', fontweight='bold')
        fig_compare.suptitle(f'{subject} {file_stem} Task{task_name} - AutoReject后 条件对比', fontsize=14, fontweight='bold')
        compare_fig_path = os.path.join(post_ar_fig_dir, f'{subject}_{file_stem}_{task_name}_POST_AR_conditions.png')
        fig_compare.savefig(compare_fig_path, dpi=300, bbox_inches='tight')
        print(f'    已保存:  {compare_fig_path}')
    plt.close('all')
    return post_ar_fig_dir

def read_concat__remote(files, baseline, crop_tmin, crop_tmax):
    eps = [mne.read_epochs(f, verbose=False) for f in files]
    for e in eps:
        e.apply_baseline(baseline)
    epochs = mne.concatenate_epochs(eps)
    epochs.crop(crop_tmin, crop_tmax).resample(500)
    return epochs

def get_behavior_binary_label__remote(beh_aligned, col_name, label_name='binary label'):
    """Read and validate a 0/1 label column from an aligned behavior table."""
    if col_name not in beh_aligned.columns:
        raise RuntimeError(f'behavior 表中没有 {col_name} 列，无法定义 {label_name}。')
    y = pd.to_numeric(beh_aligned[col_name], errors='coerce')
    if y.isna().any():
        raise RuntimeError(f'behavior 表中 {col_name} 存在 NaN 或非数字值。')
    y = y.astype(int).values
    bad_vals = sorted(set(y.tolist()) - {0, 1})
    if len(bad_vals) > 0:
        raise RuntimeError(f'{col_name} 中存在非 0/1 标签: {bad_vals}。请先确认 behavior 表中的编码。')
    return y

def read_concat_epochs__remote(files, baseline=None, crop_tmin=None, crop_tmax=None, resample_hz=None):
    epochs_list = [mne.read_epochs(f, verbose=False) for f in files]
    if baseline is not None:
        for ep in epochs_list:
            ep.apply_baseline(baseline)
    epochs = mne.concatenate_epochs(epochs_list)
    if crop_tmin is not None or crop_tmax is not None:
        epochs.crop(crop_tmin, crop_tmax)
    if resample_hz is not None:
        epochs.resample(resample_hz)
    return epochs

def plot_post_autoreject_erp__discrete(ar_epochs, event_id, figures_dir, session_num, task_name, subject, file_stem):
    """
    在 AutoReject 处理后绘制 ERP 图
    """
    print(f'  绘制 AutoReject 后 ERP 图...')
    post_ar_fig_dir = os.path.join(figures_dir, 'post_AutoReject_ERPs')
    if not os.path.exists(post_ar_fig_dir):
        os.makedirs(post_ar_fig_dir)
    epochs_copy = ar_epochs.copy()
    apply_analysis_baseline(epochs_copy, CS.S1_BASELINE_WINDOW)
    fig_erp = epochs_copy.plot_image(picks=['Fz', 'Cz', 'Pz', 'Oz'], combine='mean', show=False, title=f'{subject} {file_stem} Task{task_name} - AutoReject后 ERP')
    erp_fig_path = os.path.join(post_ar_fig_dir, f'{subject}_{file_stem}_{task_name}_POST_AR_ERP_discrete.png')
    fig_erp[0].savefig(erp_fig_path, dpi=300, bbox_inches='tight')
    print(f'    已保存:  {erp_fig_path}')
    evoked = epochs_copy.average()
    fig_all = evoked.plot(spatial_colors=True, show=False)
    fig_all.suptitle(f'{subject} {file_stem} Task{task_name} - AutoReject后 全通道 ERP', fontsize=14, fontweight='bold')
    all_fig_path = os.path.join(post_ar_fig_dir, f'{subject}_{file_stem}_{task_name}_POST_AR_allchannels_discrete.png')
    fig_all.savefig(all_fig_path, dpi=300, bbox_inches='tight')
    print(f'    已保存:  {all_fig_path}')
    fig_topo1 = evoked.plot_topomap(times='auto', show=False)
    fig_topo1.suptitle(f'{subject} {file_stem} Task{task_name} - AutoReject后 地形图（自动时间点）', fontsize=12, fontweight='bold')
    topo_fig_path1 = os.path.join(post_ar_fig_dir, f'{subject}_{file_stem}_{task_name}_POST_AR_topomap_auto_discrete.png')
    fig_topo1.savefig(topo_fig_path1, dpi=300, bbox_inches='tight')
    print(f'    已保存: {topo_fig_path1}')
    tmin, tmax = (epochs_copy.tmin, epochs_copy.tmax)
    n_times = 5
    times_equally_spaced = np.linspace(tmin + 0.1, tmax - 0.1, n_times)
    times_equally_spaced = times_equally_spaced[(times_equally_spaced >= tmin) & (times_equally_spaced <= tmax)]
    if len(times_equally_spaced) > 0:
        fig_topo2 = evoked.plot_topomap(times=times_equally_spaced, show=False)
        fig_topo2.suptitle(f'{subject} {file_stem} Task{task_name} - AutoReject后 地形图（等间隔时间点）', fontsize=12, fontweight='bold')
        topo_fig_path2 = os.path.join(post_ar_fig_dir, f'{subject}_{file_stem}_{task_name}_POST_AR_topomap_equally_spaced_discrete.png')
        fig_topo2.savefig(topo_fig_path2, dpi=300, bbox_inches='tight')
        print(f'    已保存: {topo_fig_path2}')
    if len(event_id) > 1:
        fig_compare, axes = plt.subplots(1, len(event_id), figsize=(15, 4))
        for idx, (key, _) in enumerate(event_id.items()):
            evoked_cond = epochs_copy[key].average()
            evoked_cond.plot(spatial_colors=True, show=False, axes=axes[idx] if len(event_id) > 1 else axes)
            axes[idx].set_title(f'{key}', fontweight='bold')
        fig_compare.suptitle(f'{subject} {file_stem} Task{task_name} - AutoReject后 条件对比', fontsize=14, fontweight='bold')
        compare_fig_path = os.path.join(post_ar_fig_dir, f'{subject}_{file_stem}_{task_name}_POST_AR_conditions_discrete.png')
        fig_compare.savefig(compare_fig_path, dpi=300, bbox_inches='tight')
        print(f'    已保存:  {compare_fig_path}')
    plt.close('all')
    return post_ar_fig_dir

def discover_standard_results__discrete(input_root, load_data, decode_type, decode_method, suffix):
    """Find one unambiguous, metadata-matching result per subject."""
    root = Path(input_root)
    pattern = f'sub*_{load_data}_{decode_type}_{decode_method}_{suffix}_discrete.npz'
    expected = {'load_data': load_data, 'decode_type': decode_type, 'decode_method': decode_method}
    grouped = {}
    rejected = {}
    for path in sorted(root.rglob(pattern)):
        try:
            with np.load(path, allow_pickle=False) as bundle:
                subject = _npz_scalar_text(bundle, 'sub')
                if path.name != f'{subject}_{load_data}_{decode_type}_{decode_method}_{suffix}_discrete.npz':
                    raise ValueError('filename and subject metadata disagree')
                if 'label_definition' in bundle:
                    label = _npz_scalar_text(bundle, 'label_definition')
                    expected_label = CS.LOCK_CONFIGS[load_data]['accuracy_column'] if decode_type == 'acc' else decode_type
                    if expected_label in ('acc1', 'acc2') and label != expected_label:
                        raise ValueError('label_definition disagrees with selected target')
                    if expected_label == 'w1':
                        polarity = confidence_rule_polarity(label)
                        auc_suffixes = ('scores', 'gateabs2_scores', 'early_scores', 'late_scores')
                        if suffix in auc_suffixes:
                            confidence_auc_partition_rule(label)
                        elif polarity != 'high_ge':
                            raise ValueError('legacy confidence polarity cannot supply directional results')
                elif decode_type == 'w1':
                    raise ValueError('missing confidence label_definition provenance')
                mismatches = [key for key, expected_value in expected.items() if _npz_scalar_text(bundle, key) != expected_value]
        except (OSError, ValueError, KeyError) as error:
            subject_match = re.search('(sub\\d+)', path.name)
            subject = subject_match.group(1) if subject_match else path.stem
            rejected[subject] = f'无法读取或验证结果: {error}'
            continue
        if mismatches:
            rejected[subject] = '元数据不匹配: ' + ', '.join(mismatches)
            continue
        grouped.setdefault(subject, []).append(path)

    def subject_number(item):
        match = re.search('\\d+', item[0])
        return int(match.group()) if match else float('inf')
    accepted = []
    for subject, paths in sorted(grouped.items(), key=subject_number):
        if len(paths) != 1:
            rejected[subject] = f'重复结果: {len(paths)} 个'
        elif subject not in rejected:
            accepted.append(paths[0])
    return (accepted, rejected)

def discover_specialized_results__discrete(input_root, suffix):
    """One exact specialized bundle per subject; duplicates never count twice."""
    grouped, rejected = ({}, {})
    for path in sorted(Path(input_root).rglob('sub*_' + suffix + '_discrete.npz')):
        match = re.fullmatch('(sub\\d+)_' + re.escape(suffix) + '_discrete\\.npz', path.name)
        if match:
            grouped.setdefault(match.group(1), []).append(path)
    accepted = []
    for subject, paths in sorted(grouped.items()):
        if len(paths) != 1:
            rejected[subject] = f'duplicate results: {len(paths)}'
            continue
        path = paths[0]
        try:
            with np.load(path, allow_pickle=False) as bundle:
                if _npz_scalar_text(bundle, 'subject') != subject:
                    raise ValueError('filename/subject metadata mismatch')
            accepted.append(path)
        except (OSError, ValueError, KeyError) as error:
            rejected[subject] = str(error)
    return (accepted, rejected)

def validate_generalization_pair__discrete(left, right, behavior, session, train_lock='r1', test_lock='s2'):
    """Align matched v2 trial IDs to original within-session behavior row order."""
    if left.ch_names != right.ch_names or left.get_channel_types() != right.get_channel_types():
        raise TrialAlignmentError(f'{session}: {train_lock}/{test_lock} channel names/order/types differ')
    block = behavior.copy().reset_index(drop=True)
    if {'block', 'trial'}.issubset(block.columns):
        keys = block[['block', 'trial']].apply(pd.to_numeric, errors='raise')
        rows = list(keys.itertuples(index=False, name=None))
        if keys.isna().any().any() or keys.duplicated().any() or rows != sorted(rows):
            raise TrialAlignmentError(f'{session}: duplicate/reordered behavior trials')
    selections, trial_keys = ([], [])
    for epochs, lock in ((left, train_lock), (right, test_lock)):
        md = epochs.metadata
        required = {'trial_id', 'trial_key', 'n_trials', 'recording'}
        if md is None or not required.issubset(md.columns):
            raise TrialAlignmentError(f'{session}: missing v2 trial provenance')
        if 'subject' in md and 'id' in block:
            subject_ids = pd.to_numeric(block['id'], errors='coerce')
            if subject_ids.isna().any() or subject_ids.nunique() != 1 or (not md['subject'].eq(f'sub{int(subject_ids.iloc[0])}').all()):
                raise TrialAlignmentError(f'{session}: EEG/behavior subject mismatch')
        if 'session' in md:
            number = re.fullmatch('(?:sess)?(\\d+)', str(session))
            if number is None or not pd.to_numeric(md['session'], errors='coerce').eq(int(number.group(1))).all():
                raise TrialAlignmentError(f'{session}: saved session metadata mismatch')
        ids = pd.to_numeric(md.trial_id, errors='coerce').to_numpy(dtype=float)
        if not len(ids) or not np.isfinite(ids).all() or np.any(ids != np.floor(ids)) or np.any(np.diff(ids) <= 0) or (ids.min() < 0) or (ids.max() >= len(block)):
            raise TrialAlignmentError(f'{session}: invalid/reordered trial_id')
        if not pd.to_numeric(md.n_trials, errors='coerce').eq(len(block)).all():
            raise TrialAlignmentError(f'{session}: original trial count differs from behavior')
        if md.recording.isna().any() or md.recording.nunique() != 1:
            raise TrialAlignmentError(f'{session}: ambiguous recording')
        if 'lock' in md and (not md['lock'].eq(lock).all()):
            raise TrialAlignmentError(f'{session}: wrong lock metadata, expected {lock}')
        keys = md.trial_key.astype(str).tolist()
        if md.trial_key.isna().any() or len(set(keys)) != len(keys) or any((not k.strip() for k in keys)):
            raise TrialAlignmentError(f'{session}: missing/duplicate trial_key')
        selections.append(ids.astype(int))
        trial_keys.append(keys)
    if not np.array_equal(*selections) or trial_keys[0] != trial_keys[1] or left.metadata.recording.iloc[0] != right.metadata.recording.iloc[0]:
        raise TrialAlignmentError(f'{session}: {train_lock}/{test_lock} trial IDs/keys/recordings differ')
    aligned = block.iloc[selections[0]].copy()
    aligned['_behavior_session'] = str(session)
    aligned['_epoch_selection'] = selections[0]
    aligned['_epoch_trial_key'] = trial_keys[0]
    return aligned.reset_index(drop=True)

def read_generalization_pairs__discrete(r1_files, s2_files, behavior_blocks, train_lock='r1', test_lock='s2'):
    """Read each session as a pair, never align concatenated arrays by length."""
    if not behavior_blocks or set(r1_files) != set(behavior_blocks) or set(s2_files) != set(behavior_blocks):
        raise TrialAlignmentError('Generalization session keys differ or are empty')
    r1_epochs, s2_epochs, aligned = ([], [], [])
    for session, block in behavior_blocks.items():
        left = read_epochs_checked(str(r1_files[session]), preload=True, verbose=False)
        right = read_epochs_checked(str(s2_files[session]), preload=True, verbose=False)
        aligned.append(validate_generalization_pair(left, right, block, session, train_lock, test_lock))
        for ep, lock in ((left, train_lock), (right, test_lock)):
            config = CS.LOCK_CONFIGS[lock]
            crop_generalization_epochs(ep, config['crop'])
            apply_analysis_baseline(ep, config['baseline'])
            ep.resample(config['resample_hz'])
        r1_epochs.append(left)
        s2_epochs.append(right)
    left = mne.concatenate_epochs(r1_epochs)
    right = mne.concatenate_epochs(s2_epochs)
    if left.metadata.trial_key.duplicated().any():
        raise TrialAlignmentError('Duplicate trial keys across sessions')
    return (left, right, pd.concat(aligned, ignore_index=True))

def plot_post_autoreject_erp__nondiscrete(ar_epochs, event_id, figures_dir, session_num, task_name, subject, file_stem):
    """
    在 AutoReject 处理后绘制 ERP 图
    """
    print(f'  绘制 AutoReject 后 ERP 图...')
    post_ar_fig_dir = os.path.join(figures_dir, 'post_AutoReject_ERPs')
    if not os.path.exists(post_ar_fig_dir):
        os.makedirs(post_ar_fig_dir)
    epochs_copy = ar_epochs.copy()
    apply_analysis_baseline(epochs_copy, CS.S1_BASELINE_WINDOW)
    fig_erp = epochs_copy.plot_image(picks=['Fz', 'Cz', 'Pz', 'Oz'], combine='mean', show=False, title=f'{subject} {file_stem} Task{task_name} - AutoReject后 ERP')
    erp_fig_path = os.path.join(post_ar_fig_dir, f'{subject}_{file_stem}_{task_name}_POST_AR_ERP_nondiscrete.png')
    fig_erp[0].savefig(erp_fig_path, dpi=300, bbox_inches='tight')
    print(f'    已保存:  {erp_fig_path}')
    evoked = epochs_copy.average()
    fig_all = evoked.plot(spatial_colors=True, show=False)
    fig_all.suptitle(f'{subject} {file_stem} Task{task_name} - AutoReject后 全通道 ERP', fontsize=14, fontweight='bold')
    all_fig_path = os.path.join(post_ar_fig_dir, f'{subject}_{file_stem}_{task_name}_POST_AR_allchannels_nondiscrete.png')
    fig_all.savefig(all_fig_path, dpi=300, bbox_inches='tight')
    print(f'    已保存:  {all_fig_path}')
    fig_topo1 = evoked.plot_topomap(times='auto', show=False)
    fig_topo1.suptitle(f'{subject} {file_stem} Task{task_name} - AutoReject后 地形图（自动时间点）', fontsize=12, fontweight='bold')
    topo_fig_path1 = os.path.join(post_ar_fig_dir, f'{subject}_{file_stem}_{task_name}_POST_AR_topomap_auto_nondiscrete.png')
    fig_topo1.savefig(topo_fig_path1, dpi=300, bbox_inches='tight')
    print(f'    已保存: {topo_fig_path1}')
    tmin, tmax = (epochs_copy.tmin, epochs_copy.tmax)
    n_times = 5
    times_equally_spaced = np.linspace(tmin + 0.1, tmax - 0.1, n_times)
    times_equally_spaced = times_equally_spaced[(times_equally_spaced >= tmin) & (times_equally_spaced <= tmax)]
    if len(times_equally_spaced) > 0:
        fig_topo2 = evoked.plot_topomap(times=times_equally_spaced, show=False)
        fig_topo2.suptitle(f'{subject} {file_stem} Task{task_name} - AutoReject后 地形图（等间隔时间点）', fontsize=12, fontweight='bold')
        topo_fig_path2 = os.path.join(post_ar_fig_dir, f'{subject}_{file_stem}_{task_name}_POST_AR_topomap_equally_spaced_nondiscrete.png')
        fig_topo2.savefig(topo_fig_path2, dpi=300, bbox_inches='tight')
        print(f'    已保存: {topo_fig_path2}')
    if len(event_id) > 1:
        fig_compare, axes = plt.subplots(1, len(event_id), figsize=(15, 4))
        for idx, (key, _) in enumerate(event_id.items()):
            evoked_cond = epochs_copy[key].average()
            evoked_cond.plot(spatial_colors=True, show=False, axes=axes[idx] if len(event_id) > 1 else axes)
            axes[idx].set_title(f'{key}', fontweight='bold')
        fig_compare.suptitle(f'{subject} {file_stem} Task{task_name} - AutoReject后 条件对比', fontsize=14, fontweight='bold')
        compare_fig_path = os.path.join(post_ar_fig_dir, f'{subject}_{file_stem}_{task_name}_POST_AR_conditions_nondiscrete.png')
        fig_compare.savefig(compare_fig_path, dpi=300, bbox_inches='tight')
        print(f'    已保存:  {compare_fig_path}')
    plt.close('all')
    return post_ar_fig_dir

def discover_standard_results__nondiscrete(input_root, load_data, decode_type, decode_method, suffix):
    """Find one unambiguous, metadata-matching result per subject."""
    root = Path(input_root)
    pattern = f'sub*_{load_data}_{decode_type}_{decode_method}_{suffix}_nondiscrete.npz'
    expected = {'load_data': load_data, 'decode_type': decode_type, 'decode_method': decode_method}
    grouped = {}
    rejected = {}
    for path in sorted(root.rglob(pattern)):
        try:
            with np.load(path, allow_pickle=False) as bundle:
                subject = _npz_scalar_text(bundle, 'sub')
                if path.name != f'{subject}_{load_data}_{decode_type}_{decode_method}_{suffix}_nondiscrete.npz':
                    raise ValueError('filename and subject metadata disagree')
                if 'label_definition' in bundle:
                    label = _npz_scalar_text(bundle, 'label_definition')
                    expected_label = CS.LOCK_CONFIGS[load_data]['accuracy_column'] if decode_type == 'acc' else decode_type
                    if expected_label in ('acc1', 'acc2') and label != expected_label:
                        raise ValueError('label_definition disagrees with selected target')
                    if expected_label == 'w1':
                        polarity = confidence_rule_polarity(label)
                        auc_suffixes = ('scores', 'gateabs2_scores', 'early_scores', 'late_scores')
                        if suffix in auc_suffixes:
                            confidence_auc_partition_rule(label)
                        elif polarity != 'high_ge':
                            raise ValueError('legacy confidence polarity cannot supply directional results')
                elif decode_type == 'w1':
                    raise ValueError('missing confidence label_definition provenance')
                mismatches = [key for key, expected_value in expected.items() if _npz_scalar_text(bundle, key) != expected_value]
        except (OSError, ValueError, KeyError) as error:
            subject_match = re.search('(sub\\d+)', path.name)
            subject = subject_match.group(1) if subject_match else path.stem
            rejected[subject] = f'无法读取或验证结果: {error}'
            continue
        if mismatches:
            rejected[subject] = '元数据不匹配: ' + ', '.join(mismatches)
            continue
        grouped.setdefault(subject, []).append(path)

    def subject_number(item):
        match = re.search('\\d+', item[0])
        return int(match.group()) if match else float('inf')
    accepted = []
    for subject, paths in sorted(grouped.items(), key=subject_number):
        if len(paths) != 1:
            rejected[subject] = f'重复结果: {len(paths)} 个'
        elif subject not in rejected:
            accepted.append(paths[0])
    return (accepted, rejected)

def discover_specialized_results__nondiscrete(input_root, suffix):
    """One exact specialized bundle per subject; duplicates never count twice."""
    grouped, rejected = ({}, {})
    for path in sorted(Path(input_root).rglob('sub*_' + suffix + '_nondiscrete.npz')):
        match = re.fullmatch('(sub\\d+)_' + re.escape(suffix) + '_nondiscrete\\.npz', path.name)
        if match:
            grouped.setdefault(match.group(1), []).append(path)
    accepted = []
    for subject, paths in sorted(grouped.items()):
        if len(paths) != 1:
            rejected[subject] = f'duplicate results: {len(paths)}'
            continue
        path = paths[0]
        try:
            with np.load(path, allow_pickle=False) as bundle:
                if _npz_scalar_text(bundle, 'subject') != subject:
                    raise ValueError('filename/subject metadata mismatch')
            accepted.append(path)
        except (OSError, ValueError, KeyError) as error:
            rejected[subject] = str(error)
    return (accepted, rejected)

# Legacy statistical helper closure; only exported by its own profile.

def compute_accuracy_labels_from_raw_events(raw_events, events_per_trial=6):
    task1_accuracy = []
    task2_accuracy = []
    num_trials = (len(raw_events) - 1) // events_per_trial
    for trial_idx in range(num_trials):
        base = 1 + trial_idx * events_per_trial
        if base + 5 >= len(raw_events):
            continue
        task1_event = raw_events[base, -1]
        response1_event = raw_events[base + 2, -1]
        task2_event = raw_events[base + 3, -1]
        response2_event = raw_events[base + 5, -1]
        task1_correct = 1 if task1_event % 10 == response1_event % 10 else 0
        task2_correct = 1 if task2_event % 10 == response2_event % 10 else 0
        task1_accuracy.append(task1_correct)
        task2_accuracy.append(task2_correct)
    return (task1_accuracy, task2_accuracy)

def make_sliding_estimator(epochs_info):
    clf = make_decoder_pipeline(epochs_info)
    sliding_estimator = SlidingEstimator(clf, n_jobs=CS.decoding_args['n_jobs'], scoring=CS.decoding_args['scoring'], verbose=True)
    return sliding_estimator

# Profile order, public names, and standalone import/export bindings.


def make_decoder_pipeline(epochs_info):
    clf = make_pipeline(Scaler(epochs_info), Vectorizer(), StandardScaler(), LinearModel(LogisticRegression(solver='liblinear', random_state=CS.decoding_args['random_state'])))
    return clf


__module_profiles__ = {'scripts/py/utils.py': {'preamble': '"""\n'
                                     'Created on Wed Nov 19 19:23:06 2025\n'
                                     '\n'
                                     '@author: DELL\n'
                                     '"""\n'
                                     'from io import StringIO\n'
                                     'from pathlib import Path\n'
                                     'import glob\n'
                                     'import matplotlib\n'
                                     "matplotlib.use('Agg')\n"
                                     'import matplotlib.pyplot as plt\n'
                                     'from sklearn.model_selection import StratifiedShuffleSplit\n'
                                     'import os\n'
                                     'import numpy as np\n'
                                     'import mne\n'
                                     'import common_settings as CS\n'
                                     'from eeg_baseline import SCHEMA as PREPROCESSING_SCHEMA, '
                                     'BaselineDataError, compute_s1_baseline, attach_baseline_metadata, '
                                     'apply_analysis_baseline, validate_common_epochs, read_epochs_checked, '
                                     'save_baseline_bank\n'
                                     'from mne.decoding import SlidingEstimator, cross_val_multiscore, '
                                     'Scaler, Vectorizer, LinearModel, GeneralizingEstimator\n'
                                     'from sklearn.pipeline import make_pipeline\n'
                                     'from sklearn.preprocessing import StandardScaler\n'
                                     'from sklearn.linear_model import LogisticRegressionCV\n'
                                     'from sklearn.model_selection import StratifiedKFold\n'
                                     'import pandas as pd\n'
                                     'from sklearn.linear_model import LogisticRegression\n'
                                     'from mne.decoding import get_coef\n'
                                     'import re\n',
                         'definitions': [['get_session_number', 'get_session_number'],
                                         ['determine_event_id', 'determine_event_id'],
                                         ['brainvision_marker_code', 'brainvision_marker_code'],
                                         ['build_trial_table', 'build_trial_table'],
                                         ['summarize_trial_timing', 'summarize_trial_timing'],
                                         ['print_timing_summary', 'print_timing_summary'],
                                         ['run_ica_cleaning_raw', 'run_ica_cleaning_raw'],
                                         ['make_one_epoch', 'make_one_epoch'],
                                         ['make_task_epochs', 'make_task_epochs'],
                                         ['save_clean_epochs', 'save_clean_epochs'],
                                         ['plot_common_baseline_erp', 'plot_common_baseline_erp'],
                                         ['run_autoreject_branch', 'run_autoreject_branch'],
                                         ['run_ica_cleaning', 'run_ica_cleaning'],
                                         ['run_autoreject', 'run_autoreject'],
                                         ['save_epochs', 'save_epochs'],
                                         ['plot_and_save_joint', 'plot_and_save_joint'],
                                         ['concatenate_baseline', 'concatenate_baseline'],
                                         ['get_event_indices', 'get_event_indices'],
                                         ['compute_accuracy_from_epochs', 'compute_accuracy_from_epochs'],
                                         ['plot_time_decoding', 'plot_time_decoding'],
                                         ['save_preprocessing_log', 'save_preprocessing_log'],
                                         ['plot_post_autoreject_erp', 'plot_post_autoreject_erp'],
                                         ['get_idsess_w_threshold', 'get_idsess_w_threshold'],
                                         ['plot_temporal_generalization', 'plot_temporal_generalization'],
                                         ['plot_with_cluster_highlight', 'plot_with_cluster_highlight'],
                                         ['plot_sliding_auc_with_sem', 'plot_sliding_auc_with_sem'],
                                         ['read_concat', 'read_concat'],
                                         ['clean_column_names', 'clean_column_names'],
                                         ['read_table_auto', 'read_table_auto'],
                                         ['read_behavior', 'read_behavior'],
                                         ['read_fit_par', 'read_fit_par'],
                                         ['get_subject_w1', 'get_subject_w1'],
                                         ['make_confidence_label', 'make_confidence_label'],
                                         ['confidence_rule_polarity', 'confidence_rule_polarity'],
                                         ['confidence_auc_partition_rule', 'confidence_auc_partition_rule'],
                                         ['get_behavior_binary_label', 'get_behavior_binary_label'],
                                         ['get_behavior_accuracy_label', 'get_behavior_accuracy_label'],
                                         ['resolve_decoding_request', 'resolve_decoding_request'],
                                         ['build_decoding_core_name', 'build_decoding_core_name'],
                                         ['select_sliding_label', 'select_sliding_label'],
                                         ['save_standard_sliding_npz', 'save_standard_sliding_npz'],
                                         ['_npz_scalar_text', '_npz_scalar_text'],
                                         ['discover_standard_results', 'discover_standard_results'],
                                         ['discover_specialized_results', 'discover_specialized_results'],
                                         ['specialized_metadata', 'specialized_metadata'],
                                         ['matching_metadata', 'matching_metadata'],
                                         ['TrialAlignmentError', 'TrialAlignmentError'],
                                         ['crop_generalization_epochs', 'crop_generalization_epochs'],
                                         ['validate_generalization_pair', 'validate_generalization_pair'],
                                         ['read_generalization_pairs', 'read_generalization_pairs'],
                                         ['generalization_result_metadata', 'generalization_result_metadata'],
                                         ['validate_generalization_result', 'validate_generalization_result'],
                                         ['validate_generalization_matrix', 'validate_generalization_matrix'],
                                         ['align_paired_session_trials', 'align_paired_session_trials'],
                                         ['read_selected_session_epochs', 'read_selected_session_epochs'],
                                         ['load_selected_subject', 'load_selected_subject'],
                                         ['make_difficulty_label', 'make_difficulty_label'],
                                         ['print_label_counts', 'print_label_counts'],
                                         ['get_behavior_sessions_for_subject',
                                          'get_behavior_sessions_for_subject'],
                                         ['get_behavior_blocks_by_sessions',
                                          'get_behavior_blocks_by_sessions'],
                                         ['id_sess_to_eeg_sess', 'id_sess_to_eeg_sess'],
                                         ['behavior_sessions_to_eeg_sessions',
                                          'behavior_sessions_to_eeg_sessions'],
                                         ['file_has_exact_session', 'file_has_exact_session'],
                                         ['select_files_by_sessions', 'select_files_by_sessions'],
                                         ['read_concat_epochs', 'read_concat_epochs'],
                                         ['get_selection_array', 'get_selection_array'],
                                         ['strict_length_check', 'strict_length_check'],
                                         ['min_class_count', 'min_class_count'],
                                         ['make_fixed_logreg_classifier', 'make_fixed_logreg_classifier'],
                                         ['run_sliding_decoding_core', 'run_sliding_decoding_core'],
                                         ['run_generalization_core', 'run_generalization_core']]},
 'scripts/utils.py': {'preamble': '"""\n'
                                  'Created on Wed Nov 19 19:23:06 2025\n'
                                  '\n'
                                  '@author: DELL\n'
                                  '"""\n'
                                  'from io import StringIO\n'
                                  'from pathlib import Path\n'
                                  'import glob\n'
                                  'import matplotlib\n'
                                  "matplotlib.use('Agg')\n"
                                  'import matplotlib.pyplot as plt\n'
                                  'from sklearn.model_selection import StratifiedShuffleSplit\n'
                                  'import os\n'
                                  'import numpy as np\n'
                                  'import mne\n'
                                  'import common_settings as CS\n'
                                  'from eeg_baseline import SCHEMA as PREPROCESSING_SCHEMA, '
                                  'BaselineDataError, compute_s1_baseline, attach_baseline_metadata, '
                                  'apply_analysis_baseline, validate_common_epochs, read_epochs_checked, '
                                  'save_baseline_bank\n'
                                  'from mne.decoding import SlidingEstimator, cross_val_multiscore, Scaler, '
                                  'Vectorizer, LinearModel, GeneralizingEstimator\n'
                                  'from sklearn.pipeline import make_pipeline\n'
                                  'from sklearn.preprocessing import StandardScaler\n'
                                  'from sklearn.linear_model import LogisticRegressionCV\n'
                                  'from sklearn.model_selection import StratifiedKFold\n'
                                  'import pandas as pd\n'
                                  'from sklearn.linear_model import LogisticRegression\n'
                                  'from mne.decoding import get_coef\n'
                                  'import re\n',
                      'definitions': [['get_session_number', 'get_session_number'],
                                      ['determine_event_id', 'determine_event_id'],
                                      ['brainvision_marker_code', 'brainvision_marker_code'],
                                      ['build_trial_table', 'build_trial_table'],
                                      ['summarize_trial_timing', 'summarize_trial_timing'],
                                      ['print_timing_summary', 'print_timing_summary'],
                                      ['run_ica_cleaning_raw', 'run_ica_cleaning_raw'],
                                      ['make_one_epoch', 'make_one_epoch'],
                                      ['make_task_epochs', 'make_task_epochs'],
                                      ['save_clean_epochs', 'save_clean_epochs'],
                                      ['plot_common_baseline_erp', 'plot_common_baseline_erp'],
                                      ['run_autoreject_branch', 'run_autoreject_branch'],
                                      ['run_ica_cleaning', 'run_ica_cleaning'],
                                      ['run_autoreject', 'run_autoreject'],
                                      ['save_epochs', 'save_epochs'],
                                      ['plot_and_save_joint', 'plot_and_save_joint'],
                                      ['concatenate_baseline', 'concatenate_baseline'],
                                      ['get_event_indices', 'get_event_indices'],
                                      ['compute_accuracy_from_epochs', 'compute_accuracy_from_epochs'],
                                      ['plot_time_decoding', 'plot_time_decoding'],
                                      ['save_preprocessing_log', 'save_preprocessing_log'],
                                      ['plot_post_autoreject_erp', 'plot_post_autoreject_erp'],
                                      ['get_idsess_w_threshold', 'get_idsess_w_threshold'],
                                      ['plot_temporal_generalization', 'plot_temporal_generalization'],
                                      ['plot_with_cluster_highlight', 'plot_with_cluster_highlight'],
                                      ['plot_sliding_auc_with_sem', 'plot_sliding_auc_with_sem'],
                                      ['read_concat', 'read_concat'],
                                      ['clean_column_names', 'clean_column_names'],
                                      ['read_table_auto', 'read_table_auto'],
                                      ['read_behavior', 'read_behavior'],
                                      ['read_fit_par', 'read_fit_par'],
                                      ['get_subject_w1', 'get_subject_w1'],
                                      ['make_confidence_label', 'make_confidence_label'],
                                      ['confidence_rule_polarity', 'confidence_rule_polarity'],
                                      ['confidence_auc_partition_rule', 'confidence_auc_partition_rule'],
                                      ['get_behavior_binary_label', 'get_behavior_binary_label'],
                                      ['get_behavior_accuracy_label', 'get_behavior_accuracy_label'],
                                      ['resolve_decoding_request', 'resolve_decoding_request'],
                                      ['build_decoding_core_name', 'build_decoding_core_name'],
                                      ['select_sliding_label', 'select_sliding_label'],
                                      ['save_standard_sliding_npz', 'save_standard_sliding_npz'],
                                      ['_npz_scalar_text', '_npz_scalar_text'],
                                      ['discover_standard_results', 'discover_standard_results'],
                                      ['discover_specialized_results', 'discover_specialized_results'],
                                      ['specialized_metadata', 'specialized_metadata'],
                                      ['matching_metadata', 'matching_metadata'],
                                      ['TrialAlignmentError', 'TrialAlignmentError'],
                                      ['crop_generalization_epochs', 'crop_generalization_epochs'],
                                      ['validate_generalization_pair', 'validate_generalization_pair'],
                                      ['read_generalization_pairs', 'read_generalization_pairs'],
                                      ['generalization_result_metadata', 'generalization_result_metadata'],
                                      ['validate_generalization_result', 'validate_generalization_result'],
                                      ['validate_generalization_matrix', 'validate_generalization_matrix'],
                                      ['align_paired_session_trials', 'align_paired_session_trials'],
                                      ['read_selected_session_epochs', 'read_selected_session_epochs'],
                                      ['load_selected_subject', 'load_selected_subject'],
                                      ['make_difficulty_label', 'make_difficulty_label'],
                                      ['print_label_counts', 'print_label_counts'],
                                      ['get_behavior_sessions_for_subject',
                                       'get_behavior_sessions_for_subject'],
                                      ['get_behavior_blocks_by_sessions', 'get_behavior_blocks_by_sessions'],
                                      ['id_sess_to_eeg_sess', 'id_sess_to_eeg_sess'],
                                      ['behavior_sessions_to_eeg_sessions',
                                       'behavior_sessions_to_eeg_sessions'],
                                      ['file_has_exact_session', 'file_has_exact_session'],
                                      ['select_files_by_sessions', 'select_files_by_sessions'],
                                      ['read_concat_epochs', 'read_concat_epochs'],
                                      ['get_selection_array', 'get_selection_array'],
                                      ['strict_length_check', 'strict_length_check'],
                                      ['min_class_count', 'min_class_count'],
                                      ['make_fixed_logreg_classifier', 'make_fixed_logreg_classifier'],
                                      ['run_sliding_decoding_core', 'run_sliding_decoding_core'],
                                      ['run_generalization_core', 'run_generalization_core']]},
 'scripts/py/1.preprocessing/utils.py': {'preamble': '"""\n'
                                                     'Created on Wed Nov 19 19:23:06 2025\n'
                                                     '\n'
                                                     '@author: DELL\n'
                                                     '"""\n'
                                                     'from io import StringIO\n'
                                                     'from pathlib import Path\n'
                                                     'import glob\n'
                                                     'import matplotlib\n'
                                                     "matplotlib.use('Agg')\n"
                                                     'import matplotlib.pyplot as plt\n'
                                                     'from sklearn.model_selection import '
                                                     'StratifiedShuffleSplit\n'
                                                     'import os\n'
                                                     'import numpy as np\n'
                                                     'import mne\n'
                                                     'import common_settings as CS\n'
                                                     'from eeg_baseline import SCHEMA as '
                                                     'PREPROCESSING_SCHEMA, BaselineDataError, '
                                                     'compute_s1_baseline, attach_baseline_metadata, '
                                                     'apply_analysis_baseline, validate_common_epochs, '
                                                     'read_epochs_checked, save_baseline_bank\n'
                                                     'from mne.decoding import SlidingEstimator, '
                                                     'cross_val_multiscore, Scaler, Vectorizer, LinearModel, '
                                                     'GeneralizingEstimator\n'
                                                     'from sklearn.pipeline import make_pipeline\n'
                                                     'from sklearn.preprocessing import StandardScaler\n'
                                                     'from sklearn.linear_model import LogisticRegressionCV\n'
                                                     'from sklearn.model_selection import StratifiedKFold\n'
                                                     'import pandas as pd\n'
                                                     'from sklearn.linear_model import LogisticRegression\n'
                                                     'from mne.decoding import get_coef\n'
                                                     'import re\n',
                                         'definitions': [['get_session_number', 'get_session_number'],
                                                         ['determine_event_id', 'determine_event_id'],
                                                         ['brainvision_marker_code',
                                                          'brainvision_marker_code'],
                                                         ['build_trial_table', 'build_trial_table'],
                                                         ['summarize_trial_timing', 'summarize_trial_timing'],
                                                         ['print_timing_summary', 'print_timing_summary'],
                                                         ['run_ica_cleaning_raw', 'run_ica_cleaning_raw'],
                                                         ['make_one_epoch', 'make_one_epoch'],
                                                         ['make_task_epochs', 'make_task_epochs'],
                                                         ['save_clean_epochs', 'save_clean_epochs'],
                                                         ['plot_common_baseline_erp',
                                                          'plot_common_baseline_erp'],
                                                         ['run_autoreject_branch', 'run_autoreject_branch'],
                                                         ['run_ica_cleaning', 'run_ica_cleaning'],
                                                         ['run_autoreject', 'run_autoreject'],
                                                         ['save_epochs', 'save_epochs'],
                                                         ['plot_and_save_joint', 'plot_and_save_joint'],
                                                         ['concatenate_baseline', 'concatenate_baseline'],
                                                         ['get_event_indices', 'get_event_indices'],
                                                         ['compute_accuracy_from_epochs',
                                                          'compute_accuracy_from_epochs'],
                                                         ['plot_time_decoding', 'plot_time_decoding'],
                                                         ['save_preprocessing_log', 'save_preprocessing_log'],
                                                         ['plot_post_autoreject_erp',
                                                          'plot_post_autoreject_erp'],
                                                         ['get_idsess_w_threshold', 'get_idsess_w_threshold'],
                                                         ['plot_temporal_generalization',
                                                          'plot_temporal_generalization'],
                                                         ['plot_with_cluster_highlight',
                                                          'plot_with_cluster_highlight'],
                                                         ['plot_sliding_auc_with_sem',
                                                          'plot_sliding_auc_with_sem'],
                                                         ['read_concat', 'read_concat'],
                                                         ['clean_column_names', 'clean_column_names'],
                                                         ['read_table_auto', 'read_table_auto'],
                                                         ['read_behavior', 'read_behavior'],
                                                         ['read_fit_par', 'read_fit_par'],
                                                         ['get_subject_w1', 'get_subject_w1'],
                                                         ['make_confidence_label', 'make_confidence_label'],
                                                         ['confidence_rule_polarity',
                                                          'confidence_rule_polarity'],
                                                         ['confidence_auc_partition_rule',
                                                          'confidence_auc_partition_rule'],
                                                         ['get_behavior_binary_label',
                                                          'get_behavior_binary_label'],
                                                         ['get_behavior_accuracy_label',
                                                          'get_behavior_accuracy_label'],
                                                         ['resolve_decoding_request',
                                                          'resolve_decoding_request'],
                                                         ['build_decoding_core_name',
                                                          'build_decoding_core_name'],
                                                         ['select_sliding_label', 'select_sliding_label'],
                                                         ['save_standard_sliding_npz',
                                                          'save_standard_sliding_npz'],
                                                         ['_npz_scalar_text', '_npz_scalar_text'],
                                                         ['discover_standard_results__preprocessing',
                                                          'discover_standard_results'],
                                                         ['TrialAlignmentError', 'TrialAlignmentError'],
                                                         ['align_paired_session_trials',
                                                          'align_paired_session_trials'],
                                                         ['make_difficulty_label', 'make_difficulty_label'],
                                                         ['print_label_counts', 'print_label_counts'],
                                                         ['get_behavior_sessions_for_subject',
                                                          'get_behavior_sessions_for_subject'],
                                                         ['get_behavior_blocks_by_sessions',
                                                          'get_behavior_blocks_by_sessions'],
                                                         ['id_sess_to_eeg_sess', 'id_sess_to_eeg_sess'],
                                                         ['behavior_sessions_to_eeg_sessions',
                                                          'behavior_sessions_to_eeg_sessions'],
                                                         ['file_has_exact_session', 'file_has_exact_session'],
                                                         ['select_files_by_sessions',
                                                          'select_files_by_sessions'],
                                                         ['read_concat_epochs', 'read_concat_epochs'],
                                                         ['get_selection_array', 'get_selection_array'],
                                                         ['strict_length_check', 'strict_length_check'],
                                                         ['min_class_count', 'min_class_count'],
                                                         ['make_fixed_logreg_classifier',
                                                          'make_fixed_logreg_classifier'],
                                                         ['run_sliding_decoding_core',
                                                          'run_sliding_decoding_core'],
                                                         ['run_generalization_core',
                                                          'run_generalization_core']]},
 'scripts/py/2.statistical_analysis/utils.py': {'preamble': '"""\n'
                                                            'Created on Wed Nov 19 19:23:06 2025\n'
                                                            '\n'
                                                            '@author: DELL\n'
                                                            '"""\n'
                                                            'import os\n'
                                                            'import numpy as np\n'
                                                            'import mne\n'
                                                            'from autoreject import AutoReject\n'
                                                            'import common_settings as CS\n'
                                                            'from mne.decoding import SlidingEstimator, '
                                                            'cross_val_multiscore, Scaler, Vectorizer, '
                                                            'LinearModel, GeneralizingEstimator\n'
                                                            'from sklearn.pipeline import make_pipeline\n'
                                                            'from sklearn.preprocessing import '
                                                            'StandardScaler\n'
                                                            'from sklearn.linear_model import '
                                                            'LogisticRegression\n'
                                                            'from sklearn.model_selection import '
                                                            'StratifiedKFold\n',
                                                'definitions': [['get_session_number', 'get_session_number'],
                                                                ['determine_event_id', 'determine_event_id'],
                                                                ['run_ica_cleaning__statistical_analysis',
                                                                 'run_ica_cleaning'],
                                                                ['run_autoreject__statistical_analysis',
                                                                 'run_autoreject'],
                                                                ['save_epochs', 'save_epochs'],
                                                                ['plot_and_save_joint',
                                                                 'plot_and_save_joint'],
                                                                ['concatenate_baseline__statistical_analysis',
                                                                 'concatenate_baseline'],
                                                                ['get_event_indices', 'get_event_indices'],
                                                                ['compute_accuracy_labels_from_raw_events',
                                                                 'compute_accuracy_labels_from_raw_events'],
                                                                ['get_accuracy_labels_for_epochs',
                                                                 'get_accuracy_labels_for_epochs'],
                                                                ['get_task2_lr_labels',
                                                                 'get_task2_lr_labels'],
                                                                ['get_lr_labels_from_events',
                                                                 'get_lr_labels_from_events'],
                                                                ['filter_valid_samples',
                                                                 'filter_valid_samples'],
                                                                ['balance_classes', 'balance_classes'],
                                                                ['make_decoder_pipeline',
                                                                 'make_decoder_pipeline'],
                                                                ['make_sliding_estimator',
                                                                 'make_sliding_estimator'],
                                                                ['run_cv_decoding', 'run_cv_decoding'],
                                                                ['run_cross_task_decoding',
                                                                 'run_cross_task_decoding'],
                                                                ['plot_time_decoding__statistical_analysis',
                                                                 'plot_time_decoding'],
                                                                ['plot_temporal_generalization__statistical_analysis',
                                                                 'plot_temporal_generalization']]},
 'scripts/py/3.decoding/utils.py': {'preamble': '"""\n'
                                                'Created on Wed Nov 19 19:23:06 2025\n'
                                                '\n'
                                                '@author: DELL\n'
                                                '"""\n'
                                                'from io import StringIO\n'
                                                'from pathlib import Path\n'
                                                'import glob\n'
                                                'import matplotlib\n'
                                                "matplotlib.use('Agg')\n"
                                                'import matplotlib.pyplot as plt\n'
                                                'from sklearn.model_selection import StratifiedShuffleSplit\n'
                                                'import os\n'
                                                'import numpy as np\n'
                                                'import mne\n'
                                                'import common_settings as CS\n'
                                                'from eeg_baseline import SCHEMA as PREPROCESSING_SCHEMA, '
                                                'BaselineDataError, compute_s1_baseline, '
                                                'attach_baseline_metadata, apply_analysis_baseline, '
                                                'validate_common_epochs, read_epochs_checked, '
                                                'save_baseline_bank\n'
                                                'from mne.decoding import SlidingEstimator, '
                                                'cross_val_multiscore, Scaler, Vectorizer, LinearModel, '
                                                'GeneralizingEstimator\n'
                                                'from sklearn.pipeline import make_pipeline\n'
                                                'from sklearn.preprocessing import StandardScaler\n'
                                                'from sklearn.linear_model import LogisticRegressionCV\n'
                                                'from sklearn.model_selection import StratifiedKFold\n'
                                                'import pandas as pd\n'
                                                'from sklearn.linear_model import LogisticRegression\n'
                                                'from mne.decoding import get_coef\n'
                                                'import re\n',
                                    'definitions': [['get_session_number', 'get_session_number'],
                                                    ['determine_event_id', 'determine_event_id'],
                                                    ['brainvision_marker_code', 'brainvision_marker_code'],
                                                    ['build_trial_table', 'build_trial_table'],
                                                    ['summarize_trial_timing', 'summarize_trial_timing'],
                                                    ['print_timing_summary', 'print_timing_summary'],
                                                    ['run_ica_cleaning_raw', 'run_ica_cleaning_raw'],
                                                    ['make_one_epoch', 'make_one_epoch'],
                                                    ['make_task_epochs', 'make_task_epochs'],
                                                    ['save_clean_epochs', 'save_clean_epochs'],
                                                    ['plot_common_baseline_erp', 'plot_common_baseline_erp'],
                                                    ['run_autoreject_branch', 'run_autoreject_branch'],
                                                    ['run_ica_cleaning', 'run_ica_cleaning'],
                                                    ['run_autoreject', 'run_autoreject'],
                                                    ['save_epochs', 'save_epochs'],
                                                    ['plot_and_save_joint', 'plot_and_save_joint'],
                                                    ['concatenate_baseline', 'concatenate_baseline'],
                                                    ['get_event_indices', 'get_event_indices'],
                                                    ['compute_accuracy_from_epochs',
                                                     'compute_accuracy_from_epochs'],
                                                    ['plot_time_decoding', 'plot_time_decoding'],
                                                    ['save_preprocessing_log', 'save_preprocessing_log'],
                                                    ['plot_post_autoreject_erp', 'plot_post_autoreject_erp'],
                                                    ['get_idsess_w_threshold', 'get_idsess_w_threshold'],
                                                    ['plot_temporal_generalization',
                                                     'plot_temporal_generalization'],
                                                    ['plot_with_cluster_highlight',
                                                     'plot_with_cluster_highlight'],
                                                    ['plot_sliding_auc_with_sem',
                                                     'plot_sliding_auc_with_sem'],
                                                    ['read_concat', 'read_concat'],
                                                    ['clean_column_names', 'clean_column_names'],
                                                    ['read_table_auto', 'read_table_auto'],
                                                    ['read_behavior', 'read_behavior'],
                                                    ['read_fit_par', 'read_fit_par'],
                                                    ['get_subject_w1', 'get_subject_w1'],
                                                    ['make_confidence_label', 'make_confidence_label'],
                                                    ['confidence_rule_polarity', 'confidence_rule_polarity'],
                                                    ['confidence_auc_partition_rule',
                                                     'confidence_auc_partition_rule'],
                                                    ['get_behavior_binary_label',
                                                     'get_behavior_binary_label'],
                                                    ['get_behavior_accuracy_label',
                                                     'get_behavior_accuracy_label'],
                                                    ['resolve_decoding_request', 'resolve_decoding_request'],
                                                    ['build_decoding_core_name', 'build_decoding_core_name'],
                                                    ['select_sliding_label', 'select_sliding_label'],
                                                    ['save_standard_sliding_npz',
                                                     'save_standard_sliding_npz'],
                                                    ['_npz_scalar_text', '_npz_scalar_text'],
                                                    ['discover_standard_results',
                                                     'discover_standard_results'],
                                                    ['discover_specialized_results',
                                                     'discover_specialized_results'],
                                                    ['specialized_metadata', 'specialized_metadata'],
                                                    ['matching_metadata', 'matching_metadata'],
                                                    ['TrialAlignmentError', 'TrialAlignmentError'],
                                                    ['crop_generalization_epochs',
                                                     'crop_generalization_epochs'],
                                                    ['validate_generalization_pair',
                                                     'validate_generalization_pair'],
                                                    ['read_generalization_pairs',
                                                     'read_generalization_pairs'],
                                                    ['generalization_result_metadata',
                                                     'generalization_result_metadata'],
                                                    ['validate_generalization_result',
                                                     'validate_generalization_result'],
                                                    ['validate_generalization_matrix',
                                                     'validate_generalization_matrix'],
                                                    ['align_paired_session_trials',
                                                     'align_paired_session_trials'],
                                                    ['read_selected_session_epochs',
                                                     'read_selected_session_epochs'],
                                                    ['load_selected_subject', 'load_selected_subject'],
                                                    ['make_difficulty_label', 'make_difficulty_label'],
                                                    ['print_label_counts', 'print_label_counts'],
                                                    ['get_behavior_sessions_for_subject',
                                                     'get_behavior_sessions_for_subject'],
                                                    ['get_behavior_blocks_by_sessions',
                                                     'get_behavior_blocks_by_sessions'],
                                                    ['id_sess_to_eeg_sess', 'id_sess_to_eeg_sess'],
                                                    ['behavior_sessions_to_eeg_sessions',
                                                     'behavior_sessions_to_eeg_sessions'],
                                                    ['file_has_exact_session', 'file_has_exact_session'],
                                                    ['select_files_by_sessions', 'select_files_by_sessions'],
                                                    ['read_concat_epochs', 'read_concat_epochs'],
                                                    ['get_selection_array', 'get_selection_array'],
                                                    ['strict_length_check', 'strict_length_check'],
                                                    ['min_class_count', 'min_class_count'],
                                                    ['make_fixed_logreg_classifier',
                                                     'make_fixed_logreg_classifier'],
                                                    ['run_sliding_decoding_core',
                                                     'run_sliding_decoding_core'],
                                                    ['run_generalization_core', 'run_generalization_core']]},
 'scripts/py/3.decoding(remote)/utils.py': {'preamble': '"""\n'
                                                        'Created on Wed Nov 19 19:23:06 2025\n'
                                                        '\n'
                                                        '@author: DELL\n'
                                                        '"""\n'
                                                        'from io import StringIO\n'
                                                        'import glob\n'
                                                        'import matplotlib\n'
                                                        "matplotlib.use('Agg')\n"
                                                        'import matplotlib.pyplot as plt\n'
                                                        'from sklearn.model_selection import '
                                                        'StratifiedShuffleSplit\n'
                                                        'import os\n'
                                                        'import numpy as np\n'
                                                        'import mne\n'
                                                        'import common_settings as CS\n'
                                                        'from mne.decoding import SlidingEstimator, '
                                                        'cross_val_multiscore, Scaler, Vectorizer, '
                                                        'LinearModel, GeneralizingEstimator\n'
                                                        'from sklearn.pipeline import make_pipeline\n'
                                                        'from sklearn.preprocessing import StandardScaler\n'
                                                        'from sklearn.linear_model import '
                                                        'LogisticRegressionCV\n'
                                                        'from sklearn.model_selection import '
                                                        'StratifiedKFold\n'
                                                        'import pandas as pd\n'
                                                        'from sklearn.linear_model import '
                                                        'LogisticRegression\n'
                                                        'from mne.decoding import get_coef\n'
                                                        'import re\n',
                                            'definitions': [['get_session_number', 'get_session_number'],
                                                            ['determine_event_id', 'determine_event_id'],
                                                            ['run_ica_cleaning', 'run_ica_cleaning'],
                                                            ['run_autoreject', 'run_autoreject'],
                                                            ['save_epochs', 'save_epochs'],
                                                            ['plot_and_save_joint', 'plot_and_save_joint'],
                                                            ['concatenate_baseline__remote',
                                                             'concatenate_baseline'],
                                                            ['get_event_indices', 'get_event_indices'],
                                                            ['compute_accuracy_from_epochs',
                                                             'compute_accuracy_from_epochs'],
                                                            ['plot_time_decoding', 'plot_time_decoding'],
                                                            ['save_preprocessing_log',
                                                             'save_preprocessing_log'],
                                                            ['plot_post_autoreject_erp__remote',
                                                             'plot_post_autoreject_erp'],
                                                            ['get_idsess_w_threshold',
                                                             'get_idsess_w_threshold'],
                                                            ['plot_temporal_generalization',
                                                             'plot_temporal_generalization'],
                                                            ['plot_with_cluster_highlight',
                                                             'plot_with_cluster_highlight'],
                                                            ['plot_sliding_auc_with_sem',
                                                             'plot_sliding_auc_with_sem'],
                                                            ['read_concat__remote', 'read_concat'],
                                                            ['clean_column_names', 'clean_column_names'],
                                                            ['read_table_auto', 'read_table_auto'],
                                                            ['read_behavior', 'read_behavior'],
                                                            ['read_fit_par', 'read_fit_par'],
                                                            ['get_subject_w1', 'get_subject_w1'],
                                                            ['make_confidence_label',
                                                             'make_confidence_label'],
                                                            ['confidence_rule_polarity',
                                                             'confidence_rule_polarity'],
                                                            ['confidence_auc_partition_rule',
                                                             'confidence_auc_partition_rule'],
                                                            ['get_behavior_binary_label__remote',
                                                             'get_behavior_binary_label'],
                                                            ['get_behavior_accuracy_label',
                                                             'get_behavior_accuracy_label'],
                                                            ['make_difficulty_label',
                                                             'make_difficulty_label'],
                                                            ['print_label_counts', 'print_label_counts'],
                                                            ['get_behavior_sessions_for_subject',
                                                             'get_behavior_sessions_for_subject'],
                                                            ['get_behavior_blocks_by_sessions',
                                                             'get_behavior_blocks_by_sessions'],
                                                            ['id_sess_to_eeg_sess', 'id_sess_to_eeg_sess'],
                                                            ['behavior_sessions_to_eeg_sessions',
                                                             'behavior_sessions_to_eeg_sessions'],
                                                            ['file_has_exact_session',
                                                             'file_has_exact_session'],
                                                            ['select_files_by_sessions',
                                                             'select_files_by_sessions'],
                                                            ['read_concat_epochs__remote',
                                                             'read_concat_epochs'],
                                                            ['get_selection_array', 'get_selection_array'],
                                                            ['strict_length_check', 'strict_length_check'],
                                                            ['min_class_count', 'min_class_count'],
                                                            ['make_fixed_logreg_classifier',
                                                             'make_fixed_logreg_classifier'],
                                                            ['run_sliding_decoding_core',
                                                             'run_sliding_decoding_core'],
                                                            ['run_generalization_core',
                                                             'run_generalization_core']]},
 'scripts/py/3.decoding_discrete/utils.py': {'preamble': '"""\n'
                                                         'Created on Wed Nov 19 19:23:06 2025\n'
                                                         '\n'
                                                         '@author: DELL\n'
                                                         '"""\n'
                                                         'from io import StringIO\n'
                                                         'from pathlib import Path\n'
                                                         'import glob\n'
                                                         'import matplotlib\n'
                                                         "matplotlib.use('Agg')\n"
                                                         'import matplotlib.pyplot as plt\n'
                                                         'from sklearn.model_selection import '
                                                         'StratifiedShuffleSplit\n'
                                                         'import os\n'
                                                         'import numpy as np\n'
                                                         'import mne\n'
                                                         'import common_settings as CS\n'
                                                         'from eeg_baseline import SCHEMA as '
                                                         'PREPROCESSING_SCHEMA, BaselineDataError, '
                                                         'compute_s1_baseline, attach_baseline_metadata, '
                                                         'apply_analysis_baseline, validate_common_epochs, '
                                                         'read_epochs_checked, save_baseline_bank\n'
                                                         'from mne.decoding import SlidingEstimator, '
                                                         'cross_val_multiscore, Scaler, Vectorizer, '
                                                         'LinearModel, GeneralizingEstimator\n'
                                                         'from sklearn.pipeline import make_pipeline\n'
                                                         'from sklearn.preprocessing import StandardScaler\n'
                                                         'from sklearn.linear_model import '
                                                         'LogisticRegressionCV\n'
                                                         'from sklearn.model_selection import '
                                                         'StratifiedKFold\n'
                                                         'import pandas as pd\n'
                                                         'from sklearn.linear_model import '
                                                         'LogisticRegression\n'
                                                         'from mne.decoding import get_coef\n'
                                                         'import re\n',
                                             'definitions': [['get_session_number', 'get_session_number'],
                                                             ['determine_event_id', 'determine_event_id'],
                                                             ['brainvision_marker_code',
                                                              'brainvision_marker_code'],
                                                             ['build_trial_table', 'build_trial_table'],
                                                             ['summarize_trial_timing',
                                                              'summarize_trial_timing'],
                                                             ['print_timing_summary', 'print_timing_summary'],
                                                             ['run_ica_cleaning_raw', 'run_ica_cleaning_raw'],
                                                             ['make_one_epoch', 'make_one_epoch'],
                                                             ['make_task_epochs', 'make_task_epochs'],
                                                             ['save_clean_epochs', 'save_clean_epochs'],
                                                             ['plot_common_baseline_erp',
                                                              'plot_common_baseline_erp'],
                                                             ['run_autoreject_branch',
                                                              'run_autoreject_branch'],
                                                             ['run_ica_cleaning', 'run_ica_cleaning'],
                                                             ['run_autoreject', 'run_autoreject'],
                                                             ['save_epochs', 'save_epochs'],
                                                             ['plot_and_save_joint', 'plot_and_save_joint'],
                                                             ['concatenate_baseline', 'concatenate_baseline'],
                                                             ['get_event_indices', 'get_event_indices'],
                                                             ['compute_accuracy_from_epochs',
                                                              'compute_accuracy_from_epochs'],
                                                             ['plot_time_decoding', 'plot_time_decoding'],
                                                             ['save_preprocessing_log',
                                                              'save_preprocessing_log'],
                                                             ['plot_post_autoreject_erp__discrete',
                                                              'plot_post_autoreject_erp'],
                                                             ['get_idsess_w_threshold',
                                                              'get_idsess_w_threshold'],
                                                             ['plot_temporal_generalization',
                                                              'plot_temporal_generalization'],
                                                             ['plot_with_cluster_highlight',
                                                              'plot_with_cluster_highlight'],
                                                             ['plot_sliding_auc_with_sem',
                                                              'plot_sliding_auc_with_sem'],
                                                             ['read_concat', 'read_concat'],
                                                             ['clean_column_names', 'clean_column_names'],
                                                             ['read_table_auto', 'read_table_auto'],
                                                             ['read_behavior', 'read_behavior'],
                                                             ['read_fit_par', 'read_fit_par'],
                                                             ['get_subject_w1', 'get_subject_w1'],
                                                             ['make_confidence_label',
                                                              'make_confidence_label'],
                                                             ['confidence_rule_polarity',
                                                              'confidence_rule_polarity'],
                                                             ['confidence_auc_partition_rule',
                                                              'confidence_auc_partition_rule'],
                                                             ['get_behavior_binary_label',
                                                              'get_behavior_binary_label'],
                                                             ['get_behavior_accuracy_label',
                                                              'get_behavior_accuracy_label'],
                                                             ['resolve_decoding_request',
                                                              'resolve_decoding_request'],
                                                             ['build_decoding_core_name',
                                                              'build_decoding_core_name'],
                                                             ['select_sliding_label', 'select_sliding_label'],
                                                             ['save_standard_sliding_npz',
                                                              'save_standard_sliding_npz'],
                                                             ['_npz_scalar_text', '_npz_scalar_text'],
                                                             ['discover_standard_results__discrete',
                                                              'discover_standard_results'],
                                                             ['discover_specialized_results__discrete',
                                                              'discover_specialized_results'],
                                                             ['specialized_metadata', 'specialized_metadata'],
                                                             ['matching_metadata', 'matching_metadata'],
                                                             ['TrialAlignmentError', 'TrialAlignmentError'],
                                                             ['crop_generalization_epochs',
                                                              'crop_generalization_epochs'],
                                                             ['validate_generalization_pair__discrete',
                                                              'validate_generalization_pair'],
                                                             ['read_generalization_pairs__discrete',
                                                              'read_generalization_pairs'],
                                                             ['generalization_result_metadata',
                                                              'generalization_result_metadata'],
                                                             ['validate_generalization_result',
                                                              'validate_generalization_result'],
                                                             ['validate_generalization_matrix',
                                                              'validate_generalization_matrix'],
                                                             ['align_paired_session_trials',
                                                              'align_paired_session_trials'],
                                                             ['read_selected_session_epochs',
                                                              'read_selected_session_epochs'],
                                                             ['load_selected_subject',
                                                              'load_selected_subject'],
                                                             ['make_difficulty_label',
                                                              'make_difficulty_label'],
                                                             ['print_label_counts', 'print_label_counts'],
                                                             ['get_behavior_sessions_for_subject',
                                                              'get_behavior_sessions_for_subject'],
                                                             ['get_behavior_blocks_by_sessions',
                                                              'get_behavior_blocks_by_sessions'],
                                                             ['id_sess_to_eeg_sess', 'id_sess_to_eeg_sess'],
                                                             ['behavior_sessions_to_eeg_sessions',
                                                              'behavior_sessions_to_eeg_sessions'],
                                                             ['file_has_exact_session',
                                                              'file_has_exact_session'],
                                                             ['select_files_by_sessions',
                                                              'select_files_by_sessions'],
                                                             ['read_concat_epochs', 'read_concat_epochs'],
                                                             ['get_selection_array', 'get_selection_array'],
                                                             ['strict_length_check', 'strict_length_check'],
                                                             ['min_class_count', 'min_class_count'],
                                                             ['make_fixed_logreg_classifier',
                                                              'make_fixed_logreg_classifier'],
                                                             ['run_sliding_decoding_core',
                                                              'run_sliding_decoding_core'],
                                                             ['run_generalization_core',
                                                              'run_generalization_core']]},
 'scripts/py/3.decoding_nondiscrete/utils.py': {'preamble': '"""\n'
                                                            'Created on Wed Nov 19 19:23:06 2025\n'
                                                            '\n'
                                                            '@author: DELL\n'
                                                            '"""\n'
                                                            'from io import StringIO\n'
                                                            'from pathlib import Path\n'
                                                            'import glob\n'
                                                            'import matplotlib\n'
                                                            "matplotlib.use('Agg')\n"
                                                            'import matplotlib.pyplot as plt\n'
                                                            'from sklearn.model_selection import '
                                                            'StratifiedShuffleSplit\n'
                                                            'import os\n'
                                                            'import numpy as np\n'
                                                            'import mne\n'
                                                            'import common_settings as CS\n'
                                                            'from eeg_baseline import SCHEMA as '
                                                            'PREPROCESSING_SCHEMA, BaselineDataError, '
                                                            'compute_s1_baseline, attach_baseline_metadata, '
                                                            'apply_analysis_baseline, '
                                                            'validate_common_epochs, read_epochs_checked, '
                                                            'save_baseline_bank\n'
                                                            'from mne.decoding import SlidingEstimator, '
                                                            'cross_val_multiscore, Scaler, Vectorizer, '
                                                            'LinearModel, GeneralizingEstimator\n'
                                                            'from sklearn.pipeline import make_pipeline\n'
                                                            'from sklearn.preprocessing import '
                                                            'StandardScaler\n'
                                                            'from sklearn.linear_model import '
                                                            'LogisticRegressionCV\n'
                                                            'from sklearn.model_selection import '
                                                            'StratifiedKFold\n'
                                                            'import pandas as pd\n'
                                                            'from sklearn.linear_model import '
                                                            'LogisticRegression\n'
                                                            'from mne.decoding import get_coef\n'
                                                            'import re\n',
                                                'definitions': [['get_session_number', 'get_session_number'],
                                                                ['determine_event_id', 'determine_event_id'],
                                                                ['brainvision_marker_code',
                                                                 'brainvision_marker_code'],
                                                                ['build_trial_table', 'build_trial_table'],
                                                                ['summarize_trial_timing',
                                                                 'summarize_trial_timing'],
                                                                ['print_timing_summary',
                                                                 'print_timing_summary'],
                                                                ['run_ica_cleaning_raw',
                                                                 'run_ica_cleaning_raw'],
                                                                ['make_one_epoch', 'make_one_epoch'],
                                                                ['make_task_epochs', 'make_task_epochs'],
                                                                ['save_clean_epochs', 'save_clean_epochs'],
                                                                ['plot_common_baseline_erp',
                                                                 'plot_common_baseline_erp'],
                                                                ['run_autoreject_branch',
                                                                 'run_autoreject_branch'],
                                                                ['run_ica_cleaning', 'run_ica_cleaning'],
                                                                ['run_autoreject', 'run_autoreject'],
                                                                ['save_epochs', 'save_epochs'],
                                                                ['plot_and_save_joint',
                                                                 'plot_and_save_joint'],
                                                                ['concatenate_baseline',
                                                                 'concatenate_baseline'],
                                                                ['get_event_indices', 'get_event_indices'],
                                                                ['compute_accuracy_from_epochs',
                                                                 'compute_accuracy_from_epochs'],
                                                                ['plot_time_decoding', 'plot_time_decoding'],
                                                                ['save_preprocessing_log',
                                                                 'save_preprocessing_log'],
                                                                ['plot_post_autoreject_erp__nondiscrete',
                                                                 'plot_post_autoreject_erp'],
                                                                ['get_idsess_w_threshold',
                                                                 'get_idsess_w_threshold'],
                                                                ['plot_temporal_generalization',
                                                                 'plot_temporal_generalization'],
                                                                ['plot_with_cluster_highlight',
                                                                 'plot_with_cluster_highlight'],
                                                                ['plot_sliding_auc_with_sem',
                                                                 'plot_sliding_auc_with_sem'],
                                                                ['read_concat', 'read_concat'],
                                                                ['clean_column_names', 'clean_column_names'],
                                                                ['read_table_auto', 'read_table_auto'],
                                                                ['read_behavior', 'read_behavior'],
                                                                ['read_fit_par', 'read_fit_par'],
                                                                ['get_subject_w1', 'get_subject_w1'],
                                                                ['make_confidence_label',
                                                                 'make_confidence_label'],
                                                                ['confidence_rule_polarity',
                                                                 'confidence_rule_polarity'],
                                                                ['confidence_auc_partition_rule',
                                                                 'confidence_auc_partition_rule'],
                                                                ['get_behavior_binary_label',
                                                                 'get_behavior_binary_label'],
                                                                ['get_behavior_accuracy_label',
                                                                 'get_behavior_accuracy_label'],
                                                                ['resolve_decoding_request',
                                                                 'resolve_decoding_request'],
                                                                ['build_decoding_core_name',
                                                                 'build_decoding_core_name'],
                                                                ['select_sliding_label',
                                                                 'select_sliding_label'],
                                                                ['save_standard_sliding_npz',
                                                                 'save_standard_sliding_npz'],
                                                                ['_npz_scalar_text', '_npz_scalar_text'],
                                                                ['discover_standard_results__nondiscrete',
                                                                 'discover_standard_results'],
                                                                ['discover_specialized_results__nondiscrete',
                                                                 'discover_specialized_results'],
                                                                ['specialized_metadata',
                                                                 'specialized_metadata'],
                                                                ['matching_metadata', 'matching_metadata'],
                                                                ['TrialAlignmentError',
                                                                 'TrialAlignmentError'],
                                                                ['crop_generalization_epochs',
                                                                 'crop_generalization_epochs'],
                                                                ['validate_generalization_pair__discrete',
                                                                 'validate_generalization_pair'],
                                                                ['read_generalization_pairs__discrete',
                                                                 'read_generalization_pairs'],
                                                                ['generalization_result_metadata',
                                                                 'generalization_result_metadata'],
                                                                ['validate_generalization_result',
                                                                 'validate_generalization_result'],
                                                                ['validate_generalization_matrix',
                                                                 'validate_generalization_matrix'],
                                                                ['align_paired_session_trials',
                                                                 'align_paired_session_trials'],
                                                                ['read_selected_session_epochs',
                                                                 'read_selected_session_epochs'],
                                                                ['load_selected_subject',
                                                                 'load_selected_subject'],
                                                                ['make_difficulty_label',
                                                                 'make_difficulty_label'],
                                                                ['print_label_counts', 'print_label_counts'],
                                                                ['get_behavior_sessions_for_subject',
                                                                 'get_behavior_sessions_for_subject'],
                                                                ['get_behavior_blocks_by_sessions',
                                                                 'get_behavior_blocks_by_sessions'],
                                                                ['id_sess_to_eeg_sess',
                                                                 'id_sess_to_eeg_sess'],
                                                                ['behavior_sessions_to_eeg_sessions',
                                                                 'behavior_sessions_to_eeg_sessions'],
                                                                ['file_has_exact_session',
                                                                 'file_has_exact_session'],
                                                                ['select_files_by_sessions',
                                                                 'select_files_by_sessions'],
                                                                ['read_concat_epochs', 'read_concat_epochs'],
                                                                ['get_selection_array',
                                                                 'get_selection_array'],
                                                                ['strict_length_check',
                                                                 'strict_length_check'],
                                                                ['min_class_count', 'min_class_count'],
                                                                ['make_fixed_logreg_classifier',
                                                                 'make_fixed_logreg_classifier'],
                                                                ['run_sliding_decoding_core',
                                                                 'run_sliding_decoding_core'],
                                                                ['run_generalization_core',
                                                                 'run_generalization_core']]},
 'scripts/py/eeg_common_baseline_v2/utils.py': {'preamble': '"""\n'
                                                            'Created on Wed Nov 19 19:23:06 2025\n'
                                                            '\n'
                                                            '@author: DELL\n'
                                                            '"""\n'
                                                            'from io import StringIO\n'
                                                            'from pathlib import Path\n'
                                                            'import glob\n'
                                                            'import matplotlib\n'
                                                            "matplotlib.use('Agg')\n"
                                                            'import matplotlib.pyplot as plt\n'
                                                            'from sklearn.model_selection import '
                                                            'StratifiedShuffleSplit\n'
                                                            'import os\n'
                                                            'import numpy as np\n'
                                                            'import mne\n'
                                                            'import common_settings as CS\n'
                                                            'from eeg_baseline import SCHEMA as '
                                                            'PREPROCESSING_SCHEMA, BaselineDataError, '
                                                            'compute_s1_baseline, attach_baseline_metadata, '
                                                            'apply_analysis_baseline, '
                                                            'validate_common_epochs, read_epochs_checked, '
                                                            'save_baseline_bank\n'
                                                            'from mne.decoding import SlidingEstimator, '
                                                            'cross_val_multiscore, Scaler, Vectorizer, '
                                                            'LinearModel, GeneralizingEstimator\n'
                                                            'from sklearn.pipeline import make_pipeline\n'
                                                            'from sklearn.preprocessing import '
                                                            'StandardScaler\n'
                                                            'from sklearn.linear_model import '
                                                            'LogisticRegressionCV\n'
                                                            'from sklearn.model_selection import '
                                                            'StratifiedKFold\n'
                                                            'import pandas as pd\n'
                                                            'from sklearn.linear_model import '
                                                            'LogisticRegression\n'
                                                            'from mne.decoding import get_coef\n'
                                                            'import re\n',
                                                'definitions': [['get_session_number', 'get_session_number'],
                                                                ['determine_event_id', 'determine_event_id'],
                                                                ['run_ica_cleaning', 'run_ica_cleaning'],
                                                                ['run_autoreject', 'run_autoreject'],
                                                                ['save_epochs', 'save_epochs'],
                                                                ['plot_and_save_joint',
                                                                 'plot_and_save_joint'],
                                                                ['concatenate_baseline',
                                                                 'concatenate_baseline'],
                                                                ['get_event_indices', 'get_event_indices'],
                                                                ['compute_accuracy_from_epochs',
                                                                 'compute_accuracy_from_epochs'],
                                                                ['plot_time_decoding', 'plot_time_decoding'],
                                                                ['save_preprocessing_log',
                                                                 'save_preprocessing_log'],
                                                                ['plot_post_autoreject_erp',
                                                                 'plot_post_autoreject_erp'],
                                                                ['get_idsess_w_threshold',
                                                                 'get_idsess_w_threshold'],
                                                                ['plot_temporal_generalization',
                                                                 'plot_temporal_generalization'],
                                                                ['plot_with_cluster_highlight',
                                                                 'plot_with_cluster_highlight'],
                                                                ['plot_sliding_auc_with_sem',
                                                                 'plot_sliding_auc_with_sem'],
                                                                ['read_concat', 'read_concat'],
                                                                ['clean_column_names', 'clean_column_names'],
                                                                ['read_table_auto', 'read_table_auto'],
                                                                ['read_behavior', 'read_behavior'],
                                                                ['read_fit_par', 'read_fit_par'],
                                                                ['get_subject_w1', 'get_subject_w1'],
                                                                ['make_confidence_label',
                                                                 'make_confidence_label'],
                                                                ['confidence_rule_polarity',
                                                                 'confidence_rule_polarity'],
                                                                ['confidence_auc_partition_rule',
                                                                 'confidence_auc_partition_rule'],
                                                                ['get_behavior_binary_label',
                                                                 'get_behavior_binary_label'],
                                                                ['get_behavior_accuracy_label',
                                                                 'get_behavior_accuracy_label'],
                                                                ['resolve_decoding_request',
                                                                 'resolve_decoding_request'],
                                                                ['build_decoding_core_name',
                                                                 'build_decoding_core_name'],
                                                                ['select_sliding_label',
                                                                 'select_sliding_label'],
                                                                ['save_standard_sliding_npz',
                                                                 'save_standard_sliding_npz'],
                                                                ['_npz_scalar_text', '_npz_scalar_text'],
                                                                ['discover_standard_results__preprocessing',
                                                                 'discover_standard_results'],
                                                                ['TrialAlignmentError',
                                                                 'TrialAlignmentError'],
                                                                ['align_paired_session_trials',
                                                                 'align_paired_session_trials'],
                                                                ['make_difficulty_label',
                                                                 'make_difficulty_label'],
                                                                ['print_label_counts', 'print_label_counts'],
                                                                ['get_behavior_sessions_for_subject',
                                                                 'get_behavior_sessions_for_subject'],
                                                                ['get_behavior_blocks_by_sessions',
                                                                 'get_behavior_blocks_by_sessions'],
                                                                ['id_sess_to_eeg_sess',
                                                                 'id_sess_to_eeg_sess'],
                                                                ['behavior_sessions_to_eeg_sessions',
                                                                 'behavior_sessions_to_eeg_sessions'],
                                                                ['file_has_exact_session',
                                                                 'file_has_exact_session'],
                                                                ['select_files_by_sessions',
                                                                 'select_files_by_sessions'],
                                                                ['read_concat_epochs', 'read_concat_epochs'],
                                                                ['get_selection_array',
                                                                 'get_selection_array'],
                                                                ['strict_length_check',
                                                                 'strict_length_check'],
                                                                ['min_class_count', 'min_class_count'],
                                                                ['make_fixed_logreg_classifier',
                                                                 'make_fixed_logreg_classifier'],
                                                                ['run_sliding_decoding_core',
                                                                 'run_sliding_decoding_core'],
                                                                ['run_generalization_core',
                                                                 'run_generalization_core']]}}
