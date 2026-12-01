# ICA补算与已有epochs一致性校验

用户明确选择：先补算sub21的ICA并校验，单独保存，不覆盖旧数据。现有clean_epochs_*_ICA*-epo.fif是分段数据，不含ICA分解。新模型必须标明refit，不能宣称找回原模型。

新增`0.0.refit_ica_and_verify.py`入口和`ica_refit.py`模块；已有TFR算法、find_source唯一性约束、波形容差和预处理源码不修改。默认sub21/discrete，默认原始root为data/eeg/sub21以避开data/eeg/eeg副本。读取当前类别S1/S2的reference_catalog；参考数据与每条记录的data/clean_EEG/sub21/preprocessing_audit/<recording>/manifest.json均为只读输入。

设置来源由`--settings-path`明确指定，默认scripts/py/1.preprocessing/common_settings.py。读取fmin/fmax、filter_args、ica_args，记录文件SHA256与使用值；用户可改为当时生成任务中的设置副本。必须有固定整数random_state；只支持当前主预处理的整条记录ICA流程，不偷偷加入ICA专用高通、decim或新的坏通道策略。核对分析滤波截止与参考info一致。恢复参考蒙太奇，notch 50..250Hz（排除Nyquist附近）、分析滤波、平均参考，再按原流程compute_raw_covariance并拟合mne.preprocessing.ICA；filter n_jobs可作计算资源设置。

不重新检测或重选成分；每recording必须有complete manifest，使用其中ica_exclude整数列表，核对clean_files的S1/S2名称与参考一致，检查排除编号界限。当前历史流程没有持久坏通道插值策略；对额外/缺失EEG通道、参考bad通道、滤波设置不一致等不猜测，明确拒绝。

每recording先在内存应用新ICA，调用现有verify_reconstruction校验S1/S2。然后把模型和ica_decisions.json写到临时区，使用现有reconstruct_raw重新读取并应用保存模型，再校验两锁，以证明后续TFR入口可实际复现。沿用rtol=5e-5、atol=1e-10V，不放宽。失败停止，最终ICA根目录不留下任何可被find_source误用的候选fif。

全部recording双阶段校验成功才一次发布`results/tfr_ica_refit_verified/sub21/<recording>/<recording>-ica.fif`、同目录ica_decisions.json和详细report。临时目录位于ICA根目录之外；status/report记录pending/failed/verified，失败保留错误与来源但不发布模型。默认拒绝覆盖已有发布或状态；重试用新的output-root。所有已有raw、clean FIF、预处理审计、旧ICA和解码/TFR结果保持只读。

记录raw/BrainVision关联源、settings、manifest、reference的fingerprint，前后复查输入未变；模型、exclude、库版本、配置、每次校验的最大差值均可审计。validate失败的attempt不能当作可用ICA。首次只生成/运行sub21的Slurm任务；不在本机真实原始数据上拟合，不自动提交服务器。

验证使用真实MNE合成raw/FIF：成功的固定seed重拟合、保存重读复现、参考篡改拒绝、排除编号/配置错误拒绝、输入不变、失败不泄漏模型、覆盖保护和CLI预检。运行整个TFR测试目录并独立审查。
