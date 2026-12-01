# 早期统计分析草稿

本目录保存 `2.0.statistical_analysis.py` 及旧公共配置，尝试对Task1左右刺激的Morlet功率作条件比较。它是未完成的早期草稿，不作为可直接运行的正式分析入口。

## 当前状态

代码仍含不完整的 `mne.read_epoch`、未定义或不适用的 `CS.clean_epochs_task1` / `CS.events`、旧事件参数及相对路径；导入时会复制上级的common_settings.py和utils.py。草稿预期使用7–28Hz、比率基线及100次置换，这不是当前正式TFR的设置，也没有完成来源/试次对齐验证。本次只整理说明，没有修复或执行该草稿。

## 当前可用入口

- 正式逐试次功率：[5.time_frequency](../5.time_frequency/README.md)。
- 解码与组簇检验：[discrete](../3.decoding_discrete/README.md) / [nondiscrete](../3.decoding_nondiscrete/README.md)。
- 路径与公共操作：[Python总览](../README.md)。

重新开发本草稿时需独立核验FIF读取、事件定义、trial身份、通道/频率邻接、统计单位与多重比较范围。
