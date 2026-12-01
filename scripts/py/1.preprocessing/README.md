# EEG 预处理

本目录把 BrainVision 连续 EEG 处理为带共同 S1 基线来源的 ICA-clean epochs，供后续 ERP、解码及长窗重建使用。预处理和服务器任务生成的说明统一在本文件。整体流程见 [Python 总览](../README.md)。

## 文件用途

| 文件 | 用途 |
| --- | --- |
| `2.0.preprocessing_aftersoto.py` | 当前单被试预处理；修改顶部变量后直接执行，各记录依次处理 |
| `2.1.generate_preprocessing_aftersoto.py` | 为每名被试生成一份定制 Python 和一份 Slurm shell，不自动提交 |
| `common_settings.py` | 滤波、ICA、事件、epoch 和共同基线参数 |
| `utils.py`、`eeg_baseline.py` | trial 结构校验、ICA、epoch 保存、共同基线和审计工具 |
| `preprocessing_utils.py` | 其他预处理辅助函数 |
| `1.0.preprocessing.py`、`task1_stim_autoreject_erp.py` | 较早版本；含旧路径和复制父级依赖的逻辑，不作为当前批处理模板 |
| `run_after_sub48_queue.py`、`_queued_preprocessing_aftersoto_sub50.py` | 特定批次的旧本地排队工具/副本；完成判据与被试写死，不作为通用服务器入口 |

## 当前处理流程与数据定义

1. 读取 `data/eeg/subXX/*/*.vhdr`，设置 `standard_1020` montage。
2. 对 EEG 做低于 Nyquist 的 50 Hz 倍频陷波及 **1–30 Hz** FIR 滤波，采用平均重参考。
3. 校验每个 trial 的六个事件：S1 onset、S1 offset、R1、S2 onset、S2 offset、R2。刺激结束码必须为对应 onset code + 6；事件采样点严格递增，事件总数必须完整成组。
4. 在该 session/记录的连续数据上拟合并应用一次 ICA。当前配置为 Infomax、`n_components=.99`、固定随机种子，自动 EOG/muscle 排除可由手动列表覆盖。
5. 在 ICA-clean 连续数据上分别截取 S1 `[-1.2,0.3]`、R1/R2 `[-0.5,0.3]`、S2 `[-0.42,0.3]` 秒；`baseline=None`、`detrend=None`，保留真实锁时时间轴。
6. 按同一 trial 的 S1 `[-1.2,0]` 秒计算逐通道基线均值，并随四类 epochs 的 metadata 保存。
7. 保存 clean FIF、trial/timing 审计和 ERP 图。默认关闭 AutoReject；开启时另存次要 AR 结果。

**当前2.0保存路径没有降采样操作。** 后续解码读取时才按各分析的 `resample_hz` 降采样，例如100 Hz；这与平均重参考是两个不同步骤。

共同 S1 均值在保存 clean FIF 前不扣除；绘图会在副本上校正，解码按分析设置在读取时校正。四类 epoch 不再物理拼接 S1 波形。缺失/错误 marker 或 epoch 丢失会中止，不能靠截到相同长度替代 trial 对齐。刺激0.3秒和 R1→S2 0.42秒是名义时长，偏差记录到 timing QC；当前代码不因超出名义时长容差单独排除 trial。

## 单被试直接运行

修改 `2.0.preprocessing_aftersoto.py` 顶部，例如：

```python
subject = 'sub18'
RUN_AUTOREJECT = False
```

从本目录运行，原脚本主入口的 `../../..` 指向项目根：

```bash
cd /home/ChenQi_13/xiangmu/scripts/py/1.preprocessing
/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python -u 2.0.preprocessing_aftersoto.py
```

这是修改变量后直接执行的入口，当前没有 `--subject`、`--project-root`、`--no-autoreject` 等命令行参数。依赖包括 MNE、NumPy、pandas、Matplotlib、SciPy、scikit-learn；开启 AR 才需要对应 AutoReject 依赖。使用本流程配套的 settings/utils/baseline 模块，避免与其他目录的同名模块混用。

## 服务器批量生成与提交

服务器目录需同时包含 `2.0`、`2.1`、`common_settings.py`、`utils.py`、`eeg_baseline.py`。生成器只依赖 Python 标准库，预处理作业依赖完整分析环境。

修改 `2.1` 顶部设置：

```python
subjects = "auto"  # 或 "sub18"、["sub18", "sub25"]
conda_env = "/home/ChenQi_13/miniconda3/envs/decoding_env"
n_jobs = 4
mem = 5  # 每CPU 5GB；4CPU共20GB
run_tag = "run1"
```

```bash
cd /home/ChenQi_13/xiangmu/scripts/py/1.preprocessing
python3 2.1.generate_preprocessing_aftersoto.py
cd bash_preprocessing_aftersoto_run1
sbatch proc_sub18.sh
```

全部提交可在生成目录执行：

```bash
for file in proc_sub*.sh; do [ -f "$file" ] && sbatch "$file"; done
```

`auto` 只扫描有 `*/*.vhdr` 的 `sub数字` 目录，不判断是否已经处理完成。每个被试一份 `preprocess_subXX.py` 和 `proc_subXX.sh`；被试内各 session 顺序执行。生成目录还包含共享依赖与 `outputs/`，位置固定在本预处理目录内。已有任务目录拒绝覆盖，改源码后应修改 `run_tag` 重新生成；现有 Python 副本不会自动更新。

shell 使用 `#!/bin/bash -l`、Conda绝对路径、`python3 -u` 和 `SLURM_SUBMIT_DIR`，应从生成目录用 `sbatch` 提交。`LOKY_MAX_CPU_COUNT` 限制 joblib 的 `n_jobs=-1`，底层数学库线程设为1；CPU申请数不表示ICA各阶段一定全部占满。

## 输出与覆盖

| 位置 | 内容 |
| --- | --- |
| `data/clean_EEG/subXX/clean_epochs_task1_ICA_*` | S1 clean epochs |
| 同目录 `clean_epochs_response1_ICA_*`、`clean_epochs_task2_ICA_*`、`clean_epochs_response2_ICA_*` | R1、S2、R2 clean epochs |
| `data/clean_EEG/subXX/preprocessing_audit/<recording>/` | `s1_baseline_mean.npz`、`trial_table.csv`、`timing_summary.csv`、`manifest.json` |
| `figures/preprocessing_dual/subXX/` | ICA排除成分图及ERP图 |
| 生成目录的 `outputs/` | `out_subXX_作业号.txt`、`err_subXX_作业号.txt` |

当前2.0总是覆盖对应同名clean FIF；`process_recording` 的 `overwrite` 参数不提供防覆盖保护。不要同时重复提交同一被试或在下游读取时重写其输入。主要 clean 文件不经过 AutoReject；开启AR另有 `AR_epochs_*` 和拒绝日志，不替换 clean 文件。

当前 `run_ica_cleaning_raw` 返回ICA对象并保存排除成分图，manifest记录 `ica_exclude`，**没有直接保存ICA模型 `*-ica.fif` 或 `ica_decisions.json`**。clean epochs 中的 `ICA` 文件名不代表可供长窗重建的ICA模型。长窗时频重建及补算ICA见 [时频说明](../5.time_frequency/README.md)。

## 共同基线与验证入口

共同基线协议、metadata字段、重复校正检查见 [共同S1基线说明](../eeg_common_baseline_v2/README.md)。本目录使用自己的模块副本；那个目录是历史协议保存版，不应直接覆盖当前模块。测试从项目根目录运行：

```bash
python -m unittest discover -s scripts/py/1.preprocessing/tests -v
```

测试覆盖任务扫描、生成、防覆盖、依赖导入与流程保留；真实数据质量还需核对 trial 数、timing QC、ICA排除和ERP。生成器不会读取EEG或自动提交Slurm。
