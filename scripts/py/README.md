# Python 数据处理与 EEG 分析

本页集中公共约定、根目录工具、ERP、服务器提交与组图重绘。具体分析方法与脚本编号在所属文件夹的唯一 `README.md` 中维护。

当前 EEG 组水平流程只分析 discrete。组图及统计保留 discrete 内部的 early/late、高低信心、难易等比较；nondiscrete 与类别间差异属于历史分析，现有数据和归档用于追溯。

## 目录导航

| 目录 | 内容 |
| --- | --- |
| [1.preprocessing](1.preprocessing/README.md) | 原始EEG预处理、共同S1基线及任务生成 |
| [2.statistical_analysis](2.statistical_analysis/README.md) | 早期未完成统计草稿的状态与限制 |
| [3.decoding_discrete](3.decoding_discrete/README.md) | discrete的sliding、泛化、通道、点线及PFI |
| [3.decoding_nondiscrete](3.decoding_nondiscrete/README.md) | 历史 nondiscrete 分析及结果追溯 |
| [3.decoding](3.decoding/README.md) | 原clean_EEG管线及历史结果维护 |
| [3.decoding(remote)](3.decoding%28remote%29/README.md) | 独立历史服务器版本及ERP2×2 |
| [4.behavior_analysis](4.behavior_analysis/README.md) | 人类信心效应、分箱与阈值检查 |
| [5.time_frequency](5.time_frequency/README.md) | S1/S2逐试次2–30Hz功率及ICA校验 |
| [eeg_common_baseline_v2](eeg_common_baseline_v2/README.md) | 共同S1均值协议与历史模块 |
| [shared](shared/README.md) | 公共utils与配置的统一维护源、目录差异及同步规则 |
| [R行为模型](../R/README.md) | 噪声估计、模型拟合、trial-level预测 |
| [RNN和模拟](../../simulations_rnn_adjusted/README.md) | 严格行为LOSO和独立MNIST模拟 |

## 公共约定与环境

本地根目录为 `D:/xiangmu`，服务器为 `/home/ChenQi_13/xiangmu`。新入口通常按 `__file__` 定位；旧脚本保留cwd相对路径或固定Windows路径，应在所属目录运行并核对顶部变量。各目录可能分别有 `utils.py`、`common_settings.py`、`eeg_baseline.py`，同步时保持同一套依赖。

| 名称 | 当前含义 |
| --- | --- |
| s1 / r1 / s2 | Task1刺激 / Task1反应 / Task2刺激锁时 |
| acc1 / acc2 | 两次决策各自的正确性 |
| w1分类 | 高信心 `abs1 >= w1` 为1，低信心 `abs1 < w1` 为0，等号归高 |
| acc简写 | 由锁时选择默认正确性列，以保存的实际目标为准 |
| early / late | session 1–2 / 3–4 |
| sliding / generalization | 逐时间点曲线 / 训练时间×测试时间矩阵 |

标准w1在S2锁时仍按既定 `abs1` 定义；历史confidence2等专门目标可能使用abs2。锁时、目标和筛选条件独立，不能随锁时更换标签或统一替换难度/门控条件的大小于号。行数相同不代表试次对齐，应核对session、原trial身份与事件。

当前共同基线格式为 `s1-common-mean-v2`：保存S1来源均值，分析时扣除后再裁窗/降采样。旧S2拼接基线前缀不是连续S2波形，格式与迁移见[基线README](eeg_common_baseline_v2/README.md)。

解码使用 `decoding_env`，TFR使用独立 `tfr_env` 和锁定依赖，RNN另需PyTorch。先检查实际解释器和包导入路径，不能只看终端的 `(base)`。

```bash
source /home/ChenQi_13/miniconda3/etc/profile.d/conda.sh
conda activate /home/ChenQi_13/miniconda3/envs/decoding_env
/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python -c "import sys,mne,sklearn,seaborn; print(sys.executable); print(mne.__version__,sklearn.__version__,seaborn.__version__)"
```

Slurm作业使用 `#!/bin/bash -l`、绝对Conda环境、账户ChenQi_13，不依赖module。CPU并行数应与申请匹配；先按实际缺包处理，不为绘图盲目升级整套环境。生成任务不等于提交任务；六类泛化中部分生成器输出SSH脚本而非Slurm脚本，详见分类README。

## 公共代码统一维护

`shared/utils.py` 和 `shared/common_settings.py` 是公共函数、参数的唯一维护源。相同实现只保留一份；类别文件后缀、数据目录、原版/remote/统计草稿的必要差异，通过源文件末尾的 `__module_profiles__` 显式选择。它们是供同步工具读取的源码模板，不应当作分析入口直接导入。

原目录中的9份 `utils.py`、8份 `common_settings.py` 继续作为可独立运行的副本保留，生成器仍按原方式复制它们及 `eeg_baseline.py`。这样现有定制Python/shell无需额外运行依赖，CS对象在不同类别间独立，配置常量和函数实体也仍能参与AST检查、源码指纹和来源校验。

维护公共代码时先改shared内的对应定义，再从项目根执行：

```powershell
python scripts/py/sync_common_modules.py --write
python scripts/py/sync_common_modules.py --check
```

不带参数或用 `--check` 只检查，不写文件；`--write` 才同步。同步工具需要Python3.9或更新版本，生成的模块保持Python3.8语法兼容。仅修改某个运行目录副本会在检查时报告DRIFT，下次同步会被维护源覆盖。每次方法修改还应运行相应分析测试；同步通过只说明副本一致。

本次清理只移除确认无活动调用的旧准确率辅助、未用分类器工厂和绘图函数，并去除配置中的未用glob/mne/utils导入及重复FIT_PAR_FILENAME。旧统计模块仍需要的3个辅助函数、淘汰代码仍使用的get_idsess_w_threshold、对外重导出的CS/plt/基线API均保留。hard/easy、信心、目标、窗口、基线、模型/CV、并行默认值和路径维持各目录原值；备份和淘汰快照不参与同步。

本地同步不会改变服务器或已生成任务中的旧副本；后续部署应同步完整配套源码，再生成新任务。需要源码哈希校验的活动批次结束前不要覆盖服务器依赖。测试过的模板及当前副本应一同保存；不要把旧ZIP重新解压当作获得最新公共代码。

## 根目录工具

| 文件 | 用途 |
| --- | --- |
| `1.convert_files_to_xlsx.py`、`2.merge_sub_excel.py`、`3.merge_all*.py` | 行为文本转表格、被试/session与全体合并 |
| `remove_tRelease.py`、`4.tResp.py`、`5.acc.py` | 旧字段清理、反应时与正确率汇总 |
| `VMRK_check.py` | 检查BrainVision marker |
| `plot_clean_epochs_erp.py` | 正确试次区域ERP，见下节 |
| `audit_confidence_label_results.py` | 只读审计标签规则、方向及结果元数据 |
| `check_failed_sliding_inputs.py` | 只读查看hard条件/点线输入的缺失与跳过原因 |
| `check_sliding_group_plot_style.py` | 检查源码入口、样式、轴及图例几何 |
| `confidence_correction_slurm.py` | 冻结信心修正任务、白名单清理、分阶段Slurm提交 |
| `build_confidence_label_bundle.py` | 打包当前源码与统一说明供同步 |
| `sync_common_modules.py` | 从shared维护源同步或检查各目录的独立公共模块副本 |
| `confidence_haufe_stages.py`、`submit_confidence_haufe_stages_slurm.sh` | discrete的S1/R1→S2留出Haufe三阶段图及Slurm提交 |

## 行为表整理

### 文本转 Excel

`1.convert_files_to_xlsx.py` 递归扫描行为目录，把无扩展名/文本实验结果读取为表格并在原位置保存 `.xlsx`。默认尝试 GBK，代码中也包含其他编码回退。

脚本当前在 `__main__` 中设置 `working_dir`，运行前先改为实际行为数据目录：

```powershell
python .\1.convert_files_to_xlsx.py
```

如果同名 `.xlsx` 已存在，脚本可能覆盖它；建议先备份原始数据。

### 被试内合并

`2.merge_sub_excel.py` 给实验文本赋予以下列名并合并同一被试/不同 session：

```text
id_sess, block, trial, dual, lines_first, decision, task,
side, coherence, mu, meanTilt, sdTilt, tOn, tOff, rr, acc, tResp
```

当前入口同样使用脚本内 `working_dir`，并可能将合并结果写回输入目录。

### 全体合并

- `3.merge_all.py`：合并目录下各被试 Excel，构造 `seq` 等字段并输出 `data.csv`；
- `3.merge_all_sess.py`：保留/整理 session 信息的版本，当前包含固定输出路径；
- `remove_tRelease.py`：用于清理旧数据中额外的按键释放字段；
- `4.tResp.py`、`5.acc.py`：反应时与正确率的辅助汇总。

合并完成后应至少检查每位被试、每个 session、每个 task 的 trial 数，以及 `dual`、`decision`、`acc` 和 `tResp` 是否存在异常缺失。

<a id="erp"></a>
## 正确试次区域ERP

入口：`plot_clean_epochs_erp.py`。默认读取 `data/clean_EEG`，输出到
`figures/erp_correct_roi_by_subject_session`。每名被试一张图：全部 9 个区域，
左列 S1、右列 S2，各子图叠加 session 3（蓝）与 session 4（红）。
默认显示 −200～+300 ms，正电位向上；同一区域的 S1/S2 共用纵轴范围。

### 运行

本机环境：`D:\Anaconda\envs\mne_env\python.exe`，Python 3.8、MNE 1.6.1。
从项目目录 `D:\xiangmu` 运行：

```powershell
# 新版默认：全部被试、全部区域、S1/S2 各自正确 trial
& 'D:\Anaconda\envs\mne_env\python.exe' 'scripts\py\plot_clean_epochs_erp.py'

# 指定被试
& 'D:\Anaconda\envs\mne_env\python.exe' 'scripts\py\plot_clean_epochs_erp.py' --subjects sub18 sub19

# 指定 session 和显示范围（秒）
& 'D:\Anaconda\envs\mne_env\python.exe' 'scripts\py\plot_clean_epochs_erp.py' --sessions 3 4 --tmin -0.2 --tmax 0.3

# 原来的逐通道 S1/S2（O*）、R1/R2（P*）模式
& 'D:\Anaconda\envs\mne_env\python.exe' 'scripts\py\plot_clean_epochs_erp.py' --analysis channels

# ERP 测试
& 'D:\Anaconda\envs\mne_env\python.exe' -m unittest discover -s 'scripts\py\tests' -p 'test_*erp*.py' -v
```

支持 `--data-dir`、`--output-dir`、`--behavior-file`、`--raw-dir`、`--roi-set all/primary`、
`--include-bads`、`--dpi`；详见 `--help`。默认路径基于脚本位置。
其他机器需 MNE >= 1.6、NumPy、pandas、Matplotlib，并保留同目录的
`erp_behavior.py`、`erp_regions.py` 和 `eeg_baseline.py`。

### 区域与时间窗

| 成分 | 区域 | 实际平均通道 | 时间窗 |
|---|---|---|---|
| P1 | 枕区 | Oz、O1、O2 | 80–120 ms |
| P1 | 枕顶区 | PO7、PO8、POz | 80–120 ms |
| P1 | Pz 补充区域 | Pz | 80–120 ms |
| N1 | 枕顶区 | P7、P8、PO7、PO8 | 120–200 ms |
| N1 | 前部额中央区 | Fz、Cz | 120–200 ms |
| P2 | 额中央区 | Fz、Cz、F1、F2、FC1、FC2 | 170–260 ms |
| P2 | 后部区域 | POz、Oz、O1、O2 | 170–260 ms |
| P300 | 中央顶区 | Cz、CPz、Pz、P1、P2、CP1、CP2 | 300–500 ms |
| P300 | 备选电极组 | Fz、C3、Cz、C4、Pz、Oz | 300–500 ms |

用户确认 FCz 是采集参考电极；现有 FIF 未保存 FCz 波形，故包含它的区域使用其余
实际记录电极，图与 CSV 中注明 `FCz: reference`。不补零参与区域平均。
区域均值对每个电极等权。除 FCz 这一明确参考电极外，缺少或排除其他指定电极时，
区域标记为 `missing_channels`，不静默改变区域定义。

用户要求 P300 区域也画，但暂时保持到 +300 ms：脚本绘制这些区域的现有波形，
标注 `P300 window unavailable`，完整 300–500 ms 成分均值留空（`insufficient_time`）。
图中灰色阴影标示有数据覆盖的成分时间窗；300 ms 单个点不作为 P300 时间窗均值。

### 正确 trial、session 与平均

S1 对应 task1，仅保留 `acc1 == 1`；S2 对应 task2，仅保留 `acc2 == 1`。
两者分别筛选，不要求两道任务同时正确。只读 `clean_epochs_*`，不混入 AR epochs；
不按难度、置信度或反应方向另外筛选。

先在“被试 × 事件 × session × 通道”内对正确 trial 平均，再对区域通道等权平均。
不跨被试平均，不合并 S1/S2 或 session。若同一个 session 有多文件，通道 ERP
按正确 trial 数加权合并，并检查通道集合、时间网格与基线来源。

行为源默认为 `data/behavior_for_behavior/data_wide_wmPred.txt`（分号分隔）。
选择被试编号和 `id_sess` 末尾对应的 session；要求每个被试/session 有唯一行为块。
用 `data/eeg/{subject}/*/{recording}_sessN-raw.vmrk` 校验六标记 trial 结构、
R1/R2 response 顺序与行为表 `r1/r2` 一致，再按 FIF 的事件 sample/code 映射 trial。
原始 EEG 波形不加载、不重新预处理。旧 S1 的 `selection` 是原始事件位置，旧 S2
的 `selection` 已重置，因此不直接当作行为 trial 编号；drop log 中的 AutoReject
状态也不用来再次筛选 clean epochs。匹配错误会报告并返回非零退出码。

session 奇偶对应刺激类型顺序变化，所以同一 S1/S2 的 session 3/4 差异也包含
刺激类型顺序差异，图保留各自 session 标签。

### 基线和时间轴

旧格式刺激 FIF 的结构为：S1 1501 点，真实时间 −1.2～0.3 s；S2 1922 点，其中
前 1201 点为拼接 S1 基线，后 721 点为真实 S2（−0.42～0.3 s），采样率 1000 Hz。
S1 扣除自身 [−1.2,0] s（含端点）均值；S2 扣除保存的拼接 S1 基线均值，按样本数
移除前缀并恢复真实时间轴，避免包含端点造成的一个采样点偏移。
平均后扣平均基线，与逐 trial 扣基线再平均等价。筛选和绘图不更改输入 FIF。

旧 S2 基线来自原预处理的 ICA 前数据，目标波形来自 ICA 后；此脚本使用现有文件
保存的基线。严格共同 S1 基线需重新运行新版预处理。新版 `s1-common-mean-v2`
文件由 `eeg_baseline.py` 校验并扣除保存的 S1 均值；同一被试禁止混用新旧格式。

FIF 中已标记 bad 的通道默认排除，可用 `--include-bads` 纳入。
外部 `data/clean_EEG/坏道.txt` 只作图和记录提示，不自动改变数据。
sub19 的 O1 在外部笔记中但在 FIF 中未标记，相关区域图上带星号。

### 输出

- 每名被试：`subXX_S1S2_correct_ROI_sess3-4.png`，9 行 × 2 列。
- 每名被试：`subXX_correct_ROI_sess3-4.npz`，包含完整真实时间轴、通道 ERP、
  区域 ERP（伏特）、正确 trial 数、实际区域通道和基线来源。
- `erp_roi_manifest.csv`：每个被试/事件/session 的输入、trial 总数与正确数、格式、时间范围。
- `erp_trial_selection.csv`：每个 epoch 对应的行为 trial、正确性、保留标记、原始 marker 和匹配方法。
- `erp_component_means.csv`：各区域完整成分窗口的平均幅值（µV）、窗口点数、实际通道、
  参考电极、缺失通道和状态；当前 P300 的均值留空。

`--tmin`/`--tmax` 仅限制图中显示，数值文件仍保存完整真实时间段。
重复运行会更新相同被试/session 的同名结果；根目录 CSV 记录本次运行范围。
只运行子集后，其他被试的旧文件仍保留。旧逐通道模式输出到原来的
`figures/erp_by_subject_session`。


<a id="sliding-all-replot"></a>
## Sliding组图统一重绘

当前批量重绘只运行 `3.decoding_discrete` 的组水平入口，图片直接平铺到 `figures/group_sliding_category_comparison/`。该历史目录名继续使用，当前图片只含 discrete 及其内部对比。八种旧 `.1` 文件名继续兼容手动命令，也已改为 discrete 单组分析。文件名保留分析族、条件、类别及短哈希；同一图的PNG/PDF使用相同名称，重复运行覆盖同名图。数值结果继续使用各自的results目录，自定义输出按调用者指定路径保存。

`group_plot_style.py`统一显示 `ROC AUC`；S1/S2横轴为 `Time to stimulus (s)`，R1/R2为 `Time to response (s)`。R²、解释方差及差值保留各自指标。无网格、无上/右边框；best图例在数据轴右侧的独立区域，legend不显示人数。规则时间轴可向相邻十进制刻度补齐，但延伸不超过一个采样间隔及总跨度2%；例如真实末点0.29s显示至0.30s，不改变数据坐标。

`sliding_group_all_flat_20261119.zip` 记录旧的原版、双类别及合图部署范围。2026-11-25 的当前源码改为 discrete 流程，旧 ZIP 不包含这次变更。

```bash
bash /home/ChenQi_13/xiangmu/scripts/py/submit_all_sliding_group_replots.sh --dry-run
bash /home/ChenQi_13/xiangmu/scripts/py/submit_all_sliding_group_replots.sh --max-concurrent 4
```

默认10个 discrete 组任务，覆盖4、8、12、16、20、24、33、34、39、43。all/session的旧条件分支在对应任务内顺序执行，8.0使用原生九条件批处理。点线cross保留三目标的现有定义，缺少单被试结果时记录原分析原因。八个 `.1` 可单独运行，默认批次使用对应 `.0`，避免重复计算。

33/34读取现有OOF预测，缺缓存记录SKIP。其他组入口从单被试结果重新计算组统计，覆盖相应组NPZ/CSV。45 LOSO和47行为难度若有现成 discrete 的group.npz，会追加缓存重绘任务，沿用原显著性mask、SD/SEM和规则身份。缺失的45/47缓存列于skips.tsv。

每个作业1CPU、16G，默认并发4。运行信息写入 `latest_all_sliding_group_replot_run.txt` 指向的目录；`task_index.tsv`记录实际清单，`skips.tsv`列跳过项，`markers/*.DONE|*.ERROR|*.SKIP`和exit_code记录脚本退出状态。DONE只证明脚本正常退出，仍需检查条件级ERROR及各条件status。

```bash
ROOT=/home/ChenQi_13/xiangmu
RUN=$(cat "$ROOT/scripts/py/latest_all_sliding_group_replot_run.txt")
squeue -r -j "$(cat "$RUN/job_id.txt")" -o "%.20i %.20j %.10T %.12M %R"
find "$RUN/markers" -maxdepth 1 -name '*.DONE' | wc -l
find "$RUN/markers" -maxdepth 1 -name '*.SKIP' | wc -l
grep -HnE 'Traceback|\[ERROR\]|unbound variable|oom-kill|Killed' "$RUN"/logs/* || true
```

绘图模块可通过 `check_sliding_group_plot_style.py`核对源码和样式。归档/淘汰快照、单被试图、泛化二维矩阵及ERP曲线采用各自入口。旧目录中的历史图保留其原有分析身份。

41.0单独生成 discrete 的三阶段PFI地形图，保留PFI>0的空间×阶段簇检验。PFI运行方法见[PFI章节](3.decoding_discrete/README.md#pfi-stages)。旧v2/v3重绘脚本转入当前批量入口；旧26任务、双类别36任务均是历史批次范围。

<a id="dot-line-within-slurm"></a>
## 四条件内部w1解码的Slurm批次

42/43系列计算 discrete 被试的任务一点/线、任务二点/线各自内部的80/20交叉验证，每人4组。方法及文件说明见[分类README](3.decoding_discrete/README.md#dot-line-within)。43.0与兼容43.1均生成discrete本身的结果。

`dot_line_within_w1_20261117.zip` 是历史双类别部署包，使用当前源码提交新批次。

```bash
bash /home/ChenQi_13/xiangmu/scripts/py/submit_dot_line_within_slurm.sh
```

提交器读取 discrete 42.1 的设置及精确jobs清单。单被试数组默认并发4，完成后afterok提交1项43.0组任务。单被试资源按生成器配置核对，组任务1CPU、16G。首次运行生成新目录；提交重试可显式加 `--reuse` 使用原生成目录中的冻结脚本。`latest_dot_line_within_run.txt` 指向日志、任务索引和JobID记录。结果写入固定目录，同名覆盖。

## 信心方向修正与旧结果

高/低条件、signed patterns/filters/intercepts必须使用一致方向。旧low-positive纯AUC仅在两个域使用同一二分类分区、配置/来源校验通过后可显式兼容，保存真实旧规则，不能把旧fit声明为新fit。旧high/low专属结果、signed patterns、ERP分组及自定义路径需按各自来源核对。

40/41的baseline AUC、打乱AUC和ΔAUC不因二分类互补而要求重算，这不表示旧signed权重自动转换。31通道模式按旧fit方向严格复现AUC后转换signed输出，PFI差值不反号；37有自己的模型/队列。相关方法见[分类README](3.decoding_discrete/README.md)。

批量修正入口按prepare→检查白名单→clean-old→submit执行。`clean-old`会实际删除该批次白名单内的旧结果：

```bash
ROOT=/home/ChenQi_13/xiangmu
PY=/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python
"$PY" "$ROOT/scripts/py/confidence_correction_slurm.py" prepare --root "$ROOT" --python "$PY" --parallel 4
RUN=$(cat "$ROOT/scripts/py/latest_confidence_correction_run.txt")
cat "$RUN/cleanup_paths.txt"
"$PY" "$ROOT/scripts/py/confidence_correction_slurm.py" clean-old "$RUN"
"$PY" "$ROOT/scripts/py/confidence_correction_slurm.py" submit "$RUN"
```

准备阶段冻结当前 discrete clean队列、源码哈希、路径和命令；提交按single→group→可选channel的afterok依赖执行，41单独运行。旧批次保留各自冻结队列。活动任务期间源码受哈希校验；完成标记在该任务全部命令成功后写入。通过plan.json、task_index.tsv、submission.json及out/err核对实际运行。

只读检查hard/点线输入：

```bash
/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python /home/ChenQi_13/xiangmu/scripts/py/check_failed_sliding_inputs.py --project-root /home/ChenQi_13/xiangmu
```

high/low、hard/easy条件只剩单类标签时，ROC AUC不可估计；用逐人status/message和included/skipped/rejected表查原因，不能在绘图层补被试或改阈值。只读审计工具不修改已有NPZ，不能由部分本地扫描推断服务器全队列已完成。

<a id="dot-line-loso-slurm"></a>
## 跨被试点线LOSO的Slurm流程

44/45系列先合并其他被试的源任务试次训练，再预测留出被试的相反任务，最后等权平均各留出被试AUC。当前处理 discrete 的S1/S2、w1、点→线和线→点。方法与条件置换范围见[类别README](3.decoding_discrete/README.md#dot-line-loso)。38/39和42/43仍对应各自的被试内分析。

```bash
bash /home/ChenQi_13/xiangmu/scripts/py/submit_dot_line_loso_slurm.sh
```

已经单独运行44.1或保留同一批生成目录时加 `--reuse`。默认使用bash_dot_line_loso_run1_discrete，提交2个prepare任务，之后 `4×discrete被试人数` 个fold任务，最后1个group任务，均由afterok关联。prepare和fold数组默认各并发4。prepare/fold使用总内存32G，group16G，时间100小时。结果使用固定路径，日志目录带时间戳。

可通过环境变量DOT_LINE_LOSO_PARALLEL调整并发、DOT_LINE_LOSO_PERMUTATIONS调整置换次数（默认5000）。DOT_LINE_LOSO_ROOT/PYTHON用于项目/解释器路径。运行中不重建同一套缓存；活动任务以dl-loso开头。`--reuse`保留原被试队列及生成源码，参数/文件变化会停止，避免把新旧训练混为同一批。

成功提交后查看任务编号、阶段进度及日志：

```bash
ROOT=/home/ChenQi_13/xiangmu
RUN=$(cat "$ROOT/scripts/py/latest_dot_line_loso_run.txt")
cat "$RUN/job_ids.txt"
squeue -a -r -u "$USER" -n dl-loso-prepare,dl-loso-fold,dl-loso-group -o "%.20i %.18j %.10T %.12M %R"
find "$RUN/markers" -maxdepth 1 -name '*.done' -print | wc -l
grep -HnE 'Traceback|ERROR|FAILED|unbound variable|oom-kill|Killed' "$RUN"/logs/*.err || true
```

markers分别记录prepare/fold/group阶段每项的done或failed及exitcode；skipped折可正常结束，但组统计明确记录未纳入的理由。未提交成功时不要假定latest记录已更新；源码生成或Slurm提交不代表服务器计算完成。

### LOSO只补跑失败或未完成的任务

已有整批目录时，普通 `--reuse` 会重提整批。要保留成功折，使用 `resume_dot_line_loso.py`；恢复包为 `dot_line_loso_resume_20261119.zip`，不包含44原模型或生成器的更新，只包含恢复工具、配套45/绘图helper及文档/测试。

```bash
/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python \
  /home/ChenQi_13/xiangmu/scripts/py/resume_dot_line_loso.py \
  --run /home/ChenQi_13/xiangmu/scripts/py/dot_line_loso_run_20261118_224221_xsWYnp \
  --parallel 4
```

工具读取原批次精确队列和冻结源码SHA，核对cohort、状态、真实NPZ、试次身份及AUC。验证通过的done及合法单类skipped不重算；有效prepare缓存直接保留。仅失败/未完成折会补交；执行前再核对一次，等待期间完成的折直接保留。成功声明与文件矛盾、缓存损坏或cohort变更会停止，避免覆盖成功结果。源文件和旧markers保留。

恢复工具从原批次中选取冻结的 discrete 队列补跑prepare→fold→group，空阶段不提交。旧双类别批次也只补 discrete，历史 nondiscrete 数组项不会被此工具取消或重提。每折CPU/内存沿用原冻结资源，group为1CPU/16G，置换数沿用原批次。组分析使用冻结44/依赖与配套45/helper的快照，图继续平铺到 `figures/group_sliding_category_comparison/`。

正常排队或正在运行的LOSO任务会保留，并提示等待；只对本批次及其恢复记录内确认处于DependencyNeverSatisfied的pending fold/group定向取消后替换，取消ID写入恢复目录。`--dry-run`只核对并生成计划，不取消或提交。需要修改并发时使用 `--parallel N`。

成功提交后，`latest_dot_line_loso_resume_run.txt`指向新恢复目录，其中plan.json、fold_audit.csv、job_ids.txt、logs及markers记录筛选、队列和进度；原 `latest_dot_line_loso_run.txt`不变。fold_audit中的done/skipped是保留项，retry是补跑项。

<a id="centered-w1-patterns"></a>
## 高信心正向的中心化patterns

`w1_centered_patterns_20261119.zip`记录当时的双类别部署。当前patterns采用 `abs1 >= 个体w1` 为1、否则0；使用当前配置的固定C、L1/liblinear/balanced模型全数据拟合，保存中心化Cov(X)@原始单位filter，不加入trial均值。普通图与通道PFI的差别及历史AUC来源限制见[分类说明](3.decoding_discrete/README.md#patterns)。

完整窗口点线泛化更新包为`decoding_generalization_topomaps_20261130_v2.zip`，附`DECODING_GENERALIZATION_TOPOMAPS_20261130_V2_SHA256SUMS.txt`。pattern最新样式补丁为`sliding_patterns_inner_head_style_20261130_v4.zip`，附`SLIDING_PATTERNS_INNER_HEAD_STYLE_20261130_V4_SHA256SUMS.txt`；部署完整包后再覆盖该样式补丁。它只更新31.0及本说明，采用外侧局部色块和中间示意头轮廓，不改变泛化、pattern数值和统计定义。此前v3及其它ZIP保持冻结，不覆盖新源码。

discrete w1的S1/R1/S2 sliding拓扑图按4.0的每个显著阶段每10 ms出一张图，并在该阶段所有图中固定标出持续正向的白色通道和持续负向的黑色通道。版式采用MNE原生Evoked topomap，参考官方linear_model_patterns中上方的MEG patterns：局部凸包色块铺在外侧、头部示意轮廓位于中间。只将四条装饰轮廓线缩小到52%，EEG投影坐标和数据不变；图中注明轮廓为示意，标题和单位仍对应EEG。每行最多7个时点、短时间标题、细等高线、小传感器点及右侧共用对称色条。白/黑标记仅在图底部说明一次，具体通道及数量见统计表；共用10次幂显示倍率不改变数值归档。采用被试级双侧max-|t|校正，覆盖所有通道和完整拟合时间轴；阶段内每个实际采样点均须校正p<0.05且方向一致，任何中断或反号均不标记。默认10000次符号翻转，附每通道持续标记表及全通道/时间点检验表；31.0直接运行默认S1/w1。标签等号仍归高信心。这项标记要求新版高正类v2 patterns，不能直接复用旧低正类归档。

```bash
/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python \
  /home/ChenQi_13/xiangmu/scripts/py/submit_centered_w1_patterns.py \
  --locks s1 r1 s2 --parallel 8
```

默认 discrete、w1、S1/R1/S2。只需要S1时使用 `--locks s1`。被试按已成功4.0的NPZ队列冻结，逐人原score曲线须与group.data对应行一致。缺失条件或不一致会报告。新旧标签只有已知同阈值二分类互补才可复用旧纯AUC统计。原score、行为CSV及4.0数值文件按SHA冻结；CSV存在可对齐trial keys时精确核对原标签分区。

单被试数组各1CPU/16G，默认最多同时8项；afterok后对discrete各锁时运行31自动显著窗组图，各1CPU/16G，时间100小时、账户ChenQi_13。组图覆盖原 `figures/decoding_pattern_topomaps_discrete/<condition>/<interval>/`，普通sliding曲线在独立平铺目录。无显著簇正常跳过，新31在失败刷新时移除可明确归属的旧图。

提交器冻结3.0/31及依赖，并为worker重设真实项目、clean类别、行为和结果根目录；旧生成任务不自动获得新源码。旧nondiscrete 31命令已转到discrete，worker也拒绝历史nondiscrete计划。组任务仅在统计字段、两张通道统计表和每10 ms图集齐全且一致时记录done。`latest_centered_w1_patterns_run.txt`记录成功提交的最新批次，目录内保留plan、task_index、job_ids、logs和完成/失败markers及输出SHA256证明。可先加 `--dry-run` 检查队列与输入而不提交。正常LOSO批次不与本流程共用输出，已有patterns或conf-ge写入任务需先结束以避免并写。

## S1/R1→S2的留出Haufe三阶段图

`confidence_haufe_stages.py` 与 `submit_confidence_haufe_stages_slurm.sh` 当前只读取discrete。S1复用40.0的[150,300) ms源模型，R1按standard参数在[-500,300) ms逐时点拟合。两路径均使用S2留出试次计算中心化 `Cov(X_test) @ w_train` 和对应ROC AUC，按0–100、100–200、200–300 ms汇总。

```bash
ROOT=/home/ChenQi_13/xiangmu
PY=/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python
"$PY" "$ROOT/scripts/py/confidence_haufe_stages.py" --project-root "$ROOT" --train-lock s1 r1
```

源码目录下的Slurm提交器接收项目根与Python绝对路径，提交两个方向的任务。默认单CPU、16G、100小时，每个任务输出discrete单列三阶段图。S1路径位于 `figures/confidence_haufe_three_stage/`，R1在其 `r1_to_s2/` 子目录；数值位于results对应目录。任务记录为 `latest_haufe_stages_run.txt`。方法、预览及自定义R1窗见[类别说明](3.decoding_discrete/README.md#heldout-haufe)。

`confidence_haufe_stages_slurm_20261124.zip` 是当时的双类别冻结包，当前discrete调整以新版源码或后续部署包为准。

## R1→S2的被试内点线泛化

discrete的48.0/48.1/49.0在点R1→线S2、线R1→点S2两个方向内，按共同trial_key分层留出20%测试。两个方向始终分别保存，再各自跨被试做组均值和二维簇检验；不做双向合成均值，也不把方向或CV重复当成独立被试。R1训练[-500,300) ms，S2恢复完整[-420,300) ms，每方向80×72；不剔除物理时间重叠区域。目标仍为Task1的w1。两个方向的簇p再做Bonferroni校正，图上并排呈现各自的结果。`submit_r1_s2_dot_line_slurm.sh`调用48.1生成任务，默认4人并发、每人4 CPU/20G，通过afterok接上49.0（1 CPU/16G），最新目录记录在`latest_r1_s2_dot_line_run.txt`。新schema为`r1-s2-dot-line-directional-full-window-v3`，需重跑48和49；11月27日旧包的0–300 ms及双向平均版本保留追溯，不能混入。当前统一更新包为`decoding_generalization_topomaps_20261130_v2.zip`。完整运行说明见[类别README](3.decoding_discrete/README.md#r1-s2-dot-line)。

## 文档维护与历史

本页与各目录README是当前使用说明。后续变化直接更新相应章节，不新增每功能/每日期的README。历史说明、原文和验证记录集中在[文档归档](../../_archive/documentation/20261117_readme_consolidation/README.md)，其中旧命令和测试数量不代表当前服务器状态。研究笔记与计划入口见[docs](../../docs/README.md)，项目导航见[项目首页](../../README.md)。
