# discrete EEG 解码

本目录读取 `data/clean_discrete`，计算 discrete 的被试内解码及组水平分析。当前组水平只分析 discrete，保留其内部 early/late、高低信心、难易等比较。旧类别间比较入口已改为 discrete 本身的统计与绘图。

本文件统一说明编号、方法、运行、输出及旧结果处理。公共环境、补丁同步、批量重绘与日志查询见 [Python总览](../README.md)。历史 nondiscrete 代码及结果另存用于追溯。

- [输入与标签](#inputs)
- [编号与功能](#scripts)
- [运行与生成任务](#running)
- [跨锁时泛化](#generalization)
- [discrete sliding兼容组入口](#category-comparison)
- [Haufe pattern与通道分析](#channel-attribution)
- [联合难度ERP→c回归](#idi-c)
- [完整泛化矩阵的discrete检验](#matrix-comparison)
- [窗口平均EEG的PFI](#window-pfi)
- [点线双向交叉解码](#dot-line)
- [R1→S2被试内点线泛化](#r1-s2-dot-line)
- [三阶段通道PFI](#pfi-stages)
- [S1/R1→S2留出Haufe图](#heldout-haufe)
- [输出、状态与兼容](#outputs)
- [公共模块](#modules)

<a id="inputs"></a>
## 输入与标签

行为输入为 `data/behavior_for_behavior` 及现有拟合参数，行为文件名不加类别后缀。EEG按被试、session、recording和原始trial_id匹配，唯一trial_key保留剔除前的试次身份；不能通过截断数组长度对齐行为和EEG。

| 锁时 | 清洁epochs文件模式 | 常用解码窗 | 重采样 |
| --- | --- | --- | --- |
| S1 | `clean_epochs_task1_ICA_*.fif` | −0.50～0.30 s | 100 Hz |
| R1 | `clean_epochs_response1_ICA_*.fif` | −0.50～0.30 s | 100 Hz |
| S2 | `clean_epochs_task2_ICA_*.fif` | −0.42～0.30 s | 100 Hz |

v2输入使用 `s1-common-mean-v2`：从原S1坐标的 `[-1.2,0] s` 取得共同均值，在裁剪/重采样前应用到同一试次各锁时。它不是分别使用R1/S2的负时间作为基线。32.0的长R1窗和无基线要求见其专节，不能套用普通解码窗。

| 参数/标签 | 当前含义 |
| --- | --- |
| `acc1` / `acc2` | 任务一 / 任务二正确率的二分类标签 |
| `acc` | 旧别名：S1/R1选acc1，S2选acc2；新批次建议显式用acc1/acc2 |
| `w1` | 高信心为 `abs1 >= 被试w1阈值`（1，包含等号）；低信心为 `abs1 < w1`（0） |
| 连续距离 | `abs1-w1`、`s1-w1`、`abs2-w1`、`s2-w1`，保留原有符号/绝对值列 |
| early / late | session 1–2 / session 3–4 |
| abs2门控 | 严格 `abs2 > 1` |
| hard / easy | `abs1 > 1` / `abs1 <= 1` |

标准w1在S2仍预测同一试次的任务一信心，不自动换成任务二信心。历史 `session_legacy/confidence2` 保留abs2目标，并使用 `abs2 >= w1` 为正类。脚本实际保存的label_definition、阈值、模型、预处理和trial来源是核对依据。

<a id="scripts"></a>
## 编号与功能

### 六组主分析

每个功能按“sliding单被试→生成器→组分析→跨锁时单被试→生成器→组分析”连续编号；表内链接对应完整文件名。

| 功能 | sliding单被试 | sliding生成器 | sliding组 | 泛化单被试 | 泛化生成器 | 泛化组 |
| --- | --- | --- | --- | --- | --- | --- |
| 全session | [3.0](3.0.single_subject_sliding_all.py) | [3.1](3.1.generate_jobs_sliding_all.py) | [4.0](4.0.group_sliding_all_cluster.py) | [5.0](5.0.single_subject_generalization_all.py) | [5.1](5.1.generate_jobs_generalization_all.py) | [6.0](6.0.group_generalization_all_cluster.py) |
| early/late | [7.0](7.0.single_subject_sliding_session_compare.py) | [7.1](7.1.generate_jobs_sliding_session_compare.py) | [8.0](8.0.group_sliding_session_compare_cluster.py) | [9.0](9.0.single_subject_generalization_session_compare.py) | [9.1](9.1.generate_jobs_generalization_session_compare.py) | [10.0](10.0.group_generalization_session_compare_cluster.py) |
| 低/高信心内正确率 | [11.0](11.0.single_subject_sliding_confidence_conditioned.py) | [11.1](11.1.generate_jobs_sliding_confidence_conditioned.py) | [12.0](12.0.group_sliding_confidence_conditioned_paired_ttest.py) | [13.0](13.0.single_subject_generalization_confidence_conditioned.py) | [13.1](13.1.generate_jobs_generalization_confidence_conditioned.py) | [14.0](14.0.group_generalization_confidence_conditioned_cluster.py) |
| 连续信心距离 | [15.0](15.0.single_subject_sliding_confidence_distance.py) | [15.1](15.1.generate_jobs_sliding_confidence_distance.py) | [16.0](16.0.group_sliding_confidence_distance_cluster.py) | [17.0](17.0.single_subject_generalization_confidence_distance.py) | [17.1](17.1.generate_jobs_generalization_confidence_distance.py) | [18.0](18.0.group_generalization_confidence_distance_cluster.py) |
| abs2>1门控 | [19.0](19.0.single_subject_sliding_gateabs2.py) | [19.1](19.1.generate_jobs_sliding_gateabs2.py) | [20.0](20.0.group_sliding_gateabs2_cluster.py) | [21.0](21.0.single_subject_generalization_gateabs2.py) | [21.1](21.1.generate_jobs_generalization_gateabs2.py) | [22.0](22.0.group_generalization_gateabs2_cluster.py) |
| all/easy/hard信心 | [23.0](23.0.single_subject_sliding_confidence_by_difficulty.py) | [23.1](23.1.generate_jobs_sliding_confidence_by_difficulty.py) | [24.0](24.0.group_sliding_confidence_by_difficulty_cluster.py) | [25.0](25.0.single_subject_generalization_confidence_by_difficulty.py) | [25.1](25.1.generate_jobs_generalization_confidence_by_difficulty.py) | [26.0](26.0.group_generalization_confidence_by_difficulty_cluster.py) |


普通sliding在同一锁时逐时间训练、测试；主条件分别为：standard九条件，early/late十八条件，信心分组正确率十二条件，连续距离四条，abs2门控九条件，R1/S2难度分组信心六条件。3.0的 `--analysis sliding_all` 仍保留旧扩展分支，当前六组泛化不调用它。

模型沿用各功能定义：standard、信心条件、难度分组使用固定C的L1/balanced逻辑回归；session使用原L2模型；abs2门控保留内部LogisticRegressionCV选C；连续距离使用Ridge/R²。固定C路径通常为C=1、max_iter=3000；不要仅为统一文档把各功能模型改成同一套。

### 其他编号入口

| 文件 | 用途 |
| --- | --- |
| [27.0.single_subject_cross_lock_generalization.py](27.0.single_subject_cross_lock_generalization.py) | 历史全session跨锁时单被试 |
| [27.1.generate_jobs_cross_lock_generalization.py](27.1.generate_jobs_cross_lock_generalization.py) | 历史全session跨锁时生成器 |
| [28.0.group_cross_lock_generalization_cluster.py](28.0.group_cross_lock_generalization_cluster.py) | 历史全session跨锁时组水平 |
| [29.0.single_subject_cross_lock_generalization_session_compare.py](29.0.single_subject_cross_lock_generalization_session_compare.py) | 历史early/late跨锁时单被试 |
| [29.1.generate_jobs_cross_lock_generalization_session_compare.py](29.1.generate_jobs_cross_lock_generalization_session_compare.py) | 历史early/late跨锁时生成器 |
| [30.0.group_cross_lock_generalization_session_compare_cluster.py](30.0.group_cross_lock_generalization_session_compare_cluster.py) | 历史early/late跨锁时组水平 |
| [31.0.group_pattern_topomaps.py](31.0.group_pattern_topomaps.py) | standard patterns地形图；--channel-analysis为同模型通道分析 |
| [32.0.server_single_subject_idi_c.py](32.0.server_single_subject_idi_c.py) | R1 ERP与行为c的25个联合难度格 |
| [33.0.group_idi_c_regression_R2_score.py](33.0.group_idi_c_regression_R2_score.py) | 按被试嵌套LOSO的ERP→c回归，R² |
| [34.0.group_idi_c_regression_explained_variance_score.py](34.0.group_idi_c_regression_explained_variance_score.py) | 相同预测的explained variance评分 |
| [35.0.cross_lock_generalization_diag_stats.py](35.0.cross_lock_generalization_diag_stats.py) | 历史跨锁时对角线统计 |
| [36.0.group_s1_w1_to_s2_window_cluster.py](36.0.group_s1_w1_to_s2_window_cluster.py) | discrete三个方向完整w1泛化矩阵对0.5的簇检验 |
| [37.0.plot_channel_pattern_and_importance.py](37.0.plot_channel_pattern_and_importance.py) | S1源模型对S2窗口平均EEG的通道PFI |
| [38.0.single_subject_dot_line_cross_decoding.py](38.0.single_subject_dot_line_cross_decoding.py) | 源点/线任务80%训练、相反任务全试次测试 |
| [38.1.generate_jobs_dot_line_cross_decoding.py](38.1.generate_jobs_dot_line_cross_decoding.py) | 点线双向Python/Slurm任务生成 |
| [39.0.group_dot_line_cross_decoding_cluster.py](39.0.group_dot_line_cross_decoding_cluster.py) | 点线测试AUC的组时间簇检验 |
| [40.0.single_subject_confidence_pfi_stages.py](40.0.single_subject_confidence_pfi_stages.py) | S1 150–300 ms→S2三阶段逐格PFI |
| [40.1.generate_jobs_confidence_pfi_stages.py](40.1.generate_jobs_confidence_pfi_stages.py) | 三阶段PFI Python/Slurm任务生成 |
| [41.0.group_confidence_pfi_stage_topomaps.py](41.0.group_confidence_pfi_stage_topomaps.py) | discrete空间×三阶段PFI检验与地形图 |
| [42.0.single_subject_dot_line_within_decoding.py](42.0.single_subject_dot_line_within_decoding.py) | S1点/线、S2点/线各自内部w1解码，80%训练20%测试 |
| [42.1.generate_jobs_dot_line_within_decoding.py](42.1.generate_jobs_dot_line_within_decoding.py) | 每人4组独立Python/Slurm任务生成 |
| [43.0.group_dot_line_within_decoding_cluster.py](43.0.group_dot_line_within_decoding_cluster.py) | 四条件各自的被试均值AUC时间簇检验 |
| [43.1.group_dot_line_within_decoding_category_comparison.py](43.1.group_dot_line_within_decoding_category_comparison.py) | 兼容旧编号的discrete四条件组图及单组检验 |
| [44.0.cross_subject_dot_line_loso.py](44.0.cross_subject_dot_line_loso.py) | 合并其他被试点/线训练，测试留出被试相反类型；准备缓存与单折预测 |
| [44.1.generate_jobs_dot_line_loso.py](44.1.generate_jobs_dot_line_loso.py) | 每人4组LOSO Python/Slurm及每锁时1组输入准备任务 |
| [45.0.group_dot_line_loso.py](45.0.group_dot_line_loso.py) | 等权平均留出被试AUC，固定模型的目标标签条件置换及组曲线 |
| [48.0.single_subject_r1_s2_dot_line.py](48.0.single_subject_r1_s2_dot_line.py) | 每人分别保存点R1→线S2、线R1→点S2的完整泛化矩阵 |
| [48.1.generate_jobs_r1_s2_dot_line.py](48.1.generate_jobs_r1_s2_dot_line.py) | 每人生成一份Python和Slurm shell，一个任务完成两个方向 |
| [49.0.group_r1_s2_dot_line_cluster.py](49.0.group_r1_s2_dot_line_cluster.py) | 两个方向分别跨被试求均值和二维簇检验，并排显示两张泛化图 |


27–30保留独立历史跨锁时流程及其模型/格式，不能替代5–26的当前六类泛化。35.0的历史对角线统计也不能把跨事件两个时间轴当成相同生理时刻。原 `../3.decoding/` 和 `../3.decoding(remote)/` 保留历史编号；同一个数字可能含义不同，应按完整文件名辨认。

<a id="running"></a>
## 运行与生成任务

在服务器对应类别目录运行，使用已配置的绝对Python路径。常用单条件及组入口示例：

```bash
cd /home/ChenQi_13/xiangmu/scripts/py/3.decoding_discrete
/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python -u 3.0.single_subject_sliding_all.py --subject sub21 --analysis sliding --load-data s1 --decode-type w1
/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python -u 4.0.group_sliding_all_cluster.py
```

模板顶部可直接修改sub、load_data、decode_type等支持的变量，或使用各入口CLI覆盖；各入口的 `--help` 是可用参数依据。常用外层设置为100次划分、test_size=.2、seed12345，实际值随对应功能保存，不把旧 `cv_args` 或某个例子的参数当作所有分析的默认。

### sliding、点线和三阶段PFI生成器

3.1、7.1、11.1、15.1、19.1、23.1，以及38.1、40.1，在服务器生成每条任务的定制Python与对应shell。subjects通常为auto，从本类别clean目录发现被试；发现目录不等于数据完整，空目录、缺session/FIF仍须检查。40.1的auto还要求发现S1清洁FIF。

例如standard生成和批量提交：

```bash
cd /home/ChenQi_13/xiangmu/scripts/py/3.decoding_discrete
/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python 3.1.generate_jobs_sliding_all.py
cd /home/ChenQi_13/xiangmu/scripts/py/bash_decoding_all_layout1_discrete
for job in proc_sub*.sh; do [ -f "$job" ] || continue; sbatch "$job"; done
```

这些Slurm脚本使用 `#!/bin/bash -l`、指定conda.sh、绝对环境 `/home/ChenQi_13/miniconda3/envs/decoding_env`，并创建outputs日志目录；不依赖module命令。`n_jobs`与申请CPU数应一致，不能把每个作业的 `-1` 理解成只使用其已申请CPU。批量并发管理及整批重绘统一使用 [Python总览](../README.md) 中的入口。

| 功能 | 默认生成目录（相对scripts/py） | 每被试任务数 |
| --- | --- | ---: |
| 3.1 standard | `bash_decoding_all_layout1_discrete` | 9 |
| 7.1 early/late | `bash_decoding_session_compare_layout1_discrete` | 18 |
| 11.1 信心条件内正确率 | `bash_confidence_conditioned_auc_layout1_discrete` | 1，内部执行全部条件 |
| 15.1 连续距离 | `bash_sliding_confidence_distance_layout1_discrete` | 1 |
| 19.1 abs2门控 | `bash_sliding_gateabs2_layout1_discrete` | 9 |
| 23.1 难度分组信心 | `bash_sliding_confidence_by_difficulty_layout1_discrete` | 1 |
| 38.1 点线交叉 | `bash_dot_line_cross_train80v3_discrete` | 默认12，可筛选 |
| 40.1 三阶段PFI | `bash_confidence_pfi_stages_stage1_discrete` | 1 |

生成器拒绝覆盖已有任务目录；新批次修改run_tag。生成的Python和依赖是生成时的副本，更新原代码后，旧副本与排队任务不会自动更新。先同步完整依赖，再重新生成符合本轮定义的任务。

### 六类跨锁时生成器

5.1、9.1、13.1、17.1、21.1、25.1默认run_tag为crosslocks1，每被试每功能生成一个任务。目录为 `bash_cross_task_generalization_<功能>_crosslocks1_discrete`，功能依次为all、session_compare、confidence_conditioned、confidence_distance、gateabs2、confidence_by_difficulty。

这些生成器当前由temporal_jobs写出普通SSH shell和 `run_all_ssh.sh`，没有SBATCH资源指令，不能等同于上述Slurm生成器。示例：

```bash
cd /home/ChenQi_13/xiangmu/scripts/py/3.decoding_discrete
/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python 5.1.generate_jobs_generalization_all.py
cd /home/ChenQi_13/xiangmu/scripts/py/bash_cross_task_generalization_all_crosslocks1_discrete
nohup bash run_all_ssh.sh > run_all.log 2>&1 < /dev/null &
```

本目录 [run_generalization_ssh.sh](run_generalization_ssh.sh) 可直接用当前源码顺序处理六类功能：每类先完成被试，再运行组分析。受影响功能失败时记录并继续后续功能，最终以非零状态报告错误。

<a id="generalization"></a>
## 跨锁时泛化

六类当前泛化均使用S1→R1、S1→S2、R1→S2三个方向。纵轴为源锁时训练时间，横轴为目标锁时测试时间，各自有不同事件零点，允许矩形矩阵。例如s1_to_r1_acc1是用S1训练试次预测同一目标acc1，再在R1独立留出试次评分。

| 分析族 | 单被试/生成器→组 | 主条件/被试 | 目标 |
| --- | --- | ---: | --- |
| standard | 5.0/5.1→6.0 | 9 | 三方向×acc1/acc2/w1 |
| session_compare | 9.0/9.1→10.0 | 18 | 再分early/late |
| confidence_conditioned | 13.0/13.1→14.0 | 12 | 三方向×acc1/acc2×low/high |
| confidence_distance | 17.0/17.1→18.0 | 12 | 三方向×四条连续目标，Ridge/R² |
| gateabs2 | 21.0/21.1→22.0 | 9 | 三方向×acc1/acc2/w1，abs2>1 |
| confidence_by_difficulty | 25.0/25.1→26.0 | 27 | 三方向×acc1/acc2/w1×all/easy/hard |

共87条主条件/被试。high/low筛选后w1标签恒定，13/14保留acc1/acc2，不在组内再次解码w1。连续距离的每一目标在源端与目标端使用同一条y，不将回归改成分类或改换目标。

两个锁时按唯一v2 trial_key取保留试次交集，核对session、recording、原trial_id、行为内容及通道名称/类型/顺序。筛选在交集上统一应用；同一原始试次不能一边进入S1训练、一边以R1/S2进入测试。Scaler及内部选参只拟合源端训练试次，目标端只评分对应留出试次。分类用StratifiedShuffleSplit，回归用ShuffleSplit，默认100次、20%测试、seed12345，原功能种子偏移保留。

每被试先平均CV矩阵，再按独立被试计算组均值/SEM和二维邻接簇置换；AUC参考0.5，R²和差值参考0。R²的零参考不等于已获得置换标签的机会分布。校正范围为单条件/对比完整训练×测试网格，不覆盖全部功能、方向和目标。

组配对对比为late−early、high−low，以及acc1/acc2的hard−easy，共21项；使用被试交集并验证时间、配置及互斥trial/session。w1的hard−easy不自动配对：阈值≤1时hard全高，阈值>1时easy全低，任何人不能在两组同时提供可估计的信心AUC。all/easy/hard各自的w1主条件仍保留可估计被试。

```bash
python 5.0.single_subject_generalization_all.py --subject sub21 --families standard
python 6.0.group_generalization_all_cluster.py --families standard
python 13.0.single_subject_generalization_confidence_conditioned.py --subject sub21
python 14.0.group_generalization_confidence_conditioned_cluster.py
```

精确条件可用相关入口的 `--list-conditions` 查询。新单被试schema为functional-cross-lock-generalization-v1，组schema为functional-cross-lock-group-v1；双时间轴、条件、模型、CV索引、trial/预处理指纹、收敛记录和状态均存档。合法单类/不足试次为skipped，全部合法skipped可为not_estimable；缺文件、损坏或配置矛盾仍是错误。

当前结果位于 `results/cross_task_generalization_discrete/<sub>/<family>/`；组结果为 `results/group_cross_task_generalization_discrete/<family>/cross_lock/<condition>/`。图片在figures对应目录，文件名含s1_to_r1等方向。历史同锁时standard根层文件不能改名充当新跨锁时结果。

<a id="category-comparison"></a>
## discrete sliding兼容组入口

当前 discrete 组sliding图平铺到 `figures/group_sliding_category_comparison/`，沿用历史目录名。默认批量入口运行本目录十个 `.0` 组任务，见[Python总览](../README.md#sliding-all-replot)。

以下八个 `.1` 与组水平 `.0` 对应，保留旧文件名和命令参数。它们只读取 discrete 数据，生成单组曲线及对应的被试内比较。

| 原组 | 兼容组入口 | profile及面板 |
| --- | --- | --- |
| 4.0 | [4.1.group_sliding_all_category_comparison.py](4.1.group_sliding_all_category_comparison.py) | all：standard九条件 |
| 8.0 | [8.1.group_sliding_session_compare_category_comparison.py](8.1.group_sliding_session_compare_category_comparison.py) | session：early、late、late−early三面板 |
| 12.0 | [12.1.group_sliding_confidence_conditioned_category_comparison.py](12.1.group_sliding_confidence_conditioned_category_comparison.py) | confidence：low、high、high−low三面板 |
| 16.0 | [16.1.group_sliding_confidence_distance_category_comparison.py](16.1.group_sliding_confidence_distance_category_comparison.py) | distance：四条连续距离R²回归 |
| 20.0 | [20.1.group_sliding_gateabs2_category_comparison.py](20.1.group_sliding_gateabs2_category_comparison.py) | gate：abs2>1九条件 |
| 24.0 | [24.1.group_sliding_confidence_by_difficulty_category_comparison.py](24.1.group_sliding_confidence_by_difficulty_category_comparison.py) | difficulty：R1/S2×all/easy/hard六条件 |
| 39.0 | [39.1.group_dot_line_cross_decoding_category_comparison.py](39.1.group_dot_line_cross_decoding_category_comparison.py) | dotline：S1/S2×acc1/acc2/w1×双方向，支持筛选 |
| 43.0 | [43.1.group_dot_line_within_decoding_category_comparison.py](43.1.group_dot_line_within_decoding_category_comparison.py) | dotline_within：S1/S2×点/线四条件w1 |


```bash
python 4.1.group_sliding_all_category_comparison.py --load-data s1 --decode-type w1
python 8.1.group_sliding_session_compare_category_comparison.py --list-conditions
python 39.1.group_dot_line_cross_decoding_category_comparison.py --load-data s1 s2 --decode-type w1
```

入口顶部load_data、decode_type、direction可以为None/字符串/列表；还支持 `--condition`、`--n-permutations`、`--seed`、`--alpha` 和输入输出根目录覆盖。39默认支持12条条件；只算过w1时应显式筛选w1，不能把acc条件无文件解释为不能解码。

- discrete画蓝色实线和被试间SEM，黄色为其显著段。
- 每人先平均重复/CV，组统计以被试为单位。early/late、low/high在同一批被试内配对求差。
- 组内AUC对0.5、R²对0使用单尾时间簇检验；late−early使用双尾；high−low保留12.0的配对t/BH-FDR。12.1的low/high面板另做对0.5单尾簇。全零差值时间点不进入原FDR家族，t/p记0/1，保留有效家族大小。
- 时间簇检验默认5000次、seed12345、alpha=.05。当前入口读取的输入、输出的曲线和统计均只含discrete。

校正限于单条件/单面板全时间轴，簇条表示簇成员，FDR条按校正后时间点解释。各原.0的纳入、排除、session规则及元数据检查继续使用。

兼容入口输出到 `results/group_sliding_category_comparison/<profile>/<condition>/`，保留comparison.npz、timepoint_statistics.csv、clusters.csv、subjects.csv、sources.json、status.json文件名，每profile另有summary.csv。新schema为 `sliding-discrete-group-v1`，内容只含discrete及其内部统计。图片平铺到 `figures/group_sliding_category_comparison/`，沿用含category_comparison的旧名称以更新原位置。失败条件会移除其本次输出、写error并继续其它条件，存在错误时总退出码非零。

组图纵轴显示 `ROC AUC`，R²等其它指标保留；S1/S2横轴为Time to stimulus，R1为Time to response。无网格、无上/右边框，图例位于数据区外侧，保持best选位。规则100 Hz时间轴若止于0.29 s，可把显示范围补到0.30刻度：距离最多一采样间隔且不超过跨度2%，真实数据坐标不变。AUC通常固定0.45–0.65，R²和差值轴自动；显示裁剪不改统计数值。

<a id="channel-attribution"></a>
## Haufe pattern与通道分析

31.0有两种模式，输入含义不同。

**普通pattern地形图**现只接受3.0重新计算的 `centered-haufe-fixed-logreg-v2` 标准patterns。高信心为 `abs1 >= 个体w1`、编码1，低信心为 `<`、编码0。每时点使用当前标准AUC配置的固定C、L1/liblinear/balanced模型全数据拟合；原始单位filter为标准化系数/scaler.scale_，pattern为中心化sample_Cov(X)@filter，不加回跨trial均值。它是全数据描述性模式，不是CV各fold平均或高减低ERP差值，也不是通道独立重要性。旧L2/均值加回版本不能只翻号或改metadata继续使用，需要补算。

单被试patterns必须引用同目录原scores文件的准确SHA，并核对身份、预处理、时间、trial数、session、CV说明、个人w1阈值；如有保存的trial key及decoding_label，还逐试次核对顺序和same/complement关系。旧低信心为1的AUC允许明确的二分类互补引用，保留原fit标签，绝不改写旧score。旧score没有模型参数或trial keys时，输出明确记录历史来源限制，不声称独立复现了原CV。未来新AUC会另存decoding_model_json。正式w1禁止按首被试相关性sign-align；红蓝只表示与高信心正类判别信号的正向/反向关联。

默认S1/w1/sliding，只处理discrete；未给时间边界时，读取discrete 4.0的成功summary、簇CSV及组NPZ，只绘制p<alpha的簇，严格匹配完整被试队列和时间轴。每个显著阶段输出每10 ms一张图和一张阶段合图。版式参考MNE官方linear_model_patterns示例上方的MEG patterns：外侧为局部凸包色块，中间为缩小到原轮廓52%的头部示意轮廓。只缩放四条装饰轮廓线，EEG投影坐标、通道标记、原始pattern和统计不变；图中明确标注轮廓为示意，类别仍标EEG，不使用MEG的fT单位。原生Evoked topomap每行最多7个时点，仅标时刻，配细等高线、小传感器点及右侧统一对称色条。持续正/负通道分别用白圈/黑圈，含义只在图底部说明一次，具体通道和数量保存在统计表。所有时点共用一个明确标注的10次幂显示倍率。无显著AUC簇正常跳过；AUC曲线和泛化矩阵本身不提供电极patterns。

标准w1的S1、R1、S2普通新版pattern图均有持续正负通道检验。先在完整拟合时间轴的全部通道上做被试级双侧 max-|t| 符号翻转检验，默认10000次、seed12345、校正p<0.05。某通道只有在所选AUC显著阶段的每个原始采样点都显著且组均值同为正时才画白色实心点，同为负时画黑色实心点；同一阶段的每张图使用相同的持续通道名单。任何采样点不显著、反号或无有效方差均不满足持续条件。要求完整100 Hz拟合时间轴，不把20 ms数据伪装成每10 ms绘图，也不对采样点之间作额外连续性推断。统计对象为高信心正向Haufe pattern相对零。退化的全零、常数或正负等幅列保留为不可检验，p=1，不作显著标记。

`--channel-permutations`、`--channel-alpha`、`--channel-seed`控制这项检验。输出NPZ包含`channel_*`统计字段、discrete类别及`sliding-haufe-sustained-sign-v1`绘图schema，同时写入`sustained_channels_discrete.csv`通道表和`channel_time_statistics_discrete.csv`全通道/时间点检验表。绘图采样不缩减检验范围。其它标签和legacy-discovery图沿用各自原有显示。旧低正类、均值加回版本须先由3.0补算v2，不能靠改图例或翻转旧图代替。

批量入口`submit_centered_w1_patterns.py`只接受discrete，新版worker也拒绝旧nondiscrete冻结计划。它先补算patterns，再按原4.0阶段重画31.0；只有统计NPZ、两张通道统计表、每10 ms单图和合图均完整且互相一致才记录done，并保存输出SHA256证明。旧nondiscrete 31命令转到本目录，不能继续生成nondiscrete组图；旧历史文件不自动删除。

```bash
python 3.0.single_subject_sliding_all.py --subject sub21 --analysis selected_patterns_only --load-data s1 --decode-type w1
python 31.0.group_pattern_topomaps.py --load-data s1 --decode-type w1
```

缺patterns可用selected_patterns_only补算；单类标签会记录跳过。手动时间窗须同时提供 `--tmin`、`--tmax`，单位秒、起点≤终点。`--input-root`自定义时须提供匹配的 `--group-root` 或手动双边界；legacy-discovery需手动时间。显式figure-dir/result-dir按给定目录保存，不再附加默认子目录。

discrete w1批量补算和组图重绘使用[Python总览](../README.md#centered-w1-patterns)的 `submit_centered_w1_patterns.py`。该批次复用已完成4.0的确切被试队列及显著簇，先补算patterns，再afterok运行31。普通patterns图覆盖 `figures/decoding_pattern_topomaps_discrete/` 下本条件文件。无显著簇会清理旧条件图并记录正常跳过。其它目标的旧普通patterns需按新版3.0/31重算后再解释。

**`--channel-analysis`**仅用于3.0→4.0 standard九条件：重新读取对齐EEG，输出同AUC模型的有符号pattern、平均绝对pattern、原始/标准化filters和留出集通道扰动ΔROC AUC。固定C、L1/liblinear/balanced模型与原standard score一致；每时点pattern/权重用全试次拟合，性能依赖仅在外层留出试次评分，默认每通道20次扰动。

```bash
python 31.0.group_pattern_topomaps.py --channel-analysis --stage subject --subject sub21 --load-data s1 --decode-type w1
python 31.0.group_pattern_topomaps.py --channel-analysis --stage group --load-data s1 --decode-type w1
python 31.0.group_pattern_topomaps.py --channel-analysis --stage all --load-data s1 --decode-type w1
```

stage subject只计算指定被试，且使旧组状态stale；stage group在完整队列都完成后汇总；stage all先完成队列再汇总。`--all-conditions`用于此31.0模式的九条件。无显著簇为合法跳过。

原始单位权重为标准化系数/scaler.scale_，pattern为中心化sample_Cov(X)@原始单位权重，不加回均值、不归一化成百分比。正号对应输出正类。旧pattern路径使用过不同L2模型和均值转换，不能据此要求新pattern与旧图相同。

以下baseline逐折复现要求仅属于 `--channel-analysis` 模式；普通v2 patterns不重新计算AUC。该模式必须逐折×逐时间复现原scores_raw的baseline AUC，并匹配4.0该被试的整条曲线；模型、标签、trial、预处理或时间不一致会停止，不放宽容差。保留的旧low-positive w1 score按真实旧标签复现原CV/模型，通过后仅将patterns、filters、standardized_filters、intercepts乘−1，形成高信心正向表示。baseline/permuted/ΔAUC不变，fit/output标签、哈希、正类和signed_output_multiplier分别保存；未知或矛盾来源拒绝纳入，不做任意被试间sign-align。

先平均每人的扰动、CV和簇内全部时间，再跨被试汇总均值/SEM；重复不是独立被试。组阶段要求原4.0完整队列、当前指纹和成功状态，不能把单被试完成当作组完成。结果位于 `results/decoding_channel_attribution_discrete/<condition>/<sub>/` 和 `<condition>/group/`；图片为figures同名路径的channel_maps与channel_ranking，含四面板、排名和收敛警告。普通pattern输出则为 `decoding_pattern_topomaps_discrete/<condition>/<pattern>_<tmin>_<tmax>s/`。

上述channel-analysis是一项在同批数据显著窗内进行的描述性通道分析，不产生逐通道显著性。pattern、权重和ΔAUC回答不同问题；相关通道可能共享信息，PFI不等于独立贡献比例、因果作用或源定位。原AUC/簇不是因为补做通道分析就必须重算；若4.0与当前单被试输入不一致，先更新4.0再计算。

<a id="idi-c"></a>
## 联合难度ERP→c回归

32.0按session和原零基trial_id匹配实际保留R1 epochs与行为，剔除无效行为前保留原始索引；在同批匹配试次上计算ERP与 `c=mean(acc2)-mean(acc1)`。R1窗为−0.5～0.8 s、100 Hz、baseline=None，要求v2未经基线校正clean FIF。

两任务绝对难度分别采用右闭区间 `(0,.5]`、`(.5,1]`、`(1,1.5]`、`(1.5,2]`、`(2,20]`，默认又要求二者严格小于2.5，因此末箱实际为 `(2,2.5)`；零不入箱。保留task1外层×task2内层25格，CSV的bin1/bin2为零基。

每人格默认无放回抽取min(20,可用试次数)，重复100次；同次抽样同时算ERP/c，最后每人每非空格只贡献一条样本。1–19试次格保留实际试次数，空格为missing_no_trials，不补零或因此丢掉其他格。少试次格估计不稳定，重复抽样不增加独立样本数。缺EEG/session可记录后跳过，重复trial或来源矛盾写error；auto批次继续，最终错误退出。

33/34合并所有有效被试×格训练逐时间StandardScaler+Ridge。外层LeaveOneGroupOut留出整人，内层GroupKFold也按人分组，默认5折以负MSE选alpha=0.01/0.1/1/10/100/1000；至少6名有效被试。两份预测一致，最终指标分别为R²、explained variance；全局指标按留出样本等权，格指标来自同一个模型，并非25个独立模型。

```bash
python 32.0.server_single_subject_idi_c.py --subject auto --sample-size 20 --n-resamples 100
python 33.0.group_idi_c_regression_R2_score.py
python 34.0.group_idi_c_regression_explained_variance_score.py
```

32支持单被试、`--sample-size 0`使用全部匹配试次、`--n-resamples`、`--max-difficulty`及裁剪参数；同组输入必须配置一致。33/34支持排除被试、alphas、inner-splits和路径覆盖。`--predictions-npz <已有新组结果NPZ>`可复用同一留出预测重评分/重绘，改变排除集合或模型则须重新拟合。

输出根为 `results/idi_c_discrete`：单人 `subXX_idi_c_bins_discrete.npz`及bin_summary/matched_trials/run_status；组为group_joint_bins_R2_score或group_joint_bins_explained_variance_score。保存25格valid mask、真实试次数、抽样索引、原试次key、ERP/c重复值与均值、目标/预测、两层被试划分和排除审计；组sliding图片平铺到 `figures/group_sliding_category_comparison/`。

当前没有此流程的置换显著性检验。组流程使用discrete被试，行为表人数/格数应与匹配EEG后的最终计数分别记录。

<a id="matrix-comparison"></a>
## 完整泛化矩阵的discrete检验

36.0读取discrete的6.0 standard正式结果及各被试CV平均矩阵，对S1→R1、S1→S2、R1→S2的完整w1矩阵检验ROC AUC是否高于0.5。在本目录运行：

```bash
python 36.0.group_s1_w1_to_s2_window_cluster.py
```

默认10,000次置换、seed12345、二维相邻时间网格，使用被试级符号翻转的单样本单尾t簇检验。校正覆盖每个方向的完整矩阵。所有方向输入都有效才记录完整成功。被试先平均CV，正t表示组均值高于0.5。

结果为 `results/group_w1_generalization_discrete/`，图片为figures同名目录，每方向一张discrete AUC矩阵图。保存逐被试矩阵、均值/SEM、t、簇p/H0及源文件SHA256。原36.0双类别比较和更早的固定窗版本保留为历史结果，当前输入无需nondiscrete资料。

<a id="window-pfi"></a>
## 窗口平均EEG的PFI

37.0每折对S1 `[0,.15)` s的15个时间点分别拟合源模型；测试X为相同留出试次S2 `[.2,.3)` s的EEG时间均值，y仍为任务一w1信心标签。逐源模型调用 `sklearn.inspection.permutation_importance(scoring='roc_auc')`；这不是读取旧pattern或显著簇图，也不是40.0的逐目标时间格PFI。

沿用100次80/20外层划分、固定C=1、L1/balanced、seed12345、20次扰动。需要重新读EEG拟合；Scaler只拟合S1训练试次。保存15个模型的baseline、通道ΔAUC、逐折索引/权重/来源，组均值及SEM以被试为单位，不自动产生组p值。

```bash
python 37.0.plot_channel_pattern_and_importance.py --stage subject --subject sub21
python 37.0.plot_channel_pattern_and_importance.py --stage group
```

默认stage all；支持 `--subjects` 显式完整队列、`--n-splits`、`--n-repeats`、`--n-jobs`、`--overwrite`和路径覆盖。组阶段须等待全部被试完成并使用一致参数。单人专用结果在cross_task_generalization_discrete/<sub>/standard下；组结果/图在group_cross_task_generalization_discrete/standard/s1_to_s2_w1_permutation_importance。schema为cross-lock-window-permutation-importance-v1，旧sensor_time_maps或昨日 `--all-conditions`流程不作为缓存。

<a id="dot-line"></a>
## 点线双向交叉解码

38.0/38.1/39.0分别做单被试、任务生成及组汇总；39.1比较类别。任务一和任务二各自处理点→线/线→点，默认S1/S2×acc1/acc2/w1×两个方向共12条，R1可显式选取。

每次从源域按标签分层无放回抽取floor(0.8×源域试次数)，拟合Scaler和固定C=1、L1/liblinear/balanced分类器；剩余约20%源域不使用，不做validation、不选参、不计算源域验证AUC。使用相反任务全部有效试次评分，默认重复100次、seed12345。保留参数test_size=.2表示源域不使用比例。目标/通道/行为/marker/session逐项核对；点线随session交替，因此跨任务结果同时可能包含session影响。

```bash
python 38.0.single_subject_dot_line_cross_decoding.py --subject sub21 --load-data s1 --decode-type w1 --direction dot_to_line
python 38.1.generate_jobs_dot_line_cross_decoding.py
python 39.0.group_dot_line_cross_decoding_cluster.py --load-data s1 s2 --decode-type w1
```

需要只生成w1时，将38.1顶部decode_type改为 `('w1',)`，load_data为 `('s1','s2')`。生成目录默认bash_dot_line_cross_train80v3_discrete，每任务一份带类别/锁时/目标/方向的Python与proc shell，可用sbatch，也有run_all_ssh.sh。

组分析先平均每人的重复测试AUC，再以被试对0.5做单尾时间簇置换，默认5000次、alpha=.05、至少3人；校正限各条件全时间轴。输出为 `results/decoding_dot_line_cross_discrete/<sub>/` 和 `results/group_dot_line_cross_discrete/<condition>/`，组sliding图片平铺到 `figures/group_sliding_category_comparison/`。NPZ必须schema_version=3、匹配category、sampling_scheme=stratified_source_subsample、默认train_fraction=.8，保存train_indices/unused_indices/test_indices及trial审计。旧schema 2、缺类别或来源/状态不一致的文件不能靠改名纳入。


<a id="dot-line-within"></a>
## 四条件各自内部的信心解码

42/43系列分别计算S1点、S1线、S2点、S2线。标签为 `abs1 >= subject_w1`，S2也沿用abs1及原来的被试w1阈值；0为低信心，1为高信心。按对应S1/S2事件码11/12与21/22识别点/线，核对被试、session、trial_key和行为对齐。

每个条件先筛选该被试该阶段该类型的全部有效试次，再用StratifiedShuffleSplit分层划分80%训练、20%测试，重复100次、seed12345。Scaler仅拟合训练集；固定C=1、L1/liblinear、balanced、max_iter3000，无额外validation或选参。每次只在同一条件的留出20%评分。划分单位为试次，训练和测试可包含同一session的不同试次。标签单一或无法在两端保留两类时记录skipped。

42.1默认每人4个任务，每份定制Python固定真实项目根目录，配套一份 `#!/bin/bash -l` shell；复制当前settings/utils/baseline依赖。默认生成 `bash_dot_line_within_run1_discrete`，同时保存subjects.json及精确jobs.txt；已存在生成目录会拒绝覆盖。

43.0先平均每人100次测试AUC，再以被试为单位对0.5做单尾时间簇置换（5000次、alpha=.05、至少3人）。43.1保留旧编号，生成相同四条件的discrete单组图和黄色显著段。校正范围为每个条件的完整时间轴。

```bash
python 42.1.generate_jobs_dot_line_within_decoding.py
python 43.0.group_dot_line_within_decoding_cluster.py
python 43.1.group_dot_line_within_decoding_category_comparison.py
```

单被试数值/审计文件保存在 `results/decoding_dot_line_within_discrete/<sub>/`，43.0组数值在 `results/group_dot_line_within_discrete/<condition>/`，组图平铺到 `figures/group_sliding_category_comparison/`。43.1数值使用上文兼容入口目录。结果校验高信心规则、实际abs1标签、同域marker、逐次索引分区及配置，重跑相同条件覆盖同名文件。

discrete批量生成、Slurm单被试数组和afterok组任务使用 [submit_dot_line_within_slurm.sh](../submit_dot_line_within_slurm.sh)，用法见[Python总览](../README.md#dot-line-within-slurm)。日志目录带时间戳，结果目录使用固定位置。

<a id="dot-line-loso"></a>
## 跨被试点线LOSO解码

44/45系列实现2026-11-18选定的方法：每轮用同类别其他所有被试的点任务全部有效试次训练，测试留出被试的线任务；反方向用其他人的线训练、留出人的点测试。S1和S2分别运行，均只解码w1；每条试次按其被试自己的 `abs1 >= w1` 定义高信心。留出被试的任何试次都不参与训练或Scaler拟合，不先跨被试平均EEG，也不再随机抽80%源试次。

| 系列 | 训练与测试的关系 | 组层面汇总 |
| --- | --- | --- |
| 38/39 | 同一个人的点→线、线→点 | 平均个人跨类型AUC |
| 42/43 | 同一个人的点或线各自内部划分 | 平均个人内部留出AUC |
| 44/45 | 其他人的点→留出人的线，反向同理 | 等权平均留出被试AUC |

44.0的prepare阶段只读取一次各人的原始已清理epochs，核对trial/session/行为/点线marker/共同S1基线与时间轴，按共同通道顺序写入内容寻址NPZ及cohort.json。44.1冻结被试清单、参数、项目根目录及生成文件SHA256。每人默认4份定制Python及对应 `#!/bin/bash -l` shell，每个锁时另有1份prepare Python/shell。数据准备完成后再提交fold，不能直接在未准备缓存时运行fold。

每个时间点沿用训练集StandardScaler和固定C=1、L1/liblinear、balanced、max_iter3000的逻辑回归，无额外validation或选参。fold保存留出试次decision_function、AUC、全部源/目标trial身份、参与训练的其他被试及缓存指纹。目标或合并训练集单类时写入可审计skipped；该被试的源试次仍可用于其他人的训练。缺文件、错位或失败折会报错，不靠组水平静默丢弃；不足2名有效留出被试停止组检验。

45.0对有效留出被试的AUC等权平均，不把试次多的人赋予更大组权重。阴影为被试间样本SD，仅表示分布宽度，不是独立折置信区间。各轮训练集重叠，因此不使用39.0的被试分数符号翻转检验。当前推断固定训练好的源域模型，在每个留出被试及session内部随机重排目标域标签，同一次重排同步用于全部时间点；保存的原始预测通过秩公式重新评分，无需重新拟合模型。每方向目标域均不参与任何该方向源域模型训练，这是条件检验的前提。

默认5000次、seed12345、正向alpha=.05，使用相同的组统计量形成相邻时间簇，以置换最大簇质量给出 `(1+超出次数)/(B+1)` 校正p。t分位点作成簇规则，p来自目标标签条件置换。校正覆盖每个锁时×方向的完整时间轴。单类session内部不能重排的标签原样保留，置换在各session内部进行。当前流程只计算discrete。

从项目scripts/py目录运行批量入口，默认生成discrete任务并建立prepare→fold→group的afterok依赖。共2项准备、每人4折任务、1项组分析，默认并发4，prepare/fold总内存32G，group16G。已有生成目录用 `--reuse`，该模式核对原队列和哈希。

```bash
bash /home/ChenQi_13/xiangmu/scripts/py/submit_dot_line_loso_slurm.sh
# 已经用44.1生成或已有本套LOSO目录时：
bash /home/ChenQi_13/xiangmu/scripts/py/submit_dot_line_loso_slurm.sh --reuse
```

本类别生成目录为 `bash_dot_line_loso_run1_discrete`；输入缓存为 `results/decoding_dot_line_loso_inputs_discrete/<s1或s2>_w1/`，留出折为 `results/decoding_dot_line_loso_discrete/<sub>/`，组统计为 `results/group_dot_line_loso_discrete/<condition>/`，组图平铺到 `figures/group_sliding_category_comparison/`。组文件包含group.npz、metadata.json、included/skipped/fold_audit.csv、clusters.csv、timepoint.csv；平铺图名含LOSO、类别及方向，PNG/PDF同名。与原38/39、42/43结果目录分开，旧分数不能代替新模型训练。具体提交及进度查询见[Python总览](../README.md#dot-line-loso-slurm)。

<a id="pfi-stages"></a>
## 三阶段通道PFI

40.0从EEG重新计算单被试，40.1生成定制Python/Slurm，41.0读取discrete的单被试PFI并画三行单列地形图。

- S1训练 `[150,300)` ms，100 Hz下15个源模型。
- S2测试 `[0,100)`、`[100,200)`、`[200,300)` ms，每阶段10点；左闭右开，300 ms不纳入。
- 标签为同一试次任务一w1高/低信心。外层80/20试次划分，S1训练与S2测试不能包含同一原trial。
- 固定C=1、L1/liblinear/balanced、max_iter=3000，默认100次划分、20次扰动、seed12345、n_jobs=4。
- 在每个S1×S2时间格调用sklearn permutation_importance，再平均ΔROC AUC到阶段；没有先平均EEG。每折15×30=450次调用，比37.0更耗时。

ΔROC AUC=原始留出AUC−通道打乱后的AUC，保留负值。保存CV索引、输入/标签指纹、原trial、配置及种子；旧AUC或Haufe pattern不能代替fitted estimator。已有文件默认拒绝覆盖，确需补算使用40.0的 `--overwrite`并保持参数一致，之后更新41.0；单被试保存与组报告通过文件锁协调。

```bash
python 40.1.generate_jobs_confidence_pfi_stages.py
cd /home/ChenQi_13/xiangmu/scripts/py/bash_confidence_pfi_stages_stage1_discrete
for job in proc_sub*.sh; do [ -f "$job" ] || continue; sbatch "$job"; done
```

discrete单被试完成后，在本目录运行 `python 41.0.group_confidence_pfi_stage_topomaps.py`。默认读取 `bash_confidence_pfi_stages_stage1_discrete/subjects.json` 的队列和参数；清单不存在时扫描discrete的单被试目录。换run_tag可用 `--discrete-cohort` 指定匹配清单，`--project-root` 可覆盖项目根。缺失、失败、不匹配输入会报错，合法单类/不足分层者保存可审计skipped，组统计至少3名有效被试。

组统计先得到每人3阶段×通道平均PFI，再用mne.stats.permutation_cluster_1samp_test检验discrete的PFI>0（单尾t、被试符号翻转）。默认10,000次、seed12345、alpha=.05，校正覆盖电极邻接×相邻三个阶段。单样本符号翻转要求零假设下被试效应对称。

图行对应S2三阶段，单列显示discrete被试均值，三阶段共享以0为中心的色阶。白圈表示PFI>0的空间×阶段显著簇成员。无显著簇时正常输出不带白圈的图。PFI>0与baseline AUC>0.5分别检验，S1范围参考已看过的泛化结果，因此属于探索性分析。

标题 `ROC AUC=mean±SD`来自baseline_auc：先每人平均CV、15个S1源时间和该阶段10个S2时间，再跨被试算均值及样本SD（ddof=1）。单条水平colorbar显示负端点、0、正端点，单位ΔROC AUC。

单被试位于 `results/confidence_pfi_three_stage_discrete/<sub>/<sub>_s1_to_s2_w1_pfi_stages_discrete.npz`。组结果位于 `results/group_confidence_pfi_three_stage_discrete/`，含group.npz、subjects.csv、sensor_stage_statistics.csv、within_clusters.csv、stage_roc_auc_summary.csv、subject_stage_roc_auc.csv、status.json。图片为figures同名目录下 `confidence_pfi_stages_discrete.png/pdf`。新schema为 `confidence-pfi-three-stage-discrete-v1`，已有discrete单被试PFI可直接重跑41.0。41独立运行，sliding批量重绘见[Python总览](../README.md#sliding-all-replot)。

<a id="heldout-haufe"></a>
## S1/R1模型在S2留出试次上的Haufe图

上级目录的 `confidence_haufe_stages.py` 默认只处理discrete。S1路径复用40.0保存的S1模型系数、标准化参数和训练/测试索引，训练窗为[150,300) ms。R1路径沿用standard参数重新拟合R1逐时间模型，默认训练窗[-500,300) ms，可用 `--r1-window-ms START STOP` 指定10 ms对齐的子窗。

每折使用源锁时训练试次的权重，测试X为S2对应留出试次的各通道EEG，测试y为同批试次的任务一w1标签。先逐源时间×目标时间计算 `Cov(X_test) @ w_train`，再对三个S2阶段分别平均，最后按被试等权平均。pattern颜色为信号与高信心方向解码分数的协变，各阶段ROC AUC单独显示为被试均值±样本SD。

```bash
/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python \
  /home/ChenQi_13/xiangmu/scripts/py/confidence_haufe_stages.py \
  --project-root /home/ChenQi_13/xiangmu --train-lock s1 r1
```

S1图与数值使用 `figures/confidence_haufe_three_stage/` 和 `results/confidence_haufe_three_stage/`；R1对应目录在各自的 `r1_to_s2/` 子目录。自定义R1窗另加窗口名，指定被试预览写入 `discrete_preview/`。图片为三行单列，数据含每人三阶段pattern、ROC AUC、均值和输入指纹。Haufe输出与41的PFI及其显著簇采用各自统计对象，当前Haufe图按描述性结果展示。

<a id="outputs"></a>
## 输出、状态与兼容

以下路径相对项目results/；figures下通常有对应同名目录。被试或条件子目录及文件名由各入口保留。

| 分析 | 单被试/输入根 | 组结果根 |
| --- | --- | --- |
| standard sliding | decoding_idsess_discrete | group_sliding_permutation_cluster_discrete |
| early/late sliding | decoding_session_compare_discrete | group_session_compare_discrete |
| 信心内正确率 | confidence_conditioned_auc_discrete | group_confidence_conditioned_auc_ttest_discrete |
| 连续距离sliding | decoding_confidence_distance_sliding_discrete | group_sliding_confidence_distance_cluster_discrete |
| abs2门控 | decoding_idsess_abs2_gt1_discrete | group_sliding_gateabs2_permutation_cluster_discrete |
| 难度分组信心 | decoding_confidence_by_difficulty_discrete | group_sliding_confidence_by_difficulty_cluster_discrete |
| 六类跨锁时 | cross_task_generalization_discrete/<sub>/<family> | group_cross_task_generalization_discrete/<family>/cross_lock |
| 27/29历史跨锁时 | cross_task_generalization_discrete/<sub>及early/late | group_cross_task_generalization_discrete/cross_lock_all或cross_lock_session_compare |
| 普通pattern | decoding_idsess_discrete的patterns输入 | decoding_pattern_topomaps_discrete |
| 通道分析 | decoding_channel_attribution_discrete/<condition>/<sub> | 同条件/group |
| ERP→c | idi_c_discrete/<sub> | idi_c_discrete/group_joint_bins_<metric> |
| 点线交叉 | decoding_dot_line_cross_discrete/<sub> | group_dot_line_cross_discrete/<condition> |
| 三阶段PFI | confidence_pfi_three_stage_discrete/<sub> | group_confidence_pfi_three_stage_discrete |
| 完整w1泛化矩阵 | group_cross_task_generalization_discrete/standard/cross_lock | group_w1_generalization_discrete |
| 留出S2 Haufe | S1读取40.0存档，R1读取clean_discrete | confidence_haufe_three_stage及r1_to_s2子目录 |

普通standard文件例如 `subXX_s1_w1_sliding_scores_discrete.npz`，主要保存scores_raw、scores_mean、times及模型/预处理/标签元数据；patterns使用专门patterns.npz。组图的n是该条件有效纳入人数，不必等于clean目录总人数；优先看included_subjects、skipped_subjects、rejected_subjects或subjects.csv及summary中的原因。没有两类标签不能估计ROC AUC，不能用伪造0.5填补。

旧信心正类为abs1<w1时，纯ROC AUC在训练/测试正类同时互补的二分类下可保留其估计含义；这不保证重新分层抽样后的重算逐位相同。高/低条件筛选、high−low差值、有符号patterns/filters/probability必须核对方向。当前通道模式有显式旧fit→新output改向审计；27/29→28/30的旧纯AUC兼容只在验证读取时明确启用，未知规则、阈值/元数据矛盾、单类分区仍拒绝。不改写源score冒充新拟合。

状态通常含pending/done/skipped/error或not_estimable；具体以入口schema为准。只认本轮成功状态、完整队列、来源指纹及所选配置；旧输出文件存在、脚本出队或单个被试done都不能替代组报告成功。重算源数据或更改模型/标签/排除集合后，需更新受影响的组结果。

历史temporal_generalization等根目录不自动搬动。新跨锁时与旧同锁时、旧点线schema不能混读；历史结果可保留追溯，但不能只改文件名或移动目录来伪装新科学定义。验证记录使用过合成数组/FIF与本地已有输出；真实研究数据是否完成，以服务器本轮任务日志和结果状态为准。

<a id="r1-s2-dot-line"></a>
## 48–49：R1→S2被试内点线泛化

只处理discrete，两个方向为点R1→线S2、线R1→点S2。R1类型取同一试次S1的刺激标记，S2类型取S2标记；11/12为点，21/22为线。两个锁时都预测Task1信心：`abs1 >= sub2.w1`为高信心1，`abs1 < sub2.w1`为低信心0，等号归高。

**必须按原始试次留出。**同一试次的R1与S2任务类型相反，因此“点R1”和“线S2”可以是同一试次。先按唯一trial_key取两个锁时的清理后共同试次，核对行为、标记、通道及session；然后在每个方向内部做100次分层80%/20%划分。用80%试次的R1训练，仅用其余20%对应的S2测试，不另设validation，也不把全部S2试次当成独立测试集。任意一方向无法同时形成双类别训练和测试时，整名被试记录skipped，不使用单方向替代双向均值。

R1训练窗为[-500,300) ms，S2测试窗恢复完整[-420,300) ms，100 Hz下每个方向均为80×72矩阵。保留刺激前S2时间及所有矩阵单元，不依据两个事件窗口的物理时间重叠作剔除或遮罩。保留现有S1共同基线[-1.2,0] s、固定StandardScaler＋L1逻辑回归（liblinear、balanced、C=1、max_iter=3000）、随机种子12345。scaler只在每次训练集拟合；不调参、不做标签反向或按AUC翻转。按原始试次留出训练/测试的规则仍保留。

两个方向始终分开保存，不计算双向合成均值。每个方向的100次划分形成一名被试的方向矩阵，再在该方向内等权平均被试。49.0对点R1→线S2、线R1→点S2分别检验ROC AUC是否高于0.5；观测单位为被试，不将方向或CV重复当作额外被试。各方向使用二维时间相邻簇置换检验（默认5000次，簇形成p=.05），对两个方向的簇p再做Bonferroni校正，最终p<.05标黑色轮廓。图中只有两个方向各自的组结果，没有双向平均面板。使用两方向均有效的共同被试队列。该流程保留任务类型与session的关系；不是44–45的跨被试LOSO训练。

服务器上推荐用一次提交器调用48.1生成单被试任务，并自动接上49.0：

```bash
ROOT=/home/ChenQi_13/xiangmu
PY=/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python
R1_S2_ROOT="$ROOT" R1_S2_PYTHON="$PY" R1_S2_PARALLEL=4 \
  bash "$ROOT/scripts/py/submit_r1_s2_dot_line_slurm.sh"
```

每人只有一个数组元素，默认最多同时运行4人，每人4 CPU、每CPU 5G、100小时、账户ChenQi_13。所有单被试作业成功退出后，49.0通过整批数组的afterok依赖自动启动，1 CPU、16G、100小时；单类别等合法skipped允许进入组水平排除清单，计算报错则阻止组任务启动。运行器使用登录Bash及指定环境Python绝对路径，不需要在提交终端激活Conda。`R1_S2_PARALLEL=8`改变下一批并发数，`R1_S2_CPUS`同时设置分配核数和单被试n_jobs。

每批生成新的`r1_s2_dot_line_run_<时间>_<随机值>/`：`bundle/`保存48.1生成的每人Python/shell、jobs.txt和subjects.json，`runtime/`保存组水平运行依赖，`logs/`保存single与group输出/错误，`markers/`保存done/failed/exitcode。两套源码快照均有SHA256校验，组水平仍读取真实项目的本轮结果。主目录相同作业名仍有在途任务时拒绝重复提交，避免并写结果。

`scripts/py/latest_r1_s2_dot_line_run.txt`在单被试数组成功提交后立即记录本批目录，`job_ids.txt`及single_job_id.txt/group_job_id.txt记录作业号；组任务提交失败时仍可追踪已提交的数组。自动发现要求被试目录同时有R1/S2的ICA FIF。可给提交器追加`--subjects sub21 sub22`只跑指定被试。

若要手动生成，仍可直接运行48.1；其默认目录为`bash_r1_s2_dot_line_run1_discrete`，已存在时用新的`--output-dir`或修改run_tag。生成器支持`--n-jobs`、`--n-splits`等参数，定制Python和对应shell可单独直接运行。

自动流程已包含组水平。只有需要单独重算组水平时，才在单被试任务全部结束后运行：

```bash
RUN=$(cat "$ROOT/scripts/py/latest_r1_s2_dot_line_run.txt")
"$PY" "$RUN/runtime/49.0.group_r1_s2_dot_line_cluster.py" \
  --project-root "$ROOT" \
  --cohort "$RUN/bundle/subjects.json"
```

单被试写入`results/decoding_r1_s2_dot_line_discrete/subXX/`，`scores_raw`为方向×重复×R1时间×S2时间，`scores_direction_mean`为方向×R1时间×S2时间，不再保存双向合成的scores_mean。另有trial_key、各方向训练/测试索引、共同试次审计CSV和状态JSON。组水平数值在`results/group_r1_s2_dot_line_discrete/`，保存两个方向的逐被试矩阵、组均值/SD、t值、簇和校正前后p；PNG/PDF在`figures/group_r1_s2_dot_line_discrete/`。新schema为`r1-s2-dot-line-directional-full-window-v3`，旧0–300 ms及双向平均版本不能混入。需要重新运行48.0及49.0，旧结果不能补出刺激前部分。每次运行覆盖本分析同名输出，失败或人数不足时清理本脚本的旧组图/数值，并保留本轮排除清单。

<a id="modules"></a>
## 公共模块

| 模块 | 职责 |
| --- | --- |
| common_settings.py / utils.py / eeg_baseline.py | 类别路径、标签/拟合参数、trial对齐、数据加载与S1共同基线 |
| analysis_layout.py | 六类编号、分析族和历史源文件映射 |
| cross_generalization_inputs.py / cross_generalization.py / cross_generalization_group.py | 当前跨锁时交集与目标、逐时间模型及CV、组簇和配对统计 |
| temporal_cli.py / temporal_jobs.py | 编号泛化CLI与任务副本生成，当前入口调用cross路径 |
| temporal_inputs.py / temporal_generalization.py / temporal_group.py | 保留的历史同锁时底层实现，部分公共接口仍被现功能使用 |
| generalization.py | 27–30历史跨锁时模型/档案读取及显式纯AUC极性兼容 |
| sliding_category_comparison.py | 八个.1兼容入口共用的discrete加载、单组/被试内统计、绘图及状态 |
| group_plot_style.py | 每次绘图最后统一轴标签、紧凑端点、seaborn去网格/边框和外侧图例 |
| channel_attribution.py / channel_attribution_cli.py / channel_attribution_group.py | 31通道模式的拟合/扰动、来源与阶段管理、组汇总/地形图 |

公共模块由编号入口导入。部署discrete分析时同步本目录入口及其配套依赖。后续功能及参数更新直接维护本README对应章节。

<a id="behavior-difficulty"></a>
## 46–47：由行为差异选择难易阈值

| 入口 | 用途 |
| --- | --- |
| [46.0](46.0.single_subject_behavior_defined_difficulty.py) | 单被试一个锁时/目标，分别在hard/easy中做sliding |
| [46.1](46.1.generate_jobs_behavior_defined_difficulty.py) | 每被试×S1/R1/S2×acc1/acc2/w1生成定制Python和Slurm shell |
| [47.0](47.0.group_behavior_defined_difficulty_cluster.py) | 同一被试的hard/easy曲线叠加、各自对0.5及配对难易差的时间簇检验 |
| behavior_difficulty.py | 冻结定义读取、Task1身份核对、拟合、生成与组统计公共模块 |

行为选择由 [define_behavior_difficulty.py](../4.behavior_analysis/define_behavior_difficulty.py) 完成：dual内合并两任务，按固定中心0.25、0.75、1.25、1.75、2.25、2.75做被试配对单侧2nd>1st，六次BH-FDR。取首次分箱均值2nd≤1st之前，显著正差中差值最小的那个中心作为阈值。不是最小σ，不是显著箱并集，也不是probit曲线交点。当前行为数据选0.75；数值由每次分析生成的definition.json决定。

所有锁时始终按Task1分组：`abs1 < 阈值`为hard、`abs1 >= 阈值`为easy，等号归easy。即使S2也不用abs2分组。每条EEG保留试次须通过原session/trial_id与冻结行为的abs1/abs2、acc1/acc2和Task1类型校验，缺少来源、校准不符或EEG被试不在行为队列时停止。旧23/24以及公共DIFFICULTY_RULE不修改，不混用原有难易结果。

**w1限制：**w1标签本身是另一个abs1单阈值，因此任意难易单阈值都使至少一侧信心标签恒定，不能做成对hard/easy的w1 ROC AUC。46.0保留可估计侧、另一侧记skipped；47.0明确输出not_estimable而不伪造AUC或图。acc1/acc2按现有标签正常比较。此限制不由改变CV、阈值从1改为0.75或增加试次数解决。

模型沿用StandardScaler + balanced L1 LogisticRegression（固定C、liblinear），100次80/20分层shuffle split、seed12345，参数来自当前本目录common_settings。先按难易筛trial，再在各自内部CV；不把hard训练集测试到easy，也不调参。保存每次训练/测试的原EEG行号、完整trial_key、class counts、规则hash与源码/环境指纹。两组试次数不强行配平。

服务器先同步本目录新入口/公共模块及配套common_settings、utils、eeg_baseline、group_plot_style，行为检查脚本位于4.behavior_analysis。先运行行为检验，成功后再生成任务：

```bash
/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python /home/ChenQi_13/xiangmu/scripts/py/4.behavior_analysis/define_behavior_difficulty.py
cd /home/ChenQi_13/xiangmu/scripts/py/3.decoding_discrete
/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python 46.1.generate_jobs_behavior_defined_difficulty.py
bash /home/ChenQi_13/xiangmu/scripts/py/bash_behavior_difficulty_behavior1_discrete/submit_all.sh
```

46.1顶部可编辑subjects、load_data、decode_type、definition、n_jobs、run_tag和max_concurrent。需要在服务器生成，生成文件含本机绝对路径；默认并发4、4CPU/16G/100h。生成目录非空时拒绝覆盖，换run_tag。每个任务的一份.py和一份.sh运行两种难易子集；另生成submit_array.sh、group.sh和submit_all.sh，submit_all通过afterok接组分析。没有自动提交。保留#!/bin/bash -l与绝对Conda路径。

生成目录复制冻结definition.json、源码依赖和manifest.json。手动组分析也应传 `--definition /任务目录/definition.json --cohort /任务目录/manifest.json`，还可用--load-data/--decode-type/--n-permutations限制运行范围。每类别运行一遍即可得到本类别难易叠图；它不调用独立组检验比较hard与easy，统计采用同一被试的hard−easy差值。

独立输出：`results/decoding_behavior_difficulty_discrete/<规则hash前12位>/<sub>/`保存每个锁时/目标的NPZ；group结果和figures分别在 `group_behavior_difficulty_discrete/<规则hash前12位>/<锁时_目标_behavior_difficulty>/`。组目录有subjects.csv、clusters.csv、group.npz和status.json，上层有summary.csv；不同定义hash自动分开，不覆盖原难易结果。

组统计只使用hard/easy两条件均可估计的discrete共同被试。hard/easy各对0.5作单侧时间簇检验，hard−easy作双侧配对时间簇检验，默认5000置换；校正分别针对每个条件、每条检验的时间轴。图为被试均值±SEM：hard蓝实线、easy橙虚线；各自显著段黄/红，配对差异顶部黑线。沿公共样式显示ROC AUC及stimulus/response横轴、去网格/上右边框、紧凑刻度和轴外best图例，图例不显示n。

这是同批行为选择出的探索性划分。解码结果尚需在真实EEG上运行；不能把本地合成测试当成真实研究结果，也不能把难易AUC差直接归因于难度而忽略试次数差异。

discrete统一提交入口为上级目录的 `submit_behavior_difficulty_slurm.sh`。服务器运行 `bash /home/ChenQi_13/xiangmu/scripts/py/submit_behavior_difficulty_slurm.sh`，重新计算行为定义，调用本目录46.1生成S1/R1/S2×acc1/acc2/w1任务。默认并发4（环境变量BEHAVIOR_DIFFICULTY_PARALLEL可改）。数组成功后通过afterok运行冻结47.0，另用afterany提交逐被试汇总。

每个任务目录的 `subject_status.csv` 记录全部目标状态，`w1_status.csv` 及 `w1_unpaired_subjects.txt` 列出每被试每锁时的hard/easy状态、各类试次数与跳过原因。completed含正常的单类skipped，不等于两侧均能计算AUC。w1全部被试均无法配对比较，但可估计侧仍保存；缺失/异常另外标记。用 `/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python /home/ChenQi_13/xiangmu/scripts/py/check_behavior_difficulty.py` 查看最新提交、完成数、组条件状态和报告位置。运行记录位于 `scripts/py/latest_behavior_difficulty_run.txt` 指向的目录，不依赖被关闭的Slurm accounting。
