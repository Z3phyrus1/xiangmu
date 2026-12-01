# nondiscrete EEG 解码

本目录作为历史 nondiscrete 分析保留。当前组水平入口请使用 [discrete目录](../3.decoding_discrete/README.md)。为兼容旧启动命令，本目录八个 `.1`、31.0、36.0和41.0已转发到discrete实现，只读取discrete输入；下文双类别方法及旧路径描述属于历史记录。31.0不再生成nondiscrete拓扑图，旧文件保留追溯。

本目录读取 `data/clean_nondiscrete`，计算本类别的被试内解码及组水平分析。另一类别使用独立代码目录、EEG根目录和带类别后缀的结果；比较两类别的入口会明确读取双方，运行一次即可。

本文件统一说明编号、方法、运行、输出及旧结果处理。公共环境、补丁同步、批量重绘与日志查询见 [Python总览](../README.md)；另一类别见 [discrete](../3.decoding_discrete/README.md)。

- [输入与标签](#inputs)
- [编号与功能](#scripts)
- [运行与生成任务](#running)
- [跨锁时泛化](#generalization)
- [sliding两类别合图](#category-comparison)
- [Haufe pattern与通道分析](#channel-attribution)
- [联合难度ERP→c回归](#idi-c)
- [完整泛化矩阵的组间比较](#matrix-comparison)
- [窗口平均EEG的PFI](#window-pfi)
- [点线双向交叉解码](#dot-line)
- [三阶段通道PFI](#pfi-stages)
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
| [36.0.group_s1_w1_to_s2_window_cluster.py](36.0.group_s1_w1_to_s2_window_cluster.py) | 两类别三个方向完整w1泛化矩阵簇比较 |
| [37.0.plot_channel_pattern_and_importance.py](37.0.plot_channel_pattern_and_importance.py) | S1源模型对S2窗口平均EEG的通道PFI |
| [38.0.single_subject_dot_line_cross_decoding.py](38.0.single_subject_dot_line_cross_decoding.py) | 源点/线任务80%训练、相反任务全试次测试 |
| [38.1.generate_jobs_dot_line_cross_decoding.py](38.1.generate_jobs_dot_line_cross_decoding.py) | 点线双向Python/Slurm任务生成 |
| [39.0.group_dot_line_cross_decoding_cluster.py](39.0.group_dot_line_cross_decoding_cluster.py) | 点线测试AUC的组时间簇检验 |
| [40.0.single_subject_confidence_pfi_stages.py](40.0.single_subject_confidence_pfi_stages.py) | S1 150–300 ms→S2三阶段逐格PFI |
| [40.1.generate_jobs_confidence_pfi_stages.py](40.1.generate_jobs_confidence_pfi_stages.py) | 三阶段PFI Python/Slurm任务生成 |
| [41.0.group_confidence_pfi_stage_topomaps.py](41.0.group_confidence_pfi_stage_topomaps.py) | 两类别空间×三阶段PFI比较与地形图 |
| [42.0.single_subject_dot_line_within_decoding.py](42.0.single_subject_dot_line_within_decoding.py) | S1点/线、S2点/线各自内部w1解码，80%训练20%测试 |
| [42.1.generate_jobs_dot_line_within_decoding.py](42.1.generate_jobs_dot_line_within_decoding.py) | 每人4组独立Python/Slurm任务生成 |
| [43.0.group_dot_line_within_decoding_cluster.py](43.0.group_dot_line_within_decoding_cluster.py) | 四条件各自的被试均值AUC时间簇检验 |
| [43.1.group_dot_line_within_decoding_category_comparison.py](43.1.group_dot_line_within_decoding_category_comparison.py) | 相同条件下两类别合图及类别差异检验 |
| [44.0.cross_subject_dot_line_loso.py](44.0.cross_subject_dot_line_loso.py) | 合并其他被试点/线训练，测试留出被试相反类型；准备缓存与单折预测 |
| [44.1.generate_jobs_dot_line_loso.py](44.1.generate_jobs_dot_line_loso.py) | 每人4组LOSO Python/Slurm及每锁时1组输入准备任务 |
| [45.0.group_dot_line_loso.py](45.0.group_dot_line_loso.py) | 等权平均留出被试AUC，固定模型的目标标签条件置换及组曲线 |


27–30保留独立历史跨锁时流程及其模型/格式，不能替代5–26的当前六类泛化。35.0的历史对角线统计也不能把跨事件两个时间轴当成相同生理时刻。原 `../3.decoding/` 和 `../3.decoding(remote)/` 保留历史编号；同一个数字可能含义不同，应按完整文件名辨认。

<a id="running"></a>
## 运行与生成任务

在服务器对应类别目录运行，使用已配置的绝对Python路径。常用单条件及组入口示例：

```bash
cd /home/ChenQi_13/xiangmu/scripts/py/3.decoding_nondiscrete
/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python -u 3.0.single_subject_sliding_all.py --subject sub18 --analysis sliding --load-data s1 --decode-type w1
/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python -u 4.0.group_sliding_all_cluster.py
```

模板顶部可直接修改sub、load_data、decode_type等支持的变量，或使用各入口CLI覆盖；各入口的 `--help` 是可用参数依据。常用外层设置为100次划分、test_size=.2、seed12345，实际值随对应功能保存，不把旧 `cv_args` 或某个例子的参数当作所有分析的默认。

### sliding、点线和三阶段PFI生成器

3.1、7.1、11.1、15.1、19.1、23.1，以及38.1、40.1，在服务器生成每条任务的定制Python与对应shell。subjects通常为auto，从本类别clean目录发现被试；发现目录不等于数据完整，空目录、缺session/FIF仍须检查。40.1的auto还要求发现S1清洁FIF。

例如standard生成和批量提交：

```bash
cd /home/ChenQi_13/xiangmu/scripts/py/3.decoding_nondiscrete
/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python 3.1.generate_jobs_sliding_all.py
cd /home/ChenQi_13/xiangmu/scripts/py/bash_decoding_all_layout1_nondiscrete
for job in proc_sub*.sh; do [ -f "$job" ] || continue; sbatch "$job"; done
```

这些Slurm脚本使用 `#!/bin/bash -l`、指定conda.sh、绝对环境 `/home/ChenQi_13/miniconda3/envs/decoding_env`，并创建outputs日志目录；不依赖module命令。`n_jobs`与申请CPU数应一致，不能把每个作业的 `-1` 理解成只使用其已申请CPU。批量并发管理及整批重绘统一使用 [Python总览](../README.md) 中的入口。

| 功能 | 默认生成目录（相对scripts/py） | 每被试任务数 |
| --- | --- | ---: |
| 3.1 standard | `bash_decoding_all_layout1_nondiscrete` | 9 |
| 7.1 early/late | `bash_decoding_session_compare_layout1_nondiscrete` | 18 |
| 11.1 信心条件内正确率 | `bash_confidence_conditioned_auc_layout1_nondiscrete` | 1，内部执行全部条件 |
| 15.1 连续距离 | `bash_sliding_confidence_distance_layout1_nondiscrete` | 1 |
| 19.1 abs2门控 | `bash_sliding_gateabs2_layout1_nondiscrete` | 9 |
| 23.1 难度分组信心 | `bash_sliding_confidence_by_difficulty_layout1_nondiscrete` | 1 |
| 38.1 点线交叉 | `bash_dot_line_cross_train80v3_nondiscrete` | 默认12，可筛选 |
| 40.1 三阶段PFI | `bash_confidence_pfi_stages_stage1_nondiscrete` | 1 |

生成器拒绝覆盖已有任务目录；新批次修改run_tag。生成的Python和依赖是生成时的副本，更新原代码后，旧副本与排队任务不会自动更新。先同步完整依赖，再重新生成符合本轮定义的任务。

### 六类跨锁时生成器

5.1、9.1、13.1、17.1、21.1、25.1默认run_tag为crosslocks1，每被试每功能生成一个任务。目录为 `bash_cross_task_generalization_<功能>_crosslocks1_nondiscrete`，功能依次为all、session_compare、confidence_conditioned、confidence_distance、gateabs2、confidence_by_difficulty。

这些生成器当前由temporal_jobs写出普通SSH shell和 `run_all_ssh.sh`，没有SBATCH资源指令，不能等同于上述Slurm生成器。示例：

```bash
cd /home/ChenQi_13/xiangmu/scripts/py/3.decoding_nondiscrete
/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python 5.1.generate_jobs_generalization_all.py
cd /home/ChenQi_13/xiangmu/scripts/py/bash_cross_task_generalization_all_crosslocks1_nondiscrete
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
python 5.0.single_subject_generalization_all.py --subject sub18 --families standard
python 6.0.group_generalization_all_cluster.py --families standard
python 13.0.single_subject_generalization_confidence_conditioned.py --subject sub18
python 14.0.group_generalization_confidence_conditioned_cluster.py
```

精确条件可用相关入口的 `--list-conditions` 查询。新单被试schema为functional-cross-lock-generalization-v1，组schema为functional-cross-lock-group-v1；双时间轴、条件、模型、CV索引、trial/预处理指纹、收敛记录和状态均存档。合法单类/不足试次为skipped，全部合法skipped可为not_estimable；缺文件、损坏或配置矛盾仍是错误。

当前结果位于 `results/cross_task_generalization_nondiscrete/<sub>/<family>/`；组结果为 `results/group_cross_task_generalization_nondiscrete/<family>/cross_lock/<condition>/`。图片在figures对应目录，文件名含s1_to_r1等方向。历史同锁时standard根层文件不能改名充当新跨锁时结果。

<a id="category-comparison"></a>
## sliding两类别合图

组sliding的原版、两类别和`.1`图统一平铺到 `figures/group_sliding_category_comparison/`；数值目录不变。完整批量入口见[Python总览](../README.md#sliding-all-replot)。

以下 `.1` 与原组水平 `.0` 对应，任选一个类别目录运行一次，同时读取discrete与nondiscrete。原 `.0` 继续分别输出本类别结果。

| 原组 | 合图入口 | profile及面板 |
| --- | --- | --- |
| 4.0 | [4.1.group_sliding_all_category_comparison.py](4.1.group_sliding_all_category_comparison.py) | all：standard九条件 |
| 8.0 | [8.1.group_sliding_session_compare_category_comparison.py](8.1.group_sliding_session_compare_category_comparison.py) | session：early、late、late−early三面板 |
| 12.0 | [12.1.group_sliding_confidence_conditioned_category_comparison.py](12.1.group_sliding_confidence_conditioned_category_comparison.py) | confidence：low、high、high−low三面板 |
| 16.0 | [16.1.group_sliding_confidence_distance_category_comparison.py](16.1.group_sliding_confidence_distance_category_comparison.py) | distance：四条连续距离R²回归 |
| 20.0 | [20.1.group_sliding_gateabs2_category_comparison.py](20.1.group_sliding_gateabs2_category_comparison.py) | gate：abs2>1九条件 |
| 24.0 | [24.1.group_sliding_confidence_by_difficulty_category_comparison.py](24.1.group_sliding_confidence_by_difficulty_category_comparison.py) | difficulty：R1/S2×all/easy/hard六条件 |
| 39.0 | [39.1.group_dot_line_cross_decoding_category_comparison.py](39.1.group_dot_line_cross_decoding_category_comparison.py) | dotline：S1/S2×acc1/acc2/w1×双方向，支持筛选 |


```bash
python 4.1.group_sliding_all_category_comparison.py --load-data s1 --decode-type w1
python 8.1.group_sliding_session_compare_category_comparison.py --list-conditions
python 39.1.group_dot_line_cross_decoding_category_comparison.py --load-data s1 s2 --decode-type w1
```

入口顶部load_data、decode_type、direction可以为None/字符串/列表；还支持 `--condition`、`--n-permutations`、`--seed`、`--alpha` 和输入输出根目录覆盖。39默认支持12条条件；只算过w1时应显式筛选w1，不能把acc条件无文件解释为不能解码。

- discrete画蓝色实线、被试间SEM，黄色为其组内显著段；nondiscrete画橙色虚线，红色为其组内显著段。
- 最上方黑条为两类别的双侧组间显著簇。正t/差值表示discrete较高，黑条本身不编码方向。
- 每人先平均重复/CV，两类别人数可不同；有相同被试ID时拒绝独立组设计。early/late、low/high先在被试内配对求差，再比较类别。
- 组内AUC对0.5、R²对0使用单尾时间簇检验；late−early使用双尾；high−low保留12.0的配对t/BH-FDR。12.1的low/high面板另做对0.5单尾簇。全零差值时间点不进入原FDR家族，t/p记0/1，保留有效家族大小。
- 新增组间检验为 `mne.stats.permutation_cluster_test`：有符号独立样本等方差t、显式双侧阈值、连续时间邻接，默认5000次、seed12345、alpha=.05。组别置换要求零假设下可交换。

校正限于单条件/单面板全时间轴；簇条表示簇成员，不是逐时间点独立p值或精确效应起止。FDR条按其校正后时间点解释。一类显著、另一类不显著不能替代组间检验。各原.0的纳入、排除、session规则及元数据检查继续使用，缺失来源不通过插值或补写字段处理。

统一输出为 `results/group_sliding_category_comparison/<profile>/<condition>/`：comparison.npz、timepoint_statistics.csv、clusters.csv、subjects.csv、sources.json、status.json；每profile另有summary.csv。图片平铺到 `figures/group_sliding_category_comparison/`，文件名含profile、condition及原category_comparison名称，PNG/PDF同名。失败条件会移除其本次输出、写error并继续其它条件，存在错误时总退出码非零。

组图纵轴显示 `ROC AUC`，R²等其它指标保留；S1/S2横轴为Time to stimulus，R1为Time to response。无网格、无上/右边框，图例位于数据区外侧，保持best选位。规则100 Hz时间轴若止于0.29 s，可把显示范围补到0.30刻度：距离最多一采样间隔且不超过跨度2%，真实数据坐标不变。AUC通常固定0.45–0.65，R²和差值轴自动；显示裁剪不改统计数值。

<a id="channel-attribution"></a>
## Haufe pattern与通道分析

31.0有两种模式，输入含义不同。

**普通pattern地形图**现只接受3.0重新计算的 `centered-haufe-fixed-logreg-v2` 标准patterns。高信心为 `abs1 >= 个体w1`、编码1，低信心为 `<`、编码0。每时点使用当前标准AUC配置的固定C、L1/liblinear/balanced模型全数据拟合；原始单位filter为标准化系数/scaler.scale_，pattern为中心化sample_Cov(X)@filter，不加回跨trial均值。它是全数据描述性模式，不是CV各fold平均或高减低ERP差值，也不是通道独立重要性。旧L2/均值加回版本不能只翻号或改metadata继续使用，需要补算。

单被试patterns必须引用同目录原scores文件的准确SHA，并核对身份、预处理、时间、trial数、session、CV说明、个人w1阈值；如有保存的trial key及decoding_label，还逐试次核对顺序和same/complement关系。旧低信心为1的AUC允许明确的二分类互补引用，保留原fit标签，绝不改写旧score。旧score没有模型参数或trial keys时，输出明确记录历史来源限制，不声称独立复现了原CV。未来新AUC会另存decoding_model_json。正式w1禁止按首被试相关性sign-align；红蓝只表示与高信心正类判别信号的正向/反向关联。

默认R1/acc1/sliding；未给时间边界时，读取同类别4.0的成功summary、簇CSV及组NPZ，只绘制p<alpha的簇，严格匹配完整被试队列和时间轴。无显著簇正常跳过，不重新做显著性检验；每10 ms绘图。AUC曲线和泛化矩阵本身不提供电极patterns。

```bash
python 3.0.single_subject_sliding_all.py --subject sub18 --analysis selected_patterns_only --load-data s1 --decode-type w1
python 31.0.group_pattern_topomaps.py --load-data s1 --decode-type w1
```

缺patterns可用selected_patterns_only补算；单类标签会记录跳过。手动时间窗须同时提供 `--tmin`、`--tmax`，单位秒、起点≤终点。`--input-root`自定义时须提供匹配的 `--group-root` 或手动双边界；legacy-discovery需手动时间。显式figure-dir/result-dir按给定目录保存，不再附加默认子目录。

当前w1批量补算和组图重绘只使用[Python总览](../README.md#centered-w1-patterns)的discrete流程 `submit_centered_w1_patterns.py`，不再提交nondiscrete。历史双类别ZIP、旧nondiscrete冻结计划和本节其余旧路径不能作为当前启动依据；不要解压旧包覆盖新版源码。

**`--channel-analysis`**仅用于3.0→4.0 standard九条件：重新读取对齐EEG，输出同AUC模型的有符号pattern、平均绝对pattern、原始/标准化filters和留出集通道扰动ΔROC AUC。固定C、L1/liblinear/balanced模型与原standard score一致；每时点pattern/权重用全试次拟合，性能依赖仅在外层留出试次评分，默认每通道20次扰动。

```bash
python 31.0.group_pattern_topomaps.py --channel-analysis --stage subject --subject sub18 --load-data s1 --decode-type w1
python 31.0.group_pattern_topomaps.py --channel-analysis --stage group --load-data s1 --decode-type w1
python 31.0.group_pattern_topomaps.py --channel-analysis --stage all --load-data s1 --decode-type w1
```

stage subject只计算指定被试，且使旧组状态stale；stage group在完整队列都完成后汇总；stage all先完成队列再汇总。`--all-conditions`用于此31.0模式的九条件。无显著簇为合法跳过。

原始单位权重为标准化系数/scaler.scale_，pattern为中心化sample_Cov(X)@原始单位权重，不加回均值、不归一化成百分比。正号对应输出正类。旧pattern路径使用过不同L2模型和均值转换，不能据此要求新pattern与旧图相同。

以下baseline逐折复现要求仅属于 `--channel-analysis` 模式；普通v2 patterns不重新计算AUC。该模式必须逐折×逐时间复现原scores_raw的baseline AUC，并匹配4.0该被试的整条曲线；模型、标签、trial、预处理或时间不一致会停止，不放宽容差。保留的旧low-positive w1 score按真实旧标签复现原CV/模型，通过后仅将patterns、filters、standardized_filters、intercepts乘−1，形成高信心正向表示。baseline/permuted/ΔAUC不变，fit/output标签、哈希、正类和signed_output_multiplier分别保存；未知或矛盾来源拒绝纳入，不做任意被试间sign-align。

先平均每人的扰动、CV和簇内全部时间，再跨被试汇总均值/SEM；重复不是独立被试。组阶段要求原4.0完整队列、当前指纹和成功状态，不能把单被试完成当作组完成。结果位于 `results/decoding_channel_attribution_nondiscrete/<condition>/<sub>/` 和 `<condition>/group/`；图片为figures同名路径的channel_maps与channel_ranking，含四面板、排名和收敛警告。普通pattern输出则为 `decoding_pattern_topomaps_nondiscrete/<condition>/<pattern>_<tmin>_<tmax>s/`。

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

输出根为 `results/idi_c_nondiscrete`：单人 `subXX_idi_c_bins_nondiscrete.npz`及bin_summary/matched_trials/run_status；组为group_joint_bins_R2_score或group_joint_bins_explained_variance_score。保存25格valid mask、真实试次数、抽样索引、原试次key、ERP/c重复值与均值、目标/预测、两层被试划分和排除审计；组sliding图片平铺到 `figures/group_sliding_category_comparison/`。

当前没有此流程的置换显著性检验；正指标、峰值及峰值散点不构成显著性证据。两类别分别建模，不能用“一类显著另一类不显著”推断类别差异。行为表人数/格数也不能替代匹配EEG后的最终计数。

<a id="matrix-comparison"></a>
## 完整泛化矩阵的组间比较

36.0读取两类6.0 standard正式结果及各被试CV平均矩阵，对S1→R1、S1→S2、R1→S2的完整w1矩阵比较类别，不按旧显著簇预选时间。任一类别目录运行一次即可：

```bash
python 36.0.group_s1_w1_to_s2_window_cluster.py
```

默认10,000次置换、seed12345、二维四邻接、有符号独立样本等方差t和显式双尾阈值。先在每方向完整网格内簇校正，再将p值乘3控制三个预设方向。正t/差值为discrete较高；人数不强行配平，不能把CV当被试，有重复被试ID时拒绝独立设计。所有方向输入都有效才可作为完整成功。

结果为 `results/group_cross_task_generalization_discrete_vs_nondiscrete/standard/w1_full_matrix_cluster/`，图片为figures对应目录：双组AUC与差值三联图，保存逐被试矩阵、均值/SEM、t、簇及校正前后p/H0、源文件SHA256。AUC色阶0.45–0.65，差值以0为中心。显著性属于簇，不是每格独立p值或精确时间边界。旧36.0固定窗分析已不属于这个入口，不能混作当前结果。

<a id="window-pfi"></a>
## 窗口平均EEG的PFI

37.0每折对S1 `[0,.15)` s的15个时间点分别拟合源模型；测试X为相同留出试次S2 `[.2,.3)` s的EEG时间均值，y仍为任务一w1信心标签。逐源模型调用 `sklearn.inspection.permutation_importance(scoring='roc_auc')`；这不是读取旧pattern或显著簇图，也不是40.0的逐目标时间格PFI。

沿用100次80/20外层划分、固定C=1、L1/balanced、seed12345、20次扰动。需要重新读EEG拟合；Scaler只拟合S1训练试次。保存15个模型的baseline、通道ΔAUC、逐折索引/权重/来源，组均值及SEM以被试为单位，不自动产生组p值。

```bash
python 37.0.plot_channel_pattern_and_importance.py --stage subject --subject sub18
python 37.0.plot_channel_pattern_and_importance.py --stage group
```

默认stage all；支持 `--subjects` 显式完整队列、`--n-splits`、`--n-repeats`、`--n-jobs`、`--overwrite`和路径覆盖。组阶段须等待全部被试完成并使用一致参数。单人专用结果在cross_task_generalization_nondiscrete/<sub>/standard下；组结果/图在group_cross_task_generalization_nondiscrete/standard/s1_to_s2_w1_permutation_importance。schema为cross-lock-window-permutation-importance-v1，旧sensor_time_maps或昨日 `--all-conditions`流程不作为缓存。

<a id="dot-line"></a>
## 点线双向交叉解码

38.0/38.1/39.0分别做单被试、任务生成及组汇总；39.1比较类别。任务一和任务二各自处理点→线/线→点，默认S1/S2×acc1/acc2/w1×两个方向共12条，R1可显式选取。

每次从源域按标签分层无放回抽取floor(0.8×源域试次数)，拟合Scaler和固定C=1、L1/liblinear/balanced分类器；剩余约20%源域不使用，不做validation、不选参、不计算源域验证AUC。使用相反任务全部有效试次评分，默认重复100次、seed12345。保留参数test_size=.2表示源域不使用比例。目标/通道/行为/marker/session逐项核对；点线随session交替，因此跨任务结果同时可能包含session影响。

```bash
python 38.0.single_subject_dot_line_cross_decoding.py --subject sub18 --load-data s1 --decode-type w1 --direction dot_to_line
python 38.1.generate_jobs_dot_line_cross_decoding.py
python 39.0.group_dot_line_cross_decoding_cluster.py --load-data s1 s2 --decode-type w1
```

需要只生成w1时，将38.1顶部decode_type改为 `('w1',)`，load_data为 `('s1','s2')`。生成目录默认bash_dot_line_cross_train80v3_nondiscrete，每任务一份带类别/锁时/目标/方向的Python与proc shell，可用sbatch，也有run_all_ssh.sh。

组分析先平均每人的重复测试AUC，再以被试对0.5做单尾时间簇置换，默认5000次、alpha=.05、至少3人；校正限各条件全时间轴。输出为 `results/decoding_dot_line_cross_nondiscrete/<sub>/` 和 `results/group_dot_line_cross_nondiscrete/<condition>/`，组sliding图片平铺到 `figures/group_sliding_category_comparison/`。NPZ必须schema_version=3、匹配category、sampling_scheme=stratified_source_subsample、默认train_fraction=.8，保存train_indices/unused_indices/test_indices及trial审计。旧schema 2、缺类别或来源/状态不一致的文件不能靠改名纳入。


<a id="dot-line-within"></a>
## 四条件各自内部的信心解码

42/43系列分别计算S1点、S1线、S2点、S2线。标签为 `abs1 >= subject_w1`，S2也沿用abs1及原来的被试w1阈值；0为低信心，1为高信心。按对应S1/S2事件码11/12与21/22识别点/线，核对被试、session、trial_key和行为对齐。

每个条件先筛选该被试该阶段该类型的全部有效试次，再用StratifiedShuffleSplit分层划分80%训练、20%测试，重复100次、seed12345。Scaler仅拟合训练集；固定C=1、L1/liblinear、balanced、max_iter3000，无额外validation或选参。每次只在同一条件的留出20%评分。划分单位为试次，训练和测试可包含同一session的不同试次。标签单一或无法在两端保留两类时记录skipped。

42.1默认每人4个任务，每份定制Python固定真实项目根目录，配套一份 `#!/bin/bash -l` shell；复制当前settings/utils/baseline依赖。默认生成 `bash_dot_line_within_run1_nondiscrete`，同时保存subjects.json及精确jobs.txt；已存在生成目录会拒绝覆盖。

43.0先平均每人100次测试AUC，再以被试为单位对0.5做单尾时间簇置换（5000次、alpha=.05、至少3人）。43.1从一个类别目录运行一次，生成4张两类别合图，保留黄色/红色类别内标注及黑色类别差异标注；类别差异用独立组双尾簇检验。校正范围为每个条件的完整时间轴，不自动校正所有四条件。

```bash
python 42.1.generate_jobs_dot_line_within_decoding.py
python 43.0.group_dot_line_within_decoding_cluster.py
python 43.1.group_dot_line_within_decoding_category_comparison.py
```

单被试数值/审计文件保存在 `results/decoding_dot_line_within_nondiscrete/<sub>/`，组数值在 `results/group_dot_line_within_nondiscrete/<condition>/`，组图及合图均平铺到 `figures/group_sliding_category_comparison/`，文件名区分within条件与类别。结果schema为1，强制校验高信心规则、实际abs1标签、同域marker、逐次索引分区及配置，旧38/39的交叉解码结果不能改名纳入。新分析需重新计算单被试；旧跨域文件保留。重跑相同新条件覆盖同名新文件。

两类别批量生成、Slurm单被试数组和afterok组数组统一用 [submit_dot_line_within_slurm.sh](../submit_dot_line_within_slurm.sh)，用法见[Python总览](../README.md#dot-line-within-slurm)。仅日志目录新建时间戳路径，结果目录不加run_tag。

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

默认5000次、seed12345、正向alpha=.05，使用相同的组统计量形成相邻时间簇，以置换最大簇质量给出 `(1+超出次数)/(B+1)` 校正p。t分位点只作成簇规则，p来自目标标签条件置换。校正覆盖每个类别×锁时×方向的完整时间轴，不额外校正全部8个对比。单类session内部不能重排的标签原样保留，不跨session交换以制造额外可置换性。本分析不自动提供两类别差异检验；两类模型训练人数及训练池不同，不能把39.1直接用于这里。

推荐从项目scripts/py目录运行批量入口，它自动生成两类别任务并建立prepare→fold→group的afterok依赖；默认并发4，prepare/fold总内存32G，group16G。已有生成目录明确用 `--reuse`，该模式检查原队列和哈希，不自动改写旧任务。

```bash
bash /home/ChenQi_13/xiangmu/scripts/py/submit_dot_line_loso_slurm.sh
# 已经用44.1生成或已有本套LOSO目录时：
bash /home/ChenQi_13/xiangmu/scripts/py/submit_dot_line_loso_slurm.sh --reuse
```

本类别生成目录为 `bash_dot_line_loso_run1_nondiscrete`；输入缓存为 `results/decoding_dot_line_loso_inputs_nondiscrete/<s1或s2>_w1/`，留出折为 `results/decoding_dot_line_loso_nondiscrete/<sub>/`，组统计为 `results/group_dot_line_loso_nondiscrete/<condition>/`，组图平铺到 `figures/group_sliding_category_comparison/`。组文件包含group.npz、metadata.json、included/skipped/fold_audit.csv、clusters.csv、timepoint.csv；平铺图名含LOSO、类别及方向，PNG/PDF同名。与原38/39、42/43结果目录分开，旧分数不能代替新模型训练。具体提交及进度查询见[Python总览](../README.md#dot-line-loso-slurm)。

<a id="pfi-stages"></a>
## 三阶段通道PFI

40.0从EEG重新计算单被试，40.1生成定制Python/Slurm，41.0一次读取两类别并画三行三列地形图。

- S1训练 `[150,300)` ms，100 Hz下15个源模型。
- S2测试 `[0,100)`、`[100,200)`、`[200,300)` ms，每阶段10点；左闭右开，300 ms不纳入。
- 标签为同一试次任务一w1高/低信心。外层80/20试次划分，S1训练与S2测试不能包含同一原trial。
- 固定C=1、L1/liblinear/balanced、max_iter=3000，默认100次划分、20次扰动、seed12345、n_jobs=4。
- 在每个S1×S2时间格调用sklearn permutation_importance，再平均ΔROC AUC到阶段；没有先平均EEG。每折15×30=450次调用，比37.0更耗时。

ΔROC AUC=原始留出AUC−通道打乱后的AUC，保留负值。保存CV索引、输入/标签指纹、原trial、配置及种子；旧AUC或Haufe pattern不能代替fitted estimator。已有文件默认拒绝覆盖，确需补算使用40.0的 `--overwrite`并保持参数一致，之后更新41.0；单被试保存与组报告通过文件锁协调。

```bash
python 40.1.generate_jobs_confidence_pfi_stages.py
cd /home/ChenQi_13/xiangmu/scripts/py/bash_confidence_pfi_stages_stage1_nondiscrete
for job in proc_sub*.sh; do [ -f "$job" ] || continue; sbatch "$job"; done
```

两类别单被试均完成后，在任一类别代码目录运行一次 `python 41.0.group_confidence_pfi_stage_topomaps.py`。默认从两个bash_confidence_pfi_stages_stage1_<类别>/subjects.json读取所选队列和参数；换run_tag需用 `--discrete-cohort`、`--nondiscrete-cohort`指定匹配清单。缺失、失败、不匹配输入会报错，合法单类/不足分层者保存可审计skipped，组统计每类至少3名有效独立被试。

组统计先得到每人3阶段×通道平均PFI。41.0计算三项contrast：discrete和nondiscrete各自用mne.stats.permutation_cluster_1samp_test检验PFI>0（单尾t、被试符号翻转），右列继续用mne.stats.permutation_cluster_test比较两组（有符号独立样本等方差t、双尾）。默认10,000次、seed12345、alpha=.05；每一项各自对电极邻接×相邻三个阶段共同做簇校正，不额外校正三个contrast。独立两组不能共享被试ID；组别置换以零假设下可交换为前提，单样本符号翻转要求零假设下被试效应对称。

图行对应S2三阶段，列为discrete均值、nondiscrete均值、discrete−nondiscrete。前两列共享色阶，差值独立且以0为中心。左、中列白圈分别表示本类别PFI>0的显著簇成员，右列白圈表示组间差异的显著簇成员；不是逐电极独立显著或脑源定位。无显著簇的列正常输出不带白圈的图。PFI>0与baseline AUC>0.5是不同检验。S1范围参考已看过的泛化结果，因此属于探索性分析。

标题 `ROC AUC=mean±SD`来自baseline_auc：先每人平均CV、15个S1源时间和该阶段10个S2时间，再跨被试算均值及样本SD（ddof=1）。它不是通道PFI的均值/误差；第三列不标配对AUC的SD。三条水平colorbar等长，各有负端点/0/正端点短刻度，单位ΔROC AUC。

单被试位于 `results/confidence_pfi_three_stage_nondiscrete/<sub>/<sub>_s1_to_s2_w1_pfi_stages_nondiscrete.npz`。联合结果位于 `results/group_confidence_pfi_three_stage_discrete_vs_nondiscrete/`，含comparison.npz、subjects.csv、sensor_stage_statistics.csv、clusters.csv、within_clusters.csv、stage_roc_auc_summary.csv、subject_stage_roc_auc.csv、status.json；图为figures同名目录下confidence_pfi_stage_comparison.png/pdf。组结果保留schema v1以兼容已有40.0及生成任务的stale失效协议，用statistics_schema记录三项contrast统计版本；comparison保留原组间字段，新增discrete_within_*和nondiscrete_within_*统计、p值及mask。clusters.csv仍只记录组间簇，within_clusters.csv分别记录两个类别的单尾簇；逐通道CSV保留原列并增加对应within列。已有单被试PFI可直接重跑41.0加入这些检验，不必重算40.0。41独立运行；当前完整sliding重绘见[Python总览](../README.md#sliding-all-replot)，不包含PFI地形图。

<a id="outputs"></a>
## 输出、状态与兼容

以下路径相对项目results/；figures下通常有对应同名目录。被试或条件子目录及文件名由各入口保留。

| 分析 | 单被试/输入根 | 组结果根 |
| --- | --- | --- |
| standard sliding | decoding_idsess_nondiscrete | group_sliding_permutation_cluster_nondiscrete |
| early/late sliding | decoding_session_compare_nondiscrete | group_session_compare_nondiscrete |
| 信心内正确率 | confidence_conditioned_auc_nondiscrete | group_confidence_conditioned_auc_ttest_nondiscrete |
| 连续距离sliding | decoding_confidence_distance_sliding_nondiscrete | group_sliding_confidence_distance_cluster_nondiscrete |
| abs2门控 | decoding_idsess_abs2_gt1_nondiscrete | group_sliding_gateabs2_permutation_cluster_nondiscrete |
| 难度分组信心 | decoding_confidence_by_difficulty_nondiscrete | group_sliding_confidence_by_difficulty_cluster_nondiscrete |
| 六类跨锁时 | cross_task_generalization_nondiscrete/<sub>/<family> | group_cross_task_generalization_nondiscrete/<family>/cross_lock |
| 27/29历史跨锁时 | cross_task_generalization_nondiscrete/<sub>及early/late | group_cross_task_generalization_nondiscrete/cross_lock_all或cross_lock_session_compare |
| 普通pattern | decoding_idsess_nondiscrete的patterns输入 | decoding_pattern_topomaps_nondiscrete |
| 通道分析 | decoding_channel_attribution_nondiscrete/<condition>/<sub> | 同条件/group |
| ERP→c | idi_c_nondiscrete/<sub> | idi_c_nondiscrete/group_joint_bins_<metric> |
| 点线交叉 | decoding_dot_line_cross_nondiscrete/<sub> | group_dot_line_cross_nondiscrete/<condition> |
| 三阶段PFI | confidence_pfi_three_stage_nondiscrete/<sub> | group_confidence_pfi_three_stage_discrete_vs_nondiscrete |

普通standard文件例如 `subXX_s1_w1_sliding_scores_nondiscrete.npz`，主要保存scores_raw、scores_mean、times及模型/预处理/标签元数据；patterns使用专门patterns.npz。组图的n是该条件有效纳入人数，不必等于clean目录总人数；优先看included_subjects、skipped_subjects、rejected_subjects或subjects.csv及summary中的原因。没有两类标签不能估计ROC AUC，不能用伪造0.5填补。

旧信心正类为abs1<w1时，纯ROC AUC在训练/测试正类同时互补的二分类下可保留其估计含义；这不保证重新分层抽样后的重算逐位相同。高/低条件筛选、high−low差值、有符号patterns/filters/probability必须核对方向。当前通道模式有显式旧fit→新output改向审计；27/29→28/30的旧纯AUC兼容只在验证读取时明确启用，未知规则、阈值/元数据矛盾、单类分区仍拒绝。不改写源score冒充新拟合。

状态通常含pending/done/skipped/error或not_estimable；具体以入口schema为准。只认本轮成功状态、完整队列、来源指纹及所选配置；旧输出文件存在、脚本出队或单个被试done都不能替代组报告成功。重算源数据或更改模型/标签/排除集合后，需更新受影响的组结果。

历史temporal_generalization等根目录不自动搬动。新跨锁时与旧同锁时、旧点线schema不能混读；历史结果可保留追溯，但不能只改文件名或移动目录来伪装新科学定义。验证记录使用过合成数组/FIF与本地已有输出；真实研究数据是否完成，以服务器本轮任务日志和结果状态为准。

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
| sliding_category_comparison.py | 七个.1共用的双类别私有加载、统计、合图及状态 |
| group_plot_style.py | 每次绘图最后统一轴标签、紧凑端点、seaborn去网格/边框和外侧图例 |
| channel_attribution.py / channel_attribution_cli.py / channel_attribution_group.py | 31通道模式的拟合/扰动、来源与阶段管理、组汇总/地形图 |

公共模块由编号入口导入，不单独运行，也不靠删除看似重复的helper精简功能。两类别目录要分别同步对应副本，避免只同步入口导致调用旧依赖。后续功能及参数更新直接维护本README对应章节，不再另建功能README。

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
cd /home/ChenQi_13/xiangmu/scripts/py/3.decoding_nondiscrete
/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python 46.1.generate_jobs_behavior_defined_difficulty.py
bash /home/ChenQi_13/xiangmu/scripts/py/bash_behavior_difficulty_behavior1_nondiscrete/submit_all.sh
```

46.1顶部可编辑subjects、load_data、decode_type、definition、n_jobs、run_tag和max_concurrent。需要在服务器生成，生成文件含本机绝对路径；默认并发4、4CPU/16G/100h。生成目录非空时拒绝覆盖，换run_tag。每个任务的一份.py和一份.sh运行两种难易子集；另生成submit_array.sh、group.sh和submit_all.sh，submit_all通过afterok接组分析。没有自动提交。保留#!/bin/bash -l与绝对Conda路径。

生成目录复制冻结definition.json、源码依赖和manifest.json。手动组分析也应传 `--definition /任务目录/definition.json --cohort /任务目录/manifest.json`，还可用--load-data/--decode-type/--n-permutations限制运行范围。每类别运行一遍即可得到本类别难易叠图；它不调用独立组检验比较hard与easy，统计采用同一被试的hard−easy差值。

独立输出：`results/decoding_behavior_difficulty_nondiscrete/<规则hash前12位>/<sub>/`保存每个锁时/目标的NPZ；group结果和figures分别在 `group_behavior_difficulty_nondiscrete/<规则hash前12位>/<锁时_目标_behavior_difficulty>/`。组目录有subjects.csv、clusters.csv、group.npz和status.json，上层有summary.csv；不同定义hash自动分开，不覆盖原难易结果。

组统计只使用两组均可估计的共同被试。hard/easy各对0.5作单侧时间簇检验，hard−easy作双侧配对时间簇检验，默认5000置换；校正分别针对每个条件、每条检验的时间轴，不是所有锁时/目标联合校正。图为被试均值±SEM：hard蓝实线、easy橙虚线；各自显著段黄/红，配对差异顶部黑线。沿公共样式显示ROC AUC及stimulus/response横轴、去网格/上右边框、紧凑刻度和轴外best图例，图例不显示n。

这是同批行为选择出的探索性划分。解码结果尚需在真实EEG上运行；不能把本地合成测试当成真实研究结果，也不能把难易AUC差直接归因于难度而忽略试次数差异。

两类别统一提交入口为上级目录的 `submit_behavior_difficulty_slurm.sh`。服务器运行 `bash /home/ChenQi_13/xiangmu/scripts/py/submit_behavior_difficulty_slurm.sh`：重新计算行为定义，调用两套46.1生成S1/R1/S2×acc1/acc2/w1任务；每类默认并发4（环境变量BEHAVIOR_DIFFICULTY_PARALLEL可改）。各数组成功后通过afterok运行冻结47.0，另用afterany提交逐被试汇总，单被试失败也能留下诊断。

每个任务目录的 `subject_status.csv` 记录全部目标状态，`w1_status.csv` 及 `w1_unpaired_subjects.txt` 列出每被试每锁时的hard/easy状态、各类试次数与跳过原因。completed含正常的单类skipped，不等于两侧均能计算AUC。w1全部被试均无法配对比较，但可估计侧仍保存；缺失/异常另外标记。用 `/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python /home/ChenQi_13/xiangmu/scripts/py/check_behavior_difficulty.py` 查看最新提交、完成数、组条件状态和报告位置。运行记录位于 `scripts/py/latest_behavior_difficulty_run.txt` 指向的目录，不依赖被关闭的Slurm accounting。
