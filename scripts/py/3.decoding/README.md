# 原始 EEG 解码目录

本目录保留原始编号及不带类别后缀的分析，供历史结果复核、既有任务补跑和方法对照使用。当前 discrete / nondiscrete 工作流分别见 [discrete README](../3.decoding_discrete/README.md)、[nondiscrete README](../3.decoding_nondiscrete/README.md)；统一环境、服务器提交及绘图维护见 [Python总览](../README.md)。使用说明统一在本文件，不按每次改动另建入口。

**本目录与分类目录编号不同。** 例如这里的21.0是ERP/行为c，而分类目录21.0是abs2筛选后的泛化；这里的24/25是早期点线解码，分类目录由38/39接替。不能仅凭编号或输出形状混用文件。

## 分析入口与对应关系

| 本目录文件 | 主要分析 | 当前分类目录对应 |
| --- | --- | --- |
| `3.0.server_single_subject_decoding_all.py` | 默认指定锁时/目标的sliding与Haufe patterns；另有多条件、难度和R1→S2泛化分支 | sliding `3.0→4.0`；跨锁时 `27.0→28.0` |
| `4.0.group_generalization_permutation_cluster.py` | 汇总3.0跨阶段矩阵，按正确性、信心、正确试次内信心分别做组cluster检验 | `28.0` |
| `4.1.generalization_diag_stats.py` | 历史泛化矩阵对角线均值与0.5的t检验，默认读取旧 `results/decoding` | `35.0` |
| `5.0.group_sliding_permutation_cluster.py` | 普通sliding组cluster；默认S1/R1/S2×acc1/acc2/w1九个组合 | `4.0` |
| `6.0.server_single_subject_generalization_session_compare.py` | 分别在early和late内做R1→S2泛化，保留原配对外层划分 | `29.0` |
| `7.0.group_generalization_session_separate_permutation_cluster.py` | early、late分别相对0.5检验，不直接检验late−early | `30.0` |
| `8.0.server_single_subject_decoding_session_compare.py` | early/late中选定锁时和acc1/acc2/w1的sliding | `7.0` |
| `9.0.group_session_compare_permutation_cluster.py` | early/late配对差异及各阶段相对chance的sliding检验 | `8.0` |
| `10.0.single_subject_confidence_conditioned_auc.py` | 先分高/低信心，再在各组内用R1/S2解码acc1 | `11.0`；分类新版扩展了锁时和正确性目标 |
| `11.0.group_confidence_conditioned_auc_paired_ttest.py` | 高/低信心条件内的正确率AUC配对t检验，显示未校正和FDR结果 | `12.0` |
| `12.0.group_pattern_topomaps.py` | 指定窗口的组平均Haufe patterns地形图，不自带显著性检验 | `31.0` |
| `17.0.server_single_subject_sliding_confidence_distance.py` | Ridge连续回归：R1预测abs1−w1、s1−w1；S2预测abs2−w1、s2−w1 | `15.0` |
| `18.0.group_sliding_confidence_distance_cluster.py` | 上述四种R²曲线相对0的组cluster检验 | `16.0` |
| `19.0.decoding_sliding_gateabs2.py` | 先筛 `abs2 > 1`，再做指定锁时/目标的sliding分类 | `19.0` |
| `20.0.group_sliding_gateabs2_permutation_cluster.py` | 专门汇总19.0筛选后的结果，默认九个组合 | `20.0` |
| `21.0.server_single_subject_idi_c.py` | 从abs1≤1且abs2≤1的trial中重复抽样，得到每被试一个R1 ERP和行为c | `32.0` |
| `22.0.group_idi_c_regression_R2_score.py` | 以被试为样本、外层留一被试和内层调参的Ridge，评分R² | `33.0` |
| `23.0.group_idi_c_regression_explained_variance_score.py` | 相同留出预测流程，最终评分explained variance | `34.0` |
| `24.0.single_subject_dot_line_cross_decoding.py` | 原始点→线、线→点sliding：源域80%训练/20%验证，全部目标域测试 | `38.0`，当前分类版本配置另见其README |
| `25.0.group_dot_line_cross_decoding_cluster.py` | 按独立被试汇总24.0的跨域测试AUC并做时间cluster检验 | `39.0` |

`淘汰/` 中的1.0、1.1、1.2、2.0、3.1是历史版本。本目录顶层没有可直接调用的3.1生成器；新分类任务使用分类目录中的实际生成器。`group_analysis.py`为RNN随机种子汇总，与人类EEG组统计不同。

## 输入、锁时和标签

输入通常为 `data/clean_EEG/subXX/clean_epochs_*_ICA_*.fif`，行为为 `data/behavior_for_behavior/data_wide_wmPred.txt`，阈值来自 `fit_par.txt` 中该被试 `model=sub2` 的 `w1`。结果根路径取本目录的 `common_settings.py`；使用配套 `utils.py` 和 `eeg_baseline.py`。

| 名称 | 含义 |
| --- | --- |
| `s1` / `r1` / `s2` | 任务一刺激 / 任务一反应 / 任务二刺激锁时 |
| `acc1` / `acc2` | 任务一 / 任务二正确性二分类；标签与锁时分别选择 |
| `w1` | 高低信心标签，不是回归阈值数值：高=1 iff `abs1 >= sub2.w1`，低=0 iff `abs1 < sub2.w1`，等号归高 |
| `early` / `late` | session1–2 / session3–4 |
| `sliding` / `generalization` | 逐时间分数曲线 / 训练时间×测试时间矩阵 |

S2锁时下的标准w1仍代表由任务一abs1定义的信心，不能改成abs2而仍称同一分析。连续距离回归、正确性解码和信心条件分组也不是同一个目标。

新版读取采用共同S1 `[-1.2,0]` 基线metadata，再裁剪和降采样；一般R1为 `[-0.5,0.3]`、S2为 `[-0.42,0.3]` 秒，具体入口以配置为准。21.0保留其无基线设置，不能套用普通分类的基线定义。缺少新版FIF元数据不能只补字符串后继续运行，详见 [共同基线协议](../eeg_common_baseline_v2/README.md)。

## 单被试与普通sliding

可以修改3.0顶部的 `sub`、`load_data`、`decode_type`、`decode_method`、`n_jobs` 后直接运行，也可用CLI覆盖：

```bash
cd /home/ChenQi_13/xiangmu/scripts/py/3.decoding
python3 -u 3.0.server_single_subject_decoding_all.py --subject sub18 --load-data s1 --decode-type acc1 --analysis sliding --n-jobs 4
python3 5.0.group_sliding_permutation_cluster.py
```

默认sliding使用固定C的StandardScaler+LogisticRegression，保留分层外层划分，不在每个时间点嵌套调参；统计在组水平完成。3.0另支持 `all`、`sliding_all`、`confidence_by_difficulty`、`generalization`、`patterns_only`、`selected_patterns_only`，它们的条件范围不同。

标准单条件结果位于 `results/decoding_idsess/subXX/`，名称包含 `{sub}_{锁时}_{目标}_sliding_scores.npz`，patterns另存为对应 `_patterns.npz`。5.0默认遍历九个组合；组图与统计在 `figures/` / `results/group_sliding_permutation_cluster/`。旧多条件组合NPZ与新版单条件NPZ不能仅凭文件存在混为同一来源。

## Haufe patterns单独补跑

`selected_patterns_only`只对所选被试、锁时和标签拟合全数据Haufe patterns，不重新计算AUC，也不读取或改写既有scores、行为表、对齐记录和图片：

```bash
python3 -u 3.0.server_single_subject_decoding_all.py --subject sub79 --load-data s1 --decode-type acc1 --analysis selected_patterns_only
```

成功会写入/覆盖对应 `_patterns.npz`，打印 `[PATTERN]` 的通道×时间形状与 `[SAVE] selected patterns`。该修复读取MNE `LinearModel.model.classes_`，保留单通道维度、原逆变换和模型配置。

已确认的特殊情况：sub44、sub67的 **w1实际为单类别**时，所选patterns会正常跳过，不保存文件，也不打断批处理；其acc1/acc2或双类别w1照常处理。其他失败会返回非零退出码。批处理的 `DONE` 也可能包含这两名被试的合法跳过，不等于一定生成了patterns。

旧 `patterns_only` 为多条件补跑，不等同于所选模式。补跑应与原分析保持数据、标签、基线和配置一致；此入口本身不验证旧AUC来源。避免原任务与补跑同时写同一patterns文件。

## 跨阶段generalization

这里保留原来的预测目标：**R1上的acc1 → S2上的acc1**，以及两阶段同一任务一信心标签、acc1正确trial内的信心。不会因为测试EEG锁在S2就自动改为acc2。

- 3.0用全部R1试次拟合，直接测试全部对应S2试次。
- 6.0在early、late内保留配对外层划分，再汇总重复结果。
- 两者估计过程不同，不能因为都是二维AUC矩阵而混合组统计。7.0分别检验early、late，不替用户进行两阶段差异比较。

```bash
python3 3.0.server_single_subject_decoding_all.py --subject sub18 --analysis generalization --n-jobs 4
python3 4.0.group_generalization_permutation_cluster.py
python3 6.0.server_single_subject_generalization_session_compare.py --subject sub18 --session-set early --n-jobs 4
python3 6.0.server_single_subject_generalization_session_compare.py --subject sub18 --session-set late --n-jobs 4
python3 7.0.group_generalization_session_separate_permutation_cluster.py
```

逐session核对R1/S2试次编号、完整trial_key和通道顺序；行为有block/trial时核对顺序，没有时仍要求宽表保留原始session内行顺序。不能把seq当trial编号，打乱的行为表不能靠行数恢复。窗口不完整或对齐矛盾会报错。

3.0泛化输出在 `results/cross_task_generalization/`；6.0在 `results/cross_task_generalization_session_compare/subXX/{early,late}/`。4.0/7.0检查被试、时间轴、矩阵和分析元数据，保存纳入、跳过及metadata警告。旧NPZ只有现有字段通过校验后才可单独汇总，来源缺失继续标为未知，不自动认定为新版，也不与新版处理来源混用。

## 任务生成器与筛选分析

| 生成器 | 对应单被试任务 |
| --- | --- |
| `6.1.generate_jobs_generalization_session_compare.py` | 6.0：被试×early/late |
| `8.1.generate_jobs_decoding_session_compare.py` | 8.0：被试×锁时×目标×early/late |
| `10.1.generate_confidence_conditioned_auc.py` | 10.0：高/低信心条件内正确性 |
| `17.1.generate_sliding_confidence_distance.py` | 17.0：连续距离回归 |
| `19.1.generate_sliding_gateabs2_generate.py` | 19.0：被试×锁时×目标，先筛abs2>1 |
| `24.1.generate_jobs_dot_line_cross_decoding.py` | 24.0：被试×锁时×目标×点线方向 |

生成器顶部设置被试、分析选项、Conda绝对路径、CPU/内存和 `run_tag`；生成每任务一份定制Python和对应shell，并带配套模块，不自动执行分析或提交。已有任务目录拒绝覆盖；源码改变后换run_tag重新生成，旧副本不会自动更新。

例如19.0的完整生成、提交和组统计：

```bash
python3 19.1.generate_sliding_gateabs2_generate.py
cd ../bash_sliding_gateabs2_run1
sbatch proc_sub18_s1_acc1.sh
cd ../3.decoding
python3 20.0.group_sliding_gateabs2_permutation_cluster.py
```

20.0只读 `results/decoding_idsess_abs2_gt1/subXX/*_sliding_gateabs2_scores.npz`，输出到 `results/group_sliding_gateabs2_permutation_cluster/` 和对应figures目录；不与普通sliding混合。默认至少3人、5000次、单侧、alpha=.05，九个组合分别校正时间轴，没有跨全部组合联合校正。组输出包括NPZ、簇/逐时点统计、纳入/跳过/拒绝清单及总表。来源未知的旧结果会警告并记录，不回填当前版本。失败组合可能保留旧图，以本次summary状态为准。

## ERP/行为c与原始点线分析

21.0保留abs1≤1且abs2≤1的trial，默认每次无放回抽50个、重复100次。每次用同一trial索引计算R1 ERP与 `c=mean(acc2)-mean(acc1)`，再跨重复平均为每被试一个ERP和一个c；100次重抽样不是100个独立被试。

22.0/23.0使用相同的被试外层LeaveOneOut、内层KFold选Ridge alpha、仅训练集拟合Scaler的预测流程，最终分别计算R²和explained variance；也可用 `--predictions-npz` 读取已有留出预测。输入/结果根在 `results/idi_c/`，图在 `figures/idi_c/`。评分曲线和峰值散点是描述性结果，两脚本未做置换显著性检验。编号变化不改变原目标或已有数据文件。

24.0按S1/R1对应任务一marker、S2对应任务二marker区分点和线。原始版本每次以源域80%训练、20%验证，测试另一域全部trial；100次分层划分、固定参数，验证集只记录成绩，不调参也不挑重复。两方向分别分析，点线随session交替，跨域结果同时含session变化。原始默认S1/S2×acc1/acc2/w1×两方向共12组合；r1需额外选择。它与分类目录当前38/39配置不是完全相同的估计过程。

```bash
python3 24.0.single_subject_dot_line_cross_decoding.py --subject sub18 --load-data s1 --decode-type acc1 --direction dot_to_line
python3 25.0.group_dot_line_cross_decoding_cluster.py
```

24.0保存双域trial身份、训练/验证/测试索引、AUC与参数，在 `results/decoding_dot_line_cross/subXX/` 下生成NPZ、trial表和状态文件。单类别或试次不足写skipped并正常退出，对齐或输入错误报错。25.0先平均每被试重复划分的测试AUC，再相对0.5做组时间cluster；至少3人、5000次、单侧。输出在 `results/group_dot_line_cross/<condition>/` 及对应figures；同域验证曲线只作描述，校正不跨所有条件，簇成员不能解释为独立时间点显著性或精确起止。

## 结果复核与验证边界

高信心已统一为abs1≥w1。旧纯AUC、按高/低信心筛选的结果、有符号patterns具有不同的迁移要求；不要把旧低信心正类的来源伪装成新拟合。当前处理原则见 [Python总览](../README.md)。旧结果、当前源码与已生成任务副本各有版本，不会自动同步。

查看组summary、被试纳入/跳过/拒绝清单、metadata警告和每条件status；脚本末尾的DONE不足以证明所有条件成功。新单被试同名输出可能覆盖旧结果，复核时应明确来源而不是只看文件存在。

本目录有针对patterns、泛化读取、组图、点线分析等的合成数据测试；历史全量测试仍可能因引用已移到 `淘汰/` 的1.0/1.2/3.1路径失败。因此不把某次专项通过数表述为整个原目录全部通过，也不把历史测试当成真实EEG或服务器任务完成证据。

## 组sliding图片位置

包括最早5/9/11/18/20/22/23/25的组图统一平铺到 `figures/group_sliding_category_comparison/`，文件名保留旧分析族和条件身份，与两类别及合图分开命名。组统计仍在原results目录；完整Slurm重绘与样式说明见[Python总览](../README.md#sliding-all-replot)。

## 标准patterns修正

3.0的标准selected patterns现使用高信心=1（abs1>=个体w1）、固定C的L1/balanced分类器及中心化Cov(X)@filter，去掉旧inverse_transform加回均值的步骤。selected_patterns_only只补算patterns并核对原score/behavior来源，不改写AUC。旧普通L2/均值加回图需重新生成，不能仅改颜色方向。当前分类31严格校验v2提取格式，完整服务器批次见[Python总览](../README.md#centered-w1-patterns)。历史12.0属于手动兼容绘图，正式分类分析使用31。
