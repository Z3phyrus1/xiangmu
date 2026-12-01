# 人类行为信心效应分析

本目录集中人类信心效应分析及旧阈值计数工具。数据整理见[Python总览](../README.md)，模型拟合见[R总览](../../R/README.md)。

## 脚本与方法

| 脚本 | 用途 |
| --- | --- |
| human_confidence_analysis.py | 按被试计算双决策相对控制条件的正确率增益，按绝对刺激强度分箱、统计和二维作图 |
| plot_abs1_bins.py | 按被试统计abs1的六个0–3分箱次数，绘制个体图和全部被试总览 |
| define_behavior_difficulty.py | 合并dual两任务，检验固定分箱中心的2nd>1st，并按最小显著正差选择难易阈值 |
| confidence_counter.py | 旧阈值读取与标签计数草稿，需人工核对字段、筛选及路径 |

主分析的信心效应为 `(T2−T1)dual=1 − (T2−T1)dual=0`，使用各条件正确率，不是EEG的abs1/w1高低标签。dual=0对应无carry-over状态，dual=1对应有状态；需要完整的被试内条件单元。按abs(s)合并等强度正负证据，分箱检验使用BH-FDR；二维图按abs(s1)×abs(s2)汇总，每格默认至少5名有效被试。

## 输入与运行

默认读取分号分隔的data/behavior_for_behavior/data_nu.txt，必需 `id,dual,decision,acc,s`。默认路径为D:/xiangmu，服务器应传实际路径。

```powershell
Set-Location D:\xiangmu
python scripts/py/4.behavior_analysis/human_confidence_analysis.py --data data/behavior_for_behavior/data_nu.txt --results-dir results/behavior_human_confidence --figures-dir figures/behavior_human_confidence
```

`--bin-width`默认0.5，未指定 `--bin-edges` 时按实际数据覆盖完整范围；可显式传递增非负边界。`--min-subjects-2d`默认5。解释结果时核对各条件完整配对和有效人数。

## abs1分箱检查

`plot_abs1_bins.py`独立读取行为宽表，统计所有被试、所有session的行，不按EEG保留试次、正确率、信心或hard/easy筛选。它不修改现有hard/easy定义。每行宽表对应一个配对试次，不按seq去重。

六箱依次为 `[0,0.5)`、`[0.5,1)`、`[1,1.5)`、`[1.5,2)`、`[2,2.5)`、`[2.5,3]`。最后一箱包含3，其余左闭右开；大于3、小于0和缺失/非有限/不可转数值分别记录，不塞入边缘箱。summary还单独记录恰等于1的数量，便于核对边界。

```powershell
Set-Location D:\xiangmu
python scripts/py/4.behavior_analysis/plot_abs1_bins.py
```

默认依次寻找 `data/behavior_for_behavior/data_wide_wmPred.txt`、`.csv`、`.txt.xlsx`、`.xlsx`，并打印实际来源；支持普通Excel及单列Excel中保存分号CSV的格式。可用 `--data` 指定文件、`--subjects 18 19` 只检查部分人。Excel需要openpyxl；CSV/TXT不需要。仅使用pandas、NumPy、matplotlib及相应Excel引擎，不导入解码模块。

图片写入 `figures/behavior_abs1_bins/`：每被试一张 `subXX_abs1_bin_counts.png` 和全部被试的 `all_subjects_abs1_bin_counts.png`，纵轴为次数、柱顶标计数，所有被试使用相同纵轴范围。`results/behavior_abs1_bins/abs1_bin_counts.csv`保存六箱长表，`abs1_subject_summary.csv`保存每人总行数、六箱合计和范围外/异常数；两表可核对试次数守恒。路径可用 `--figures-dir`、`--results-dir`覆盖，同名检查输出会更新。输入行为表保持只读。

## 由行为差异选择难易阈值

原 `figures/behavior_for_behavior/accuracy_pooled.pdf` 来自R的plot_accuracy.R；横轴s已用内部噪声标准化，σ是单位，不是被检验的噪声参数。原点的x坐标是箱内abs(s)均值。新 `define_behavior_difficulty.py` 使用固定箱中心0.25、0.75、1.25、1.75、2.25、2.75；它们是区间中心，不是样本中位数，y仍为被试正确率的组均值。

只取dual=1，先合并motion与orientation的trial，再分别按每人、decision、当前决策abs(s)的分箱计算正确率。每个箱使用同一批有两次决策均值的被试，做单侧配对t检验 `2nd > 1st`，六箱统一BH-FDR。误差线为该箱配对被试间的SEM，不是原R图的bootstrap误差，也不把trial当独立被试。沿R的右闭区间约定并显式包含0；分箱统计与上一节计数诊断的左闭区间约定分别记录。

从低到高取分箱组均值首次 `2nd−1st <= 0` 之前的箱，在校正后显著且差值为正的箱中选**正确率差最小**的中心为阈值（差完全相同时选较低中心）。不取最小σ，不使用probit曲线交点，也不把所有显著箱合并为hard。若没有符合条件的箱，状态为no_threshold，解码入口拒绝继续。

筛选规则严格为 **Task1 abs1 < 阈值：hard；abs1 >= 阈值：easy**，S1/R1/S2都按同一试次Task1划分。当前宽表/长表实际核对得到阈值0.75；代码按输入重新检验和选择，不硬编码这个结果。大于3的试次不参加这些行为分箱检验，但在EEG难易筛选时仍属于easy。

```powershell
& D:\Anaconda\python.exe D:\xiangmu\scripts\py\4.behavior_analysis\define_behavior_difficulty.py
```

默认自动寻找data_nu.txt、data_nu.txt.xlsx、data_nu.xlsx或.csv；可用 `--data` 指定。输出 `results/behavior_defined_difficulty/definition.json`、bin_tests.csv、paired_subject_accuracy.csv、subject_bin_counts.csv及difficulty_trial_counts.csv，新行为图在figures/behavior_defined_difficulty/accuracy_pooled_bin_centers.png/pdf。JSON冻结来源SHA256、选择依据和每人session/trial的abs1/acc1、abs2/acc2及Task1类型；后续EEG按原trial_id验证标度、正确性和类型一致，不能用另一份校准表套阈值。

这是查看同批行为结果后定义的探索性阈值，不应直接称为独立确认性结论；easy是阈值补集，不代表行为检验证明了每个剩余箱都更容易。EEG各组试次数不强行配平，解释hard/easy AUC差时需要考虑样本量差异。

对应解码为两类别新46.0/46.1/47.0入口，见[discrete](../3.decoding_discrete/README.md#behavior-difficulty)与[nondiscrete](../3.decoding_nondiscrete/README.md#behavior-difficulty)。旧hard/easy常量及23/24分析保留。

## 输出与草稿边界

results/behavior_human_confidence保存被试效应、分箱被试/组汇总、总体统计、二维试次表和二维被试/组汇总CSV；figures同名目录保存被试效应、效应随强度、T2−T1、条件正确率和二维效应/人数图。

旧confidence_counter.py读取w而非统一w1，允许参数回退；虽然按被试读取阈值，df_pred却未筛选到该被试，直方图/计数可能混入其他人。它还保留cwd相对data/behavior路径，不应直接用于正式个体人数或替代EEG试次核验。本次未改变这些代码。
