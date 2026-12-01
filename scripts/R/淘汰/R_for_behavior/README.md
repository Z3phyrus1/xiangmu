# 行为模型分析

本说明只介绍 `R_for_behavior` 中的行为数据与计算模型分析。代码源自论文 *Discrete confidence level revealed by sequential decisions* 的分析框架，并在当前项目中调整了数据路径、被试和绘图输出。

主要分析目标包括：

- 根据控制条件估计个体内部噪声；
- 将物理刺激强度转换为内部噪声单位；
- 拟合双重决策的多种行为模型；
- 生成 trial-level 模型预测；
- 比较模型、分析反应时并进行 model-free 检验；
- 进行模型恢复和论文图表绘制。

## 快速开始

核心脚本按以下顺序运行：

```text
1.estimate_noise.R
  → 2.fit_models.R
  → 3.compute_predictions.R
  → 4.analysis_RT.R
  → 5.model_comparison.R
  → 6.model_free.R
  → 7.model_recovery_analysis.R
```

其中 `1`–`3` 构成主要数据加工链，`4`–`7` 是建立在前面输出之上的分析。绘图脚本通常在 `3.compute_predictions.R` 之后运行。

当前代码包含多个 Windows 绝对路径。运行前必须先把每个脚本中的 `setwd(...)`、`read.table(...)`、`write.table(...)`、`source(...)`、`pdf(...)` 和 `ggsave(...)` 路径统一到实际项目位置。不要直接整套 source 后期待它自动发现项目根目录。

## 目录结构

```text
R/
├─ README.md
├─ R/                         # 共享模型、噪声估计与 lookup table 代码
│  ├─ code_all_models.R
│  ├─ noise_estimation_functions.R
│  ├─ additional_optimal_policy_d2.R
│  └─ make_lookup_table.R
├─ tabplus.rds                # 最优模型数值积分 lookup table
├─ tabminus.rds
├─ tabindex.rds
└─ R_for_behavior/
   ├─ 1.estimate_noise.R
   ├─ 2.fit_models.R
   ├─ 3.compute_predictions.R
   ├─ 4.analysis_RT.R
   ├─ 5.model_comparison.R
   ├─ 6.model_free.R
   ├─ 7.model_recovery_analysis.R
   ├─ plot_*.R
   └─ simulate_sampling_model.R
```

`R/code_all_models.R` 是多数脚本共同依赖的核心文件，包含模型似然、预测和拟合函数。`R/additional_optimal_policy_d2.R` 提供第二次决策最优策略的补充计算，`R/noise_estimation_functions.R` 提供内部噪声估计函数。

## 依赖

脚本使用的 CRAN 包包括：

```r
install.packages(c(
  "BayesFactor",
  "cubature",
  "directlabels",
  "effectsize",
  "fields",
  "ggplot2",
  "ggpubr",
  "gridExtra",
  "lme4",
  "MASS",
  "metR",
  "numDeriv",
  "optimx",
  "reshape2",
  "sjstats",
  "tidyr",
  "truncnorm",
  "viridis"
))
```

另外使用两个 GitHub 包：

```r
install.packages("remotes")
remotes::install_github("mattelisi/mlisi")
remotes::install_github("mattelisi/bmsR")
```

- `mlisi`：bootstrap 误差、绘图和其他辅助函数；
- `bmsR`：组水平 Bayesian model selection。

并非每个脚本都需要上述全部包。例如只运行噪声估计和模型拟合时，不需要先加载所有绘图包。

## 数据文件关系

当前项目的行为分析目录主要是：

```text
data/behavior_for_behavior/
```

核心文件关系如下：

| 文件 | 产生方式 | 后续用途 |
| --- | --- | --- |
| `data_for_behavior.csv` | Python 行为数据整理后准备 | `1.estimate_noise.R` 的主要输入 |
| `noise_estimates.txt` | `1.estimate_noise.R` | 保存每位被试/任务的噪声与偏差估计 |
| `data_nu.txt` | `1.estimate_noise.R` | 以内部噪声单位表示的长表数据 |
| `fit_par.txt` | `2.fit_models.R` | 各被试、各模型参数与拟合优度 |
| `data_wide_wmPred.txt` | `3.compute_predictions.R` | trial-level 宽表及模型预测，供绘图、RT 和 Python 解码使用 |
| `all_RTanalysis.txt` | `4.analysis_RT.R` | 反应时分析中间结果 |
| `sampling_sim.txt` | `simulate_sampling_model.R` | Bayesian sampling observer 模拟结果 |

注意：`2.fit_models.R` 当前读取的 `data_nu.txt` 路径与 `1.estimate_noise.R` 的默认输出路径不一致。运行前应将它们指向同一个实际文件，并核对数据版本；不要仅因为文件同名就默认内容一致。

## 1. 估计内部噪声

脚本：`R_for_behavior/1.estimate_noise.R`

功能：

1. 从控制/训练相关 trial 估计方向与运动任务的内部噪声和偏差；
2. 筛选用于估计的等先验条件；
3. 将刺激值转为内部噪声单位；
4. 输出 `noise_estimates.txt` 和 `data_nu.txt`。

运行：

```r
setwd("实际项目路径/scripts/R")
source("R_for_behavior/1.estimate_noise.R")
```

该脚本开头会执行 `rm(list = ls())`，会清空当前 R session 的对象。建议在全新的 R session 中单独运行。

完成后检查：

- 每位被试在两个任务上都有噪声估计；
- bias 和 sigma 没有明显异常；
- `data_nu.txt` 中的 `s`、`id`、`decision`、`task`、`dual` 等字段完整；
- 脚本中的被试排除规则仍符合当前样本。

## 2. 拟合模型

脚本：`R_for_behavior/2.fit_models.R`

功能：

- 只保留双重决策条件；
- 按被试拟合多个第二次决策模型；
- 保存参数、似然/AIC 等拟合指标到 `fit_par.txt`。

该脚本 source：

```r
source("./R/code_all_models.R")
source("./R/additional_optimal_policy_d2.R")
```

模型拟合可能耗时较长。正式运行前建议先选择一个被试做 smoke test，确认：

- lookup table 能正确读取；
- `optimx`/优化器正常工作；
- 每个模型返回有限的参数和拟合优度；
- 输出列名能被后续 `3.compute_predictions.R` 和 Python 脚本识别。

## 3. 计算 trial-level 预测

脚本：`R_for_behavior/3.compute_predictions.R`

功能：

- 读取 `data_nu.txt` 与 `fit_par.txt`；
- 将长表行为数据整理为每个 trial 的第一次/第二次决策变量；
- 根据每位被试的拟合参数计算各模型预测；
- 输出以分号分隔的 `data_wide_wmPred.txt`。

该宽表是后续最重要的接口文件之一。除 R 绘图外，Python 解码也会读取其中的 `acc1`、`acc2`、`abs1`、`abs2` 等字段，并结合 `fit_par.txt` 定义置信度标签。

Python 解码接口说明更新于 2026-10-18：当前 EEG 按 `clean_discrete`、`clean_nondiscrete` 分开读取，行为表和拟合参数继续按各脚本现有路径及模型筛选规则读取，不因 EEG 分类自动更换行为文件。
六组主分析占 `3.0–26.0`，其generalization当前为跨锁时；`27.0–30.0`保留另一组跨锁时入口，ERP/行为c为`32.0–34.0`。运行前查阅 [Python总览](../../py/README.md#目录导航)、[discrete README](../../py/3.decoding_discrete/README.md) 或 [nondiscrete README](../../py/3.decoding_nondiscrete/README.md)；这些编号属于当前分类目录，与原始`3.decoding/`历史编号不同。

输出后应检查：

- 每个 trial 恰好对应一行；
- 第一次与第二次决策来自同一被试、session 和 trial；
- `r1/r2`、`acc1/acc2`、`s1/s2` 或 `abs1/abs2` 未错位；
- 所有应有的模型预测列均为有限值；
- 行数与后续 EEG 对齐预期一致。

## 4. 反应时分析

脚本：`R_for_behavior/4.analysis_RT.R`

该脚本结合 `fit_par.txt`、`data_wide_wmPred.txt` 和 `data_nu.txt`：

- 绘制反应时分布与条件差异；
- 进行 Bayes factor、线性混合模型等统计；
- 生成 RT 相关 PDF 和 `all_RTanalysis.txt`。

脚本中有一处 `sep="/t"`，这不是 R 中的制表符写法；如果目标是 tab 分隔，应在运行前复核是否应改为 `sep="\t"`。部分输出目录还存在 `behavior_for_behaivor` 的拼写差异，应先确认真实目录。

## 5. 模型比较

脚本：`R_for_behavior/5.model_comparison.R`

功能：

- 汇总个体模型 AIC；
- 比较不同置信度/第二次决策模型；
- 使用 `bmsR` 进行组水平 Bayesian model selection；
- 绘制模型频率、拟合优度和平均置信度函数。

输入为 `fit_par.txt`，结果主要写到：

```text
figures/behavior_for_behavior/
```

运行前应确认每位被试的候选模型集合一致，并明确缺失拟合、失败优化或相同 AIC 的处理方式。

## 6. Model-free 分析

脚本：`R_for_behavior/6.model_free.R`

该脚本在不依赖某个特定计算模型的情况下分析行为：

- 汇总第一次/第二次决策准确率；
- 进行 logistic regression 等检验；
- 比较不同实验条件、任务或数据采集地点；
- 使用 `lme4` 和 `BayesFactor` 完成补充统计。

它同时读取 `data_nu.txt` 和 `data_wide_wmPred.txt`。即使分析名为 model-free，也仍应确保前面的数据清理、刺激标准化与宽表整理一致。

## 7. 模型恢复

脚本：`R_for_behavior/7.model_recovery_analysis.R`

功能：

- 从真实拟合参数的分布中采样生成参数；
- 模拟行为数据；
- 重新拟合候选模型；
- 检查分析流程能否找回生成模型；
- 输出 model recovery 图。

该步骤计算量大，且依赖 `fit_par.txt` 和完整模型函数。建议在确认 `1`–`6` 的数据和参数版本冻结后再运行，并为随机模拟记录 seed、重复次数和代码版本。

## Lookup table

最优模型的似然没有简单闭式解，`R/code_all_models.R` 使用以下 lookup table 加速数值积分：

```text
tabplus.rds
tabminus.rds
tabindex.rds
```

代码先尝试从当前工作目录读取这些文件，再尝试从 `./R/` 读取。由于主要脚本把工作目录设为 `scripts/R`，最稳妥的做法是确保三个 `.rds` 位于：

```text
scripts/R/
```

如果缺失，可在一个空的输出目录中运行：

```r
source("R/make_lookup_table.R")
```

`make_lookup_table.R` 使用双重循环和数值积分生成大表，运行时间可能很长。生成后应把三个文件移动到分析脚本实际读取的位置，并用少量模型拟合验证插值结果。

## 绘图与模拟脚本

| 脚本 | 用途 |
| --- | --- |
| `plot_accuracy.R` | 绘制原始正确率 |
| `plot_accuracy_id.R` | 按被试绘制行为与模型预测 |
| `plot_predictions.R` | 按第一次决策正确/错误绘制模型预测 |
| `plot_diff_from_observed.R` | 绘制模型预测与观察行为之差 |
| `plot_d2_optimal.R` | 最优模型与观察数据比较 |
| `plot_2D.R` | 观察与预测表现的二维曲面 |
| `simulate_sampling_model.R` | 模拟 Bayesian sampling observer |

这些脚本中保留了较多原始项目路径，例如 `D:/11.13`、`D:/Lisi` 和旧的 `nhb_data_code` 目录；运行前必须逐个修改。部分绘图脚本还会直接覆盖固定名称的 PDF。

## 建议的可复现运行方式

每个阶段使用新的 R session，并在运行前记录：

```r
set.seed(12345)
sessionInfo()
```

推荐逐步检查：

1. 路径和输入文件存在；
2. 只运行一个被试或一个小样本；
3. 检查对象维度、缺失值和输出列；
4. 再运行全部被试；
5. 将控制台日志、`sessionInfo()` 和输出文件一起归档。

不要一次性 source 所有脚本：它们会清空 workspace、改变工作目录、读取不同版本的同名数据，并可能覆盖已有输出。

## 运行前检查表

- [ ] 所有绝对路径已统一到当前项目。
- [ ] `noise_estimation_functions.R` 中的 `source(...)` 也已检查。
- [ ] 三个 lookup table 可从当前工作目录读取。
- [ ] 输入数据字段和分隔符与 `read.table` 参数一致。
- [ ] `1.estimate_noise.R` 的输出正是 `2.fit_models.R` 的输入。
- [ ] `fit_par.txt` 包含全部目标被试和模型。
- [ ] `data_wide_wmPred.txt` 与 Python 解码所需字段一致。
- [ ] 图表输出目录存在，且不会覆盖需要保留的旧结果。
- [ ] 模型恢复与模拟所用随机 seed 已记录。

## 原始分析框架来源

本目录沿用Lisi、Mongillo、Milne、Dekker和Gorea的 *Discrete confidence level revealed by sequential decisions* 分析框架，DOI为10.1038/s41562-020-00953-1。当前数据路径和脚本已做项目适配，原框架README存入历史归档；引用或复现时分别核对原论文方法与本项目实际配置。
