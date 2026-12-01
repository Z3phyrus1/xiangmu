# EEG 双任务的行为模型分析

本目录完成内部噪声估计、双重决策模型拟合、trial 预测、反应时及模型比较，并包含 `w1` 稳定性重抽样。所有使用说明集中在本文件；R 目录导航见 [上级 README](../README.md)。

代码沿用 Lisi 等人的 *Discrete confidence level revealed by sequential decisions* 分析框架（[原论文](https://www.nature.com/articles/s41562-020-00953-1)），当前数据路径、被试范围和图表由本项目脚本决定。目录名 `R_for_EEGdual` 本身不会自动选择 EEG 被试。

## 脚本与主要输出

| 文件 | 工作内容 | 当前主要产物 |
| --- | --- | --- |
| `1.estimate_noise.R` | 从控制/等先验条件估计个体噪声与偏置，把刺激转换成内部噪声单位 | `data/behavior_for_behavior/data_nu.txt` |
| `2.fit_models.R` | 保留 `dual == 1`，逐被试拟合 bayes、sub1、sub2、metanoise，计算 likelihood、AIC 和权重 | `data/behavior_for_behavior/fit_par.txt`；sub2 行含 `w1`、`theta2` |
| `3.compute_predictions.R` | 配对两次决策，生成给定真实 R1 的第二次选择概率 | `data/behavior_for_behavior/data_wide_wmPred.txt` |
| `4.analysis_RT.R` | 反应时、条件差异及混合模型分析 | `all_RTanalysis.txt` 和反应时图 |
| `5.model_comparison.R` | 参数、AIC、组水平模型比较及模型频率 | `figures/behavior_for_behavior/` 下的模型图 |
| `6.model_free.R` | 不依赖具体生成模型的行为检验 | 模型无关统计与图 |
| `7.model_recovery_analysis.R` | 模拟数据再拟合，检查模型恢复 | `model_recovery_res.RData`、模型恢复图 |
| `2.fit_models_w1_1000.R` | 逐被试重复抽取部分 trial，评估 sub2 的 `w1` 稳定性 | 重抽样明细、汇总和分布图，见下文 |
| `w1_resampling_functions.R` | trial 配对、抽样、sub2 快速拟合和汇总函数 | 供重抽样入口调用 |
| `plot_*.R`、`simulate_sampling_model.R` | 指定分析图及 Bayesian sampler 模拟 | 由各脚本保存路径决定 |

`1 → 2 → 3` 是主要数据加工顺序；`4–7` 和绘图脚本读取前面的数据、参数或预测。常规脚本会写入其指定的同名文件，运行前应确认分析用的数据目录。

## 路径、依赖与常规运行

常规编号脚本仍含 `setwd("D:/xiangmu/scripts/R")` 和 `D:/xiangmu/data/behavior_for_behavior/` 等绝对路径。输入 `data.csv`、输出 `data_nu.txt`、`fit_par.txt`、`data_wide_wmPred.txt` 应属于同一套被试和预处理规则；换机器或切换数据版本时，先核对脚本中的 `setwd`、`source`、读写与绘图路径。

共享模型在 `scripts/R/R/code_all_models.R`，噪声估计在 `scripts/R/R/noise_estimation_functions.R`。最优模型使用数值积分 lookup tables：`tabplus.rds`、`tabminus.rds`、`tabindex.rds`；缺失时使用共享目录的 `make_lookup_table.R`，并与模型实际读取位置一致。

在项目根目录运行，例如：

```bash
Rscript scripts/R/R_for_EEGdual/1.estimate_noise.R
Rscript scripts/R/R_for_EEGdual/2.fit_models.R
Rscript scripts/R/R_for_EEGdual/3.compute_predictions.R
```

模型和绘图依赖包括 `truncnorm`、`optimx`、`numDeriv`、`ggplot2`、`viridis`、`ggpubr`、`gridExtra`、`lme4`、`BayesFactor`、`sjstats`，以及 [mlisi](https://github.com/mattelisi/mlisi) 和 [bmsR](https://github.com/mattelisi/bmsR)。具体脚本还可能调用其他统计包；按其 `library` / `require` 安装。w1 快速重抽样的最小额外依赖仅为 `optimx`。

## w1 的 70% trial 重抽样

入口为 `2.fit_models_w1_1000.R`。默认对每名被试分别抽取 70% 的 `dual == 1` trial，重复 1000 次。一个 trial 用 `id + session + block + trial` 定位，抽中后同时保留 `decision == 1` 与 `decision == 2` 两行；不是各自独立抽取两次决策，也不是有放回 bootstrap。

默认 `--mode=w1` 仅拟合产生 `w1` 的 sub2 模型，并跳过未使用的 Hessian。先做少量迭代检查：

```r
install.packages("optimx")
```

```bash
Rscript scripts/R/R_for_EEGdual/2.fit_models_w1_1000.R --n-iterations=2 --output-dir=data/behavior_for_behavior/w1_test
```

再运行正式分析：

```bash
Rscript scripts/R/R_for_EEGdual/2.fit_models_w1_1000.R --n-iterations=1000 --workers=8 --output-dir=data/behavior_for_behavior/w1_1000
```

该入口按自身位置确定项目根；相对参数路径仍应从项目根运行。Linux/macOS 可使用多个 fork worker，Windows 使用一个 worker。默认输入为 `data/behavior_for_behavior/data_nu.txt`，参考全数据拟合为同目录 `fit_par.txt`。

| 参数 | 默认值/用途 |
| --- | --- |
| `--input=PATH` | 分号分隔的 `data_nu.txt` |
| `--output-dir=PATH` | 默认 `data/behavior_for_behavior/w1_1000` |
| `--n-iterations=1000` | 重抽样迭代数 |
| `--keep-fraction=0.70` | 每名被试保留的 trial 比例 |
| `--base-seed=20260819` | 首次迭代种子，后续按迭代递增 |
| `--mode=w1` | `w1` 快速拟合；`full` 为四模型完整拟合 |
| `--workers=1` | fork worker 数量 |
| `--save-samples=false` | 是否保存每次抽样的数据；默认由种子复现 |
| `--resume=true` | 跳过已有完整迭代，重建汇总 |
| `--reference-fit=PATH` | 全数据 `fit_par.txt`，用于分布对比 |

参数采用 `--名称=值` 格式，完整选项可运行 `--help`。中断后重跑同一命令即可续跑；输入 MD5、抽样比例、种子、模式等与已存配置不一致时会停止，防止混合不同分析。

### 重抽样输出

- `iterations/w1_000001.tsv` 等：每次每名被试的 `w1`、`theta2`、log likelihood、种子、样本签名和拟合状态。
- `w1_all_iterations.tsv`：全部迭代的长表。
- `w1_summary.tsv`：逐被试成功/失败数、均值、标准差、中位数、四分位数、95% 区间、极值及全数据估计对比。
- `w1_distributions.pdf`：逐被试分布；蓝线为重抽样均值，红虚线为全数据估计。
- `run_config.tsv`：输入、MD5、抽样及续跑配置。

需要完整四模型拟合时安装 `truncnorm`、`optimx`、`numDeriv`，使用单独输出目录：

```bash
Rscript scripts/R/R_for_EEGdual/2.fit_models_w1_1000.R --mode=full --n-iterations=1000 --workers=8 --output-dir=data/behavior_for_behavior/w1_1000_full
```

完整模式在 `iterations/fit_par_000001.txt` 等文件中保留各模型内容，最后同样提取并汇总 sub2 的 `w1`。保存抽样原始行时加 `--save-samples=true`。

## 检查

```bash
Rscript scripts/R/R_for_EEGdual/tests/test_w1_resampling.R
```

该测试检查 trial 成对保留、抽样比例、乱序配对、随机种子、不完整 trial 拒绝和被试内汇总；不代表本次已经重新拟合全部真实被试。
