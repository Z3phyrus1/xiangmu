# R行为模型分析导航

每套分析以本目录下相应文件夹的README为准。不同目录的同名脚本可能使用不同数据、被试筛选或模型参数，不应混用。

| 目录 | 统一说明 |
| --- | --- |
| [R_for_behavior](R_for_behavior/README.md) | 行为实验：噪声估计、模型拟合、逐试次预测、反应时、模型比较与恢复 |
| [R_for_EEGdual](R_for_EEGdual/README.md) | EEG双决策行为拟合及w1重抽样 |
| [R_for_EEGcontrol](R_for_EEGcontrol/README.md) | EEG控制相关数据的历史分析版本 |
| R/ | 共享模型似然、噪声估计、最优策略与lookup-table代码 |

## 公共流程

通常先估计内部噪声并生成data_nu.txt，再拟合fit_par.txt，最后计算data_wide_wmPred.txt，供绘图和Python EEG分析使用。具体输入位置、分隔符、排除被试和模型选择在各目录README中说明。

不少脚本开头会清空R工作区、setwd到scripts/R，随后读取固定Windows路径。先逐个核对setwd/read.table/write.table/source/绘图路径，再分阶段运行；不能通过同名文件推断数据版本相同。

最优模型依赖tabplus.rds、tabminus.rds、tabindex.rds，缺失时由R/make_lookup_table.R生成。脚本先找cwd或R/中的表；应放到实际读取位置。共享实现和GitHub依赖mlisi、bmsR的安装方式见[行为目录](R_for_behavior/README.md)。

运行时记录seed、sessionInfo()、输入版本和被试范围。R输入/输出与EEG试次来源须一致。项目导航见[项目首页](../../README.md)，Python数据整理见[Python总览](../py/README.md)。
