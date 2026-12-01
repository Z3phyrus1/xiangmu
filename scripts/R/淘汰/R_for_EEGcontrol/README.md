# EEG控制相关行为模型

本目录保留原框架适配的控制/训练相关行为分析脚本。编号1–3依次估计噪声、拟合模型、计算trial-level预测；4–7为反应时、模型比较、model-free与模型恢复，plot_*为配套绘图。

## 路径和运行

当前1.estimate_noise.R将工作目录设为D:/xiangmu/scripts/R，并读取data/behavior_for_behavior/data.csv；脚本中的条件筛选以实际decision/dual代码为准，目录名不等于它会自动只读control trial。2、3及绘图脚本还需逐个核对自己的固定输入/输出路径，不能与R_for_behavior或R_for_EEGdual默认混用。

```r
setwd("D:/xiangmu/scripts/R")
source("R_for_EEGcontrol/1.estimate_noise.R")
```

在新的R会话中逐阶段运行；前一步输出必须正是下一步的输入。依赖共享R/函数及三个lookup table，通用依赖与完整方法见[行为模型指南](../R_for_behavior/README.md)，其他版本见[R导航](../README.md)。

## 输出与来源

噪声估计、data_nu.txt、fit_par.txt与data_wide_wmPred.txt的实际位置由各脚本write.table定义；运行前核对被试、模型和数据版本，避免覆盖其他分支同名文件。

原始方法来自Lisi等人的 *Discrete confidence level revealed by sequential decisions*（DOI:10.1038/s41562-020-00953-1）。本项目路径与分析选择已有适配，完整上游说明存于历史归档。
