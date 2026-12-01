# 双重决策、信心与 EEG 分析项目

本项目围绕连续两次知觉决策，研究第一次决策的信心与第二次判断表现的关系。实验使用线段方向和随机点运动刺激，代码覆盖实验采集、行为建模、EEG 分析和循环神经网络（RNN）模拟。

## 实验与数据分析

| 工作 | 脚本说明 |
| --- | --- |
| MATLAB 实验程序、刺激呈现和 EEG 事件标记 | [实验程序](scripts/matlab/README.md) |
| R 行为模型拟合、模型比较和参数估计 | [行为模型](scripts/R/README.md) |
| BrainVision EEG 预处理、ICA 清理和共同 S1 基线 | [EEG 预处理](scripts/py/1.preprocessing/README.md) |
| EEG 解码和组水平统计 | [当前 discrete 流程](scripts/py/3.decoding_discrete/README.md) |
| 人类行为的信心效应和难易分箱 | [行为信心分析](scripts/py/4.behavior_analysis/README.md) |
| S1、S2 锁时的逐试次时频功率 | [时频分析](scripts/py/5.time_frequency/README.md) |

Python 的公共环境、ERP 分析和批量任务说明见 [Python 分析总览](scripts/py/README.md)。

## RNN 行为预测与模拟

- **真实行为预测**。以被试为单位做留一交叉验证（LOSO），用 GRU 在已知第一次选择的条件下预测第二次选择为右的概率。[单折训练入口](simulations_rnn_adjusted/scripts/2.0.behavior_loso_rnn.py) · [批量任务生成器](simulations_rnn_adjusted/scripts/2.1.generate_jobs_behavior_loso_rnn.py) · [组汇总](simulations_rnn_adjusted/scripts/2.2.group_behavior_loso_rnn.py)
- **MNIST 模拟**。使用 MNIST 图像证据模拟双重决策，比较基础 RNN 和带信息瓶颈的 RNN。[预训练入口](simulations_rnn_adjusted/scripts/0.0.0.pretrain.py) · [模拟脚本目录](simulations_rnn_adjusted/scripts/)

## 运行前准备

MATLAB 实验程序需要 Psychtoolbox。EEG 和真实行为分析需要另备输入数据。运行前，按对应的目录说明或入口脚本设置依赖、输入路径和输出目录。RNN 训练和模拟使用 PyTorch，各自的参数见入口脚本。
