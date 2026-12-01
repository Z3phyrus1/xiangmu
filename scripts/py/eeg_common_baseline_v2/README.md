# 共同 S1 基线协议与历史模块

本目录保存共同基线协议 `s1-common-mean-v2` 的 `common_settings.py`、`utils.py`、`eeg_baseline.py` 和测试。它是历史适配代码的保留位置，不是当前预处理或分类解码的运行目录。当前入口见 [预处理](../1.preprocessing/README.md)、[discrete](../3.decoding_discrete/README.md)、[nondiscrete](../3.decoding_nondiscrete/README.md)；这些目录各自携带完整配套模块，按当前目录一起维护和同步。

本文件统一说明协议、读取方式和迁移要求。早期适配包中的脚本编号、ZIP部署步骤和历史测试数不作为当前项目的运行指南。

## 协议定义

对同一 trial，使用 **S1呈现前 `[-1.2,0]` 秒**的逐通道均值，作为S1、R1、S2、R2的共同来源基线。该均值来自同一ICA-clean记录中的S1 epochs；不把S1基线波形物理拼接到其他锁时，也不为每个目标epoch单独去趋势。

主要clean FIF保存未扣基线的真实样本，同时把共同均值与trial身份存入metadata。这样下游分析可以明确选择扣基线或保留无基线版本；保存前不扣除不意味着基线信息缺失。

| 数据内容 | 约定 |
| --- | --- |
| 真实epoch窗口 | S1 `[-1.2,0.3]`、R1/R2 `[-0.5,0.3]`、S2 `[-0.42,0.3]` 秒 |
| `trial_key` | 记录内唯一trial身份；按key和通道名匹配基线，不按最短长度截断 |
| `s1b_schema` | `s1-common-mean-v2` |
| `s1b_applied` | 是否已经应用共同基线 |
| `s1b_start_s`、`s1b_end_s` | S1坐标下的来源窗口 |
| `s1b_uV__<channel>` | 对应通道的基线均值，metadata中以微伏保存，计算时转为伏 |
| `epochs.baseline` | 保持 `None`，因为来源不一定位于目标epoch内 |

`s1_baseline_mean.npz` 可单独保留审计；正常读取FIF直接使用其metadata，无需再定位该NPZ。缺失key、重复key、缺通道、混合校正状态、旧schema或已有本地MNE基线会被拒绝。

## 读取与校正

使用分析目录配套的 `utils` 和 `common_settings`：

```python
import common_settings as CS
import utils

epochs = utils.read_concat_epochs(
    files,
    baseline=CS.baseline_response,
    crop_tmin=-0.5,
    crop_tmax=0.3,
    resample_hz=100,
)
```

`baseline_task1`、`baseline_response`、`baseline_task2` 在共同基线协议中均指向 `(-1.2,0.0)`，含义都是S1来源窗口。调用顺序为校验/共同基线校正，再裁剪和按分析需要降采样。

- 传入来源窗口：减去每个trial、每个通道保存的S1均值。
- 传入 `baseline=None`：请求保留未校正样本。
- 已校正后再次请求相同窗口：不重复扣除。
- 已校正后请求 `None`：报错，不假装恢复原始数据。

直接操作epochs时使用 `utils.apply_analysis_baseline()` 或 `eeg_baseline.apply_analysis_baseline()`；不要把S1来源tuple传给原生 `epochs.apply_baseline()`，后者会把它解释成当前epoch自身的时间窗。筛选trial或通道时保留相关metadata。

## clean 与 AutoReject 的区别

`clean_epochs_*` 是主要ICA-only分析输入，保存时仍未减共同基线。可选AutoReject对副本先做共同基线，再插值/剔除，并另存 `AR_epochs_*`；该分支已校正，不能当作 `baseline=None` 的未校正输入。AR的trial剔除信息与canonical clean的完整性分别记录。

共享基线定义是项目当前选择，并不单独证明1Hz高通或整个1.2秒窗口适合每一种ERP指标。具体分析若保留 `baseline=None`，应以该入口的来源设置为准。

## 版本迁移与同步

旧拼接格式FIF缺少本协议metadata，不能仅添加版本字符串后交给新读取器使用。应通过当前 [2.0预处理](../1.preprocessing/README.md)重新生成，并检查trial、时间窗和基线来源。实际预处理参数与覆盖行为以当前入口为准，本目录不提供独立的预处理CLI。

同一分析保持同一数据格式和模块版本。将旧结果移出下游自动扫描目录后，再按预处理、单被试、组水平的顺序生成新结果；换代码不会自动改写旧NPZ。任务生成器复制主脚本时还需携带对应的 `common_settings.py`、`utils.py`、`eeg_baseline.py`，已有生成副本需要重新生成。

## 检查范围

本目录 `tests/` 和 `verification_summary.json` 是历史适配协议的验证记录；旧验证报告中的测试结果只对应当时的适配版本。当前分析的检查应在对应运行目录执行，不能把历史合成数据测试数当成当前真实被试已验证或已运行的证据。

协议测试可从项目根运行：

```bash
python -m pytest scripts/py/eeg_common_baseline_v2/tests -q
```

这些测试检查共同均值、trial/channel对齐、保存读取、重复校正和无基线请求等规则，不执行新的真实被试预处理。
