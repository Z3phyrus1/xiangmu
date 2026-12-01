# 早期服务器解码与 ERP 2×2 分析

本目录保留早期服务器分析入口及难度×信心ERP分析。当前按 `discrete` / `nondiscrete` 组织的常规解码、点线跨任务解码和PFI应查阅 [discrete](../3.decoding_discrete/README.md) / [nondiscrete](../3.decoding_nondiscrete/README.md)，本目录不自动执行这两个类别的筛选。

所有本目录使用说明集中在本文件。项目根目录另有 `plot_clean_epochs_erp.py`，它画正确trial的S1/S2区域ERP，与这里的难度×信心2×2分析是两个入口；详见 [Python总览](../README.md)。

## 文件用途

| 文件 | 分析/职责 |
| --- | --- |
| `3.0.server_single_subject_decoding_all.py` | 早期单被试组合入口：难度条件内信心分类、全部sliding及patterns、R1→S2泛化 |
| `run_all_3.0.sh` | 扫描 `data/clean_EEG/sub*`，为每名被试用Slurm提交3.0的 `--analysis all` |
| `server_single_subject_erp_2x2_difficulty_confidence.py` | 读取已有难度/信心标签，计算R1和S2四个条件的单被试平均ERP |
| `group_erp_2x2_permutation_f.py` | 对上述ERP做2×2被试内置换cluster F检验 |
| `7.0.group_generalization_session_separate_permutation_cluster.py` | 分别检验early、late泛化AUC是否高于chance；不直接做late−early比较 |
| `plot_sliding_from_existing_npz.py` | 从已有旧版组合NPZ重新绘图，不重新解码 |
| `sliding_script.py`、`generalization_script.py`、`19.0.decoding_sliding_gateabs2_modify_and_save.py` | 较早的独立分析/任务脚本，保留原输入路径和目标 |
| `batch_generator_*.py`、`run_all_pattern_for_distance.sh` | 历史生成/提交工具，见下方兼容性说明 |
| `common_settings.py`、`utils.py` | 本目录对应的设置与读取、标签和模型工具 |

## 组合解码入口

激活实际使用的解码环境后，从本目录运行：

```bash
cd '/home/ChenQi_13/xiangmu/scripts/py/3.decoding(remote)'
python3 -u 3.0.server_single_subject_decoding_all.py --subject sub18 --analysis all
```

`--analysis` 支持 `all`、`confidence_by_difficulty`、`sliding_all`、`patterns_only`、`generalization`。本入口没有分类目录新版3.0的 `--load-data` / `--decode-type` / `selected_patterns_only` 选择方式，两套命令不要混用。

| 分析 | 项目下的结果/图根目录 |
| --- | --- |
| 难度分组信心 | `results/decoding_confidence_by_difficulty/`、`figures/decoding_confidence_by_difficulty/` |
| 组合sliding与patterns | `results/decoding_idsess/`、`figures/decoding_idsess/` |
| 跨阶段泛化 | `results/cross_task_generalization/`、`figures/cross_task_generalization/` |

各目录下按被试保存；具体NPZ是历史多条件组合格式。`patterns_only`会读取已有组合结果并补充patterns，旧低信心为正类的结果需要按来源规则处理，不能把旧方向直接声明为新方向。

`run_all_3.0.sh` 使用提交时激活的Conda环境、每作业4CPU及 `ChenQi_13` 账户，日志位于本目录 `logs_decoding_all/`。脚本会立即为全部扫描到的被试提交任务；运行前先核对环境、资源和被试范围。

## ERP：难度×信心四条件

单被试入口读取：

- 标签：`results/decoding_confidence_by_difficulty/subXX/subXX_confidence_by_difficulty_scores.npz`；
- EEG：`data/clean_EEG/subXX/` 中的R1、S2 ICA-clean FIF；
- sessions优先取标签NPZ记录，未提供或无法解析时旧入口会回退到session3/4。

四格固定顺序为 `easy_low`、`easy_high`、`hard_low`、`hard_high`，对应 `A1B1 A1B2 A2B1 A2B2`。难度由保存的 `y_difficulty` 决定；当前信心统一为高=`abs1 >= sub2.w1`（1）、低=`abs1 < sub2.w1`（0）。读取旧信心标签时，必须能从保存的abs1/阈值或明确规则确认方向；来源规则/极性会继续记录。

```bash
cd '/home/ChenQi_13/xiangmu/scripts/py/3.decoding(remote)'
python3 -u server_single_subject_erp_2x2_difficulty_confidence.py --subject sub18 --min-cell-n 1
python3 -u group_erp_2x2_permutation_f.py
```

单被试结果和图分别在 `results/erp_2x2_difficulty_confidence/subXX/` 与 `figures/erp_2x2_difficulty_confidence/subXX/`。主要NPZ为 `subXX_erp_2x2_difficulty_confidence.npz`，包含四格ERP、trial数、标签及来源。

组水平读取这些被试结果，对通道平均后的R1、S2时间曲线分别检验难度主效应、信心主效应和交互效应。默认 `N_PERMUTATIONS=5000`、`ALPHA_CLUSTER=.05`、`MIN_SUBJECTS=3`、`MIN_CELL_N=1`，参数在组脚本顶部修改。结果和图在 `results/group_erp_2x2_difficulty_confidence/` 与 `figures/group_erp_2x2_difficulty_confidence/`。这里的统计对象是平均ERP幅值，不是ROC AUC，也不是脑源定位。

### ERP入口仍有的边界

- 该单被试ERP入口直接读取FIF样本，没有通过共同S1读取工具扣基线；结果的基线状态取决于输入FIF，不应默认等同于当前解码的共同基线结果。
- `align_epochs_and_labels` 仍会在数量不一致时警告并截到 `n_min`，这不能证明trial身份对齐。进行正式解释前必须核对session和trial来源；信心方向修正没有同时消除这个历史对齐风险。
- 组图与统计只覆盖实际纳入的被试、条件和时间窗，缺格或标签来源不明会影响纳入。不能把历史结果直接当作当前分类流程的新结果。

## 历史工具的兼容性

`batch_generator_decoding_all_subjects.py` 仍指定 `SOURCE_SCRIPT="server_single_subject_decoding_all.py"`，与当前实际文件 `3.0.server_single_subject_decoding_all.py` 不同；旧生成器还使用 `neuro_decoding` 环境名。`run_all_pattern_for_distance.sh` 指向本目录不存在的 `17.0.server_single_subject_sliding_confidence_distance.py`。这些保留文件不是当前已验证的自动部署入口。

独立 `sliding_script.py` / `generalization_script.py` 仍使用 `data/clean_EEG_dual`、`data/behavior` 等旧路径和旧参数提取方式；不能仅换文件夹名就接入当前数据。已有生成副本不会随源文件修改自动更新。新的常规批处理使用分类目录的对应 `.0` 模板和 `.1` 生成器；服务器环境与统一绘图提交说明见 [Python总览](../README.md)。
