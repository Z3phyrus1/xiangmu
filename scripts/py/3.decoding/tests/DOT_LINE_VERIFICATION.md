# 点线交叉解码验证（2026-11-08）

使用 `D:/Anaconda/envs/mne_env/python.exe`，未运行真实 EEG、未修改真实分析结果。

## 新功能

`python -m unittest discover -s scripts/py/3.decoding/tests -p 'test_dot_line*.py'`

23 tests，0 failures，0 errors。覆盖实际 MNE/sklearn 拟合与独立数值计算对照、
任务一/二及反方向、被试session/marker/原trial身份校验、训练/验证/测试隔离、
单类别/不足分层、真实生成的12种Python入口到组读取、真实Git Bash脚本定位、
逐被试重复均值、参数混合/非法AUC/时间拒绝、真实簇置换、NPZ/CSV/PNG导出、
全chance无显著性、失败/跳过不复用旧结果。

新6份Python（3入口+3测试）语法检查通过。
独立只读审查发现组人数不足时旧统计文件仍可见，已先用回归测试复现，再修复：
每条件重跑仅清理该入口的精确派生文件，并写group_status.json。23项最终运行包含此测试。

## 原目录回归

`python -m unittest discover -s scripts/py/3.decoding/tests`

110 tests，5 failures，9 errors；全部源自旧测试指向本目录已经不存在的
`1.0.decoding.py`、`1.2.generate_jobs_decoding.py`、`3.1.generate_jobs_decoding_all.py`。
这次未修改或恢复这些旧路径；失败项目完整记录如下（含子测试）：

Failures:

- test_job_generators.GeneratorContractTests.test_family_generators_emit_complete_matrix (1.2.generate_jobs_decoding.py)
- test_job_generators.GeneratorContractTests.test_family_generators_emit_complete_matrix (3.1.generate_jobs_decoding_all.py)
- test_job_generators.GeneratorContractTests.test_family_generators_validate_before_writing (1.2.generate_jobs_decoding.py)
- test_job_generators.GeneratorContractTests.test_generators_discover_subjects_and_refuse_overwrite (1.2.generate_jobs_decoding.py)
- test_job_generators.GeneratorContractTests.test_generators_discover_subjects_and_refuse_overwrite (3.1.generate_jobs_decoding_all.py)

Errors:

- test_entrypoints.EntrypointContractTests.test_copyfile_side_effect_is_removed (1.0.decoding.py)
- test_entrypoints.EntrypointContractTests.test_generalization_cores_are_unchanged (1.0.decoding.py)
- test_entrypoints.EntrypointContractTests.test_generated_scripts_can_run_without_cli_arguments (1.0.decoding.py, --subject)
- test_entrypoints.EntrypointContractTests.test_generated_scripts_can_run_without_cli_arguments (1.0.decoding.py, --n-jobs)
- test_entrypoints.EntrypointContractTests.test_standard_cli_and_selected_runner_exist (1.0.decoding.py)
- test_entrypoints.EntrypointContractTests.test_standard_user_variables_exist (1.0.decoding.py)
- test_family_migration.SelectedEntrypointIntegrationTests.test_1_and_3_save_only_requested_accuracy_result (1.0.decoding.py)
- test_group_readers.GroupReaderContractTests.test_family_launchers_are_self_contained (1.2.generate_jobs_decoding.py)
- test_haufe_patterns.HaufePatternTests.test_generated_nine_combinations_use_their_own_defaults (3.1.generate_jobs_decoding_all.py)

## 尚未验证的实际运行条件

服务器 EEG 与行为文件是否齐全、真实数据marker/provenance是否有效、服务器环境/Slurm、
真实全部被试100次重复的耗时/内存未在本次本地验证中测定。
组符号翻转检验的对称性/可交换性等统计假设需要结合真实数据评估；session与点线类别耦合。
每条件仅校正时间簇，未对12个条件共同校正。
