# 新 20.0 验证记录

2026-09-20，使用 `D:/Anaconda/envs/mne_env/python.exe`（Python 3.8.20、MNE 1.6.1）。仅运行临时合成数据测试，未重跑真实 EEG 分析。

## 本次功能

`python -m unittest discover -s scripts/py/3.decoding/tests -p test_group_gateabs2.py -v`：兼容性修正后，8 项全部通过。

- 默认 9 个组合，以被试平均曲线而非 CV 折作为组水平样本。
- 普通 sliding 文件不会混入；错误 gate 元数据被拒绝。
- 重复被试和不一致的时间轴不会合并。
- 缺失组合保存审核清单，其他组合继续执行。
- 无簇时仍输出可读取、带表头的 CSV。
- 缺少 `preprocessing_schema` 的旧结果可完成 9 组分析，终端和 CSV 留下警告，组水平 NPZ 记录版本未知，原始 NPZ 字节不变。
- 旧结果与带版本标识的结果不混合（覆盖两种读取顺序）。
- 兼容读取仍拒绝缺少基线字段或时间轴不一致的文件。

新增的 3 项测试在修正前均因旧结果被跳过而失败；修正后通过。该修正基于用户确认这批旧结果来自同一套预处理及 19.0 代码，不把缺失版本字段视为当前版本。没有修改 19.0/19.1 或真实单被试结果。

新 20.0 及改名后的 21.0、22.0、23.0 的 `--help` 均正常退出。19.0/19.1 的文件哈希未改变；三个改名脚本移除模块说明字符串后的 AST 哈希与改名前一致。

## 全目录测试限制

`python -m unittest discover -s scripts/py/3.decoding/tests`：修正后运行 60 项，仍报告 3 个 failure、8 个 error；均涉及原位置已不存在的 `1.0.decoding.py` 或 `1.2.generate_jobs_decoding.py`。本次未恢复这些旧文件，也未修改这些旧测试。

失败（缺少 1.2）：

- `test_job_generators.GeneratorContractTests.test_family_generators_emit_complete_matrix`，子用例 `filename='1.2.generate_jobs_decoding.py'`。
- `test_job_generators.GeneratorContractTests.test_family_generators_validate_before_writing`。
- `test_job_generators.GeneratorContractTests.test_generators_discover_subjects_and_refuse_overwrite`，子用例 `generator='1.2.generate_jobs_decoding.py'`。

错误（前七项缺少 1.0，最后一项缺少 1.2）：

- `test_entrypoints.EntrypointContractTests.test_copyfile_side_effect_is_removed`，子用例 `filename='1.0.decoding.py'`。
- `test_entrypoints.EntrypointContractTests.test_generalization_cores_are_unchanged`。
- `test_entrypoints.EntrypointContractTests.test_generated_scripts_can_run_without_cli_arguments`，子用例 `filename='1.0.decoding.py', option='--subject'`。
- `test_entrypoints.EntrypointContractTests.test_generated_scripts_can_run_without_cli_arguments`，子用例 `filename='1.0.decoding.py', option='--n-jobs'`。
- `test_entrypoints.EntrypointContractTests.test_standard_cli_and_selected_runner_exist`，子用例 `filename='1.0.decoding.py'`。
- `test_entrypoints.EntrypointContractTests.test_standard_user_variables_exist`，子用例 `filename='1.0.decoding.py'`。
- `test_family_migration.SelectedEntrypointIntegrationTests.test_1_and_3_save_only_requested_accuracy_result`。
- `test_group_readers.GroupReaderContractTests.test_family_launchers_are_self_contained`。
