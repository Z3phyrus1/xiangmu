# Generalization 修正验证（2026-09-21）

范围：3.0、4.0、6.0、7.0及 `utils.py` 的新增泛化专用校验。4.1、21–23和“淘汰”目录未修改，未运行真实被试或覆盖其结果。

环境：`D:/Anaconda/envs/mne_env/python.exe`，Python 3.8 / MNE 1.6.1。

## 针对性验证

`python -B -m unittest discover -s scripts/py/3.decoding/tests -p test_generalization_safety.py -v`

12项通过。覆盖试次/通道/被试/session校验、完整窗口检查、sub2模型选择、非法acc标签、旧新结果隔离、条件状态、错误NPZ回退、零被试清单和空簇表头。3.0使用临时真实FIF读取与保存验证（分类器替换为测试桩以检查传入标签）；6.0使用临时FIF进行了两次外层划分的实际拟合、保存、7.0读取完整验证。没有跑完整真实数据的100次划分。

通过AST对照Git HEAD，`utils.run_generalization_core`及6.0的同名训练函数完全一致：未改变3.0全r1训练/全s2测试，也未改变6.0配对外层划分。3.0的并行任务数由写死的−1改为遵守用户设置。

全部4个入口通过语法检查，已跟踪修改通过 `git diff --check`。原始宽行为表缺少block/trial编号时，仍必须保留原始session内行顺序；试次ID只能关联该顺序，不能重建已被打乱的行为行。

## 全目录测试

`python -B -m unittest discover -s scripts/py/3.decoding/tests`

运行72项，3个failure、8个error，均为之前已存在的原1.0/1.2文件缺失，没有恢复用户移走的旧脚本。失败名称如下：

- `test_job_generators.GeneratorContractTests.test_family_generators_emit_complete_matrix`：1.2子用例。
- `test_job_generators.GeneratorContractTests.test_family_generators_validate_before_writing`：缺少1.2。
- `test_job_generators.GeneratorContractTests.test_generators_discover_subjects_and_refuse_overwrite`：1.2子用例。
- `test_entrypoints.EntrypointContractTests.test_copyfile_side_effect_is_removed`：1.0子用例。
- `test_entrypoints.EntrypointContractTests.test_generalization_cores_are_unchanged`：读取1.0时出错；当前3.0/6.0核心另行做了AST验证。
- `test_entrypoints.EntrypointContractTests.test_generated_scripts_can_run_without_cli_arguments`：1.0的`--subject`子用例。
- `test_entrypoints.EntrypointContractTests.test_generated_scripts_can_run_without_cli_arguments`：1.0的`--n-jobs`子用例。
- `test_entrypoints.EntrypointContractTests.test_standard_cli_and_selected_runner_exist`：1.0子用例。
- `test_entrypoints.EntrypointContractTests.test_standard_user_variables_exist`：1.0子用例。
- `test_family_migration.SelectedEntrypointIntegrationTests.test_1_and_3_save_only_requested_accuracy_result`：读取1.0时出错。
- `test_group_readers.GroupReaderContractTests.test_family_launchers_are_self_contained`：读取1.2时出错。

## 部署提醒

服务器同步4个分析入口和当前 `utils.py`、`common_settings.py`、`eeg_baseline.py`。6.1生成器已包含依赖复制，无须新增依赖文件；旧生成任务不会自行更新，要重新生成到新目录。单被试新版仍要求共同S1基线格式FIF；没有放开不明时间轴的旧FIF。旧NPZ可带警告单独读取，不与新版混合；旧来源不能仅凭新版组水平程序追溯验证。
