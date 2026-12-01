# S1/S2逐试次时频功率

本目录按 `category` 区分discrete/nondiscrete，两类分别出图，汇总S1/S2各锁时全部保留试次，不进行类别差异或显著性检验。本README统一说明计算参数、环境、输入、ICA补算、Slurm运行和输出。

[返回Python总览](../README.md)。服务器本轮是否完成，以任务日志、输入校验和结果status为准。

| 文件 | 用途 |
| --- | --- |
| `0.0.refit_ica_and_verify.py` | 缺少已保存ICA时，单独补算并严格校验；全部记录通过后才发布新模型 |
| `ica_refit.py` | 读取历史设置/排除审计、拟合与校验、隔离保存公共模块 |
| `run_sub21_ica_refit.sh` | 首次只提交sub21的Slurm任务，默认4CPU/20GB |
| `1.0.single_subject_tfr.py` | 单被试：复用原始EEG和已保存ICA，验证处理一致性，重新截取长窗并计算功率 |
| `1.1.generate_jobs_tfr.py` | 两类每被试生成一份定制Python和一份Slurm shell；只生成，不自动提交 |
| `2.0.group_tfr.py` | 各类别内先按被试等权平均，输出S1/S2组图 |
| `tfr_common.py` | 输入、ICA复现、计算、保存及绘图公共模块，需随入口同步 |
| `requirements.txt` | 经本地验证的独立TFR环境依赖 |

## 参数与图的含义

实际使用 [`epochs.compute_tfr`](https://mne.tools/stable/generated/mne.Epochs.html#mne.Epochs.compute_tfr)：

```python
freqs = np.arange(2, 31, 2)
n_cycles = np.arange(2, 31, 2)
tfr = epochs.compute_tfr(
    method='morlet', freqs=freqs, n_cycles=n_cycles,
    average=False, return_itc=False, output='power',
    use_fft=True, zero_mean=False,
)
```

频率为2、4、…、30 Hz，共15点；S1图显示−0.5至0.3秒，S2为−0.42至0.3秒。全部EEG通道先各自计算逐试次功率，再平均trial；全通道总览最后平均通道功率。没有先平均电压，也没有减去ERP。

`average=False` 保留每个trial的时频功率；绘图时才计算均值。`zero_mean=False` 控制Morlet小波的零均值，不等于功率基线设置。这里明确不做时域基线减法或功率基线归一化；数值保存为V²，图乘1e12显示µV²，不是dB、ERSP或每Hz功率谱密度。

每个被试及组水平各输出全通道平均总览，以及 `channels/001_Cz.png` 等逐通道PNG/PDF。同一类别/锁时的总览与通道图共享功率色标；不同类别分别设色标，比较时应阅读色条数值。

## 为什么重新截长epoch

这组n_cycles/f恒为1，MNE的Morlet支持约1.59秒。现有S1（约1.5秒）、S2（约0.72秒）短epoch已实际验证会报wavelet-too-long。FFT不会消除此数据长度要求。

代码读取原始记录、恢复滤波/平均参考、应用已有ICA排除，并按原处理做bad通道插值；**不重新拟合ICA、不覆盖现有clean FIF**。先按原短窗重建并数值核对已有clean FIF，失败即停止，提示检查滤波、参考、ICA、bad通道及来源路径。诊断JSON优先采用 `ica_decisions.json`；缺少时仅在原FIF/ICA提供的信息下尝试，仍必须通过数值复现。

计算窗在显示窗两侧各保留0.8秒真实数据，重采样至100Hz，完整长窗执行TFR后才裁显示范围。BAD标注或记录边界造成的长窗trial丢失写入drop CSV，保留原trial_key；不补零、不拼接不连续波形。S1/S2分别记录实际保留试次数。

这组参数有较强时间平滑，采样间隔不代表相同精度的效应起止。当前支持采集网格能精确表示这些窗边界的采样率（本数据记录为1000Hz；已测试100及1000Hz）。512Hz等网格不对齐时会明确报错，需要另行验证事件对齐重采样，不能直接修改时间标签。

## 独立TFR环境

本流程使用提供 `Epochs.compute_tfr` 的MNE接口，环境按requirements.txt固定为独立Python3.12及兼容依赖。MNE1.6.1没有该接口；MNE1.7.1与SciPy1.17的组合存在已记录的导入冲突，因此安装整套锁定版本。已有可用tfr_env先核对版本，不需要每次重建，也不修改decoding_env。

先同步整个 `5.time_frequency` 目录到服务器。以下仅用于**新建尚不存在的tfr_env**；若目录已存在，会停止而不覆盖：

```bash
(
set -euo pipefail
source /home/ChenQi_13/miniconda3/etc/profile.d/conda.sh
TFR_ENV=/home/ChenQi_13/miniconda3/envs/tfr_env
if [ -e "${TFR_ENV}" ]; then
    printf 'Environment already exists: %s; check versions before reusing it.\n' "${TFR_ENV}"
    exit 1
fi
conda create --prefix "${TFR_ENV}" --channel conda-forge python=3.12 pip "pillow>=12.1.1" -y
conda activate "${TFR_ENV}"
export PYTHONNOUSERSITE=1
TFR_PY="${TFR_ENV}/bin/python"
"${TFR_PY}" -I -c "import sys; print(sys.executable); print(sys.version); assert sys.version_info[:2] == (3, 12), 'Expected Python 3.12'"
"${TFR_PY}" -I -m pip --isolated install --upgrade pip --index-url https://pypi.org/simple
"${TFR_PY}" -I -m pip --isolated install --only-binary=:all: --index-url https://pypi.org/simple -r /home/ChenQi_13/xiangmu/scripts/py/5.time_frequency/requirements.txt
"${TFR_PY}" -I -m pip check
"${TFR_PY}" -I -c "import sys,mne; print(sys.executable); print(mne.__version__,mne.__file__); assert hasattr(mne.Epochs,'compute_tfr'); print('compute_tfr: True')"
)
```

依赖锁定：MNE1.7.1、NumPy1.26.4、SciPy1.13.1、matplotlib3.8.4、pandas2.2.3、scikit-learn1.5.2。Slurm激活的环境为绝对路径 `/home/ChenQi_13/miniconda3/envs/tfr_env`；`PYTHONNOUSERSITE=1` 防止用户目录的另一套Python包抢先被导入。

安装排错：终端提示符显示 `(base)` 不能代替实际解释器检查。若看到Python2.7、pip18.1，或MNE候选只到0.20.x，先检查 `python --version` 与目标环境的 `/home/ChenQi_13/miniconda3/envs/tfr_env/bin/python --version`。[MNE1.7.1要求Python≥3.9](https://pypi.org/project/mne/1.7.1/)，本方案固定3.12；只升级旧Python的pip不能满足这个要求。以上安装命令使用目标解释器绝对路径和官方PyPI源，避免裸 `pip` 指向其他环境。已有环境先检查其版本，只有确认要修复独立TFR环境时才对该prefix执行conda安装；不删除已有目录，不修改base或decoding_env。

### 已有Python3.12环境，Pillow编译失败且提示缺少jpeg

这表示pip正在编译Pillow源码，服务器缺少源码构建所需的JPEG开发库；仅凭这一错误不能确定为什么未匹配到wheel，可能与系统/架构或pip配置有关。继续使用已建立的独立TFR环境，通过conda-forge安装Pillow及其JPEG等预编译依赖，再安装其余需求：

```bash
(
set -euo pipefail
TFR_ENV=/home/ChenQi_13/miniconda3/envs/tfr_env
TFR_PY="${TFR_ENV}/bin/python"
"${TFR_PY}" -I -c "import sys; print(sys.executable); print(sys.version); assert sys.version_info[:2] == (3,12)"
/home/ChenQi_13/miniconda3/bin/conda install --prefix "${TFR_ENV}" --channel conda-forge "python=3.12" "pillow>=12.1.1" -y
export PYTHONNOUSERSITE=1
"${TFR_PY}" -I -m pip --isolated install --only-binary=:all: --index-url https://pypi.org/simple -r /home/ChenQi_13/xiangmu/scripts/py/5.time_frequency/requirements.txt
"${TFR_PY}" -I -m pip check
"${TFR_PY}" -I -c "import mne,PIL; from PIL import features; print('MNE:',mne.__version__,'Pillow:',PIL.__version__); assert features.check('jpg'); assert hasattr(mne.Epochs,'compute_tfr'); print('JPEG: True; compute_tfr: True')"
)
```

`--only-binary=:all:`禁止pip退回源码构建，缺少可用二进制包时会直接报告包名。当前conda-forge的Python3.12/Pillow13 Linux x86_64包支持glibc≥2.17，并带libjpeg-turbo等依赖；当前PyPI的Pillow13 Linux wheel最低glibc为2.27，二者的可用范围不同。服务器的实际glibc/架构仍需以现场信息为准。[Pillow安装说明](https://pillow.readthedocs.io/en/stable/installation/basic-installation.html)、[conda-forge包元数据](https://api.anaconda.org/package/conda-forge/pillow)。Pillow只影响图像处理/绘图依赖，不改变本项目TFR参数。

## 输入目录与首次检查

默认路径：

```text
原始EEG：data/eeg/<sub>/.../<recording>-raw.vhdr
          或 <recording>.vhdr、<recording>-raw.fif
ICA模型：figures/preprocessing_dual/<sub>/.../<recording>-ica.fif
          或 <recording>_ica.fif
ICA诊断：模型同目录的ica_decisions.json（若存在）
试次依据：data/clean_discrete/<sub>/clean_epochs_task1/task2_ICA_*.fif
          data/clean_nondiscrete/<sub>/同类文件
```

recording取自clean FIF的原trial metadata，必须唯一匹配原始记录和ICA，并校验subject/lock/events/trial_key。输入可位于各根目录的多层子文件夹；路径下须保留对应sub目录。实际目录不同时，修改1.1顶部 `raw_root`、`ica_root`，单次执行可用 `--raw-root`、`--ica-root`。

### clean_epochs文件与ICA模型不是同一种输入

例如 `data/clean_EEG/sub81/clean_epochs_response2_ICA_sub81_tjy1_sess4-epo.fif` 是 `epochs.save()` 保存的ICA清理后分段EEG。名称中的 `ICA` 表示已经做过ICA清理，不表示文件内保存了ICA分解矩阵；不能将它改名或直接交给 `mne.preprocessing.read_ica()`。模型需由 `ica.save()` 另行保存，例如 `tjy1_sess4-ica.fif`。

此类文件是EpochsFIF，试次数、通道数和采样点数需读取实际文件确认，不能作为ICA模型加载。预处理主版本的 `run_ica_cleaning_raw` 只拟合、应用并返回ICA，没有写出模型；另一个 `(remote)` 版本有模型保存。因此服务器是否有模型须按实际运行版本与文件清单核对，不能仅凭文件名中的ICA判断。

短epochs缺少本次小波所需的连续数据和真实边缘扩展；有原始EEG但未保存模型时，当前入口不能直接继续。可找回原模型/清理后的连续Raw备份，或另行进行明确记录的新ICA拟合与长窗准备。重新拟合不等于找回原模型，必须验证与旧参考数据的一致性；不应放宽现有检查或覆盖已有clean FIF来绕过缺失输入。

### 缺少模型时的独立ICA补算与校验

默认示例先处理sub21，并单独保存新模型。补算是独立准备步骤，正式TFR入口只读取已保存模型，不会自动重拟合。同步 `0.0.refit_ica_and_verify.py`、`ica_refit.py`、`run_sub21_ica_refit.sh` 与 `tfr_common.py` 后，先预检、再提交首次单被试拟合；这份说明不将本地验证等同于服务器真实任务完成。

程序读取该类别已有S1/S2参考FIF，以及 `data/clean_EEG/sub21/preprocessing_audit/<recording>/manifest.json` 中当时保存的排除编号；不重新检测或选择排除成分。默认设置来源为 `scripts/py/1.preprocessing/common_settings.py`，如果当时运行的是生成任务里的设置副本，应通过 `--settings-path /实际任务目录/common_settings.py` 指定那个副本。当前设置不等于已证明的历史设置，输入来源与SHA256会记录在报告里。

默认原始搜索范围为 `data/eeg/sub21`，不会遍历同级的 `data/eeg/eeg/sub21` 副本。依次进行原流程的notch、分析滤波、平均参考、协方差和ICA拟合，使用历史排除列表；不添加ICA高通/降采样/插值等新策略。先在内存中核对S1/S2，再保存候选、重新读取并通过正式TFR的重建函数再次核对两锁。数值容差仍为原有rtol=5e-5、atol=1e-10V。

只读预检（不拟合、不生成模型）：

```bash
PYTHONNOUSERSITE=1 /home/ChenQi_13/miniconda3/envs/tfr_env/bin/python \
  /home/ChenQi_13/xiangmu/scripts/py/5.time_frequency/0.0.refit_ica_and_verify.py \
  --subject sub21 --category discrete --check-inputs
```

缺少参考FIF、审计或原始数据时先处理相应输入；不要用别人的排除编号或改名文件替代。只读预检会核对大文件SHA256，可能需要一定读取时间。首次拟合仅提交这一名被试；如需调整历史设置来源，先修改shell顶部SETTINGS：

```bash
mkdir -p /home/ChenQi_13/xiangmu/scripts/py/5.time_frequency/ica_refit_logs
sbatch /home/ChenQi_13/xiangmu/scripts/py/5.time_frequency/run_sub21_ica_refit.sh
```

默认输出根目录是 `results/tfr_ica_refit_verified`。只有全部记录两轮校验均通过，才发布 `sub21/<recording>/<recording>-ica.fif` 和配套 `ica_decisions.json`；候选临时目录位于这个ICA搜索根之外。根目录的 `sub21_status.json`、`sub21_report.json` 记录过程，成功的subject目录另有报告。任何一步失败即停止，报告保留失败原因，ICA根目录不留下可被误用的候选模型。默认拒绝覆盖，失败后改变设置或输入再试时使用新的 `--output-root`，如 `results/tfr_ica_refit_attempt2`。

新ICA是refit，不宣称找回了原分解。固定随机种子仍不能保证跨MNE/NumPy/BLAS版本复现；失败时应核查实际历史设置、排除编号与来源，不放宽波形容差。该步骤不写原始EEG、旧clean FIF、预处理审计、旧ICA、解码结果或TFR结果。

全部成功后，再明确指定新ICA根目录检查TFR输入：

```bash
PYTHONNOUSERSITE=1 /home/ChenQi_13/miniconda3/envs/tfr_env/bin/python \
  /home/ChenQi_13/xiangmu/scripts/py/5.time_frequency/1.0.single_subject_tfr.py \
  --subject sub21 --category discrete \
  --raw-root /home/ChenQi_13/xiangmu/data/eeg/sub21 \
  --ica-root /home/ChenQi_13/xiangmu/results/tfr_ica_refit_verified \
  --check-inputs
```

该检查仍不计算时频。默认示例只处理sub21；扩展到其他被试或修改生成器ICA根目录前，先验证一名数据完整的被试，再按同一来源规则安排。

以discrete的sub21为例（请换成你的实际完整被试），先做只读检查：

```bash
PYTHONNOUSERSITE=1 /home/ChenQi_13/miniconda3/envs/tfr_env/bin/python \
  /home/ChenQi_13/xiangmu/scripts/py/5.time_frequency/1.0.single_subject_tfr.py \
  --subject sub21 --category discrete --check-inputs
```

检查只读取头信息/路径，不计算TFR；输出每条记录的raw/ICA/FIF、trial数、通道数及原采样率。之后可在分配的计算节点用相同命令去掉 `--check-inputs`，先完整运行一人。原始处理若和当前FILTER_ARGS不同，应核对实际预处理参数，不能绕过波形复现检查。

## 生成并通过Slurm运行

修改1.1顶部被试/路径/CPU等变量后，在服务器生成：

```bash
cd /home/ChenQi_13/xiangmu/scripts/py/5.time_frequency
PYTHONNOUSERSITE=1 /home/ChenQi_13/miniconda3/envs/tfr_env/bin/python 1.1.generate_jobs_tfr.py
```

默认自动发现两类同时具有S1/S2参考FIF的被试，输出：

```text
scripts/py/bash_tfr_raw_power1_discrete/
scripts/py/bash_tfr_raw_power1_nondiscrete/
```

每被试一份 `tfr_sub21_discrete.py`、一份 `proc_sub21_discrete.sh`，每任务处理S1和S2。共享 `tfr_common.py` 和声明队列 `subjects.json` 同时复制。已有任务目录拒绝覆盖；新批次修改run_tag，组入口使用相同 `--run-tag`。

**仅生成、尚未提交时**批量提交：

```bash
(
set -euo pipefail
BASE=/home/ChenQi_13/xiangmu/scripts/py
for CATEGORY in discrete nondiscrete; do
    cd "${BASE}/bash_tfr_raw_power1_${CATEGORY}"
    shopt -s nullglob
    FILES=(proc_sub*.sh)
    if [ "${#FILES[@]}" -eq 0 ]; then
        printf 'No task scripts in %s\n' "${PWD}" >&2
        exit 1
    fi
    for SCRIPT in "${FILES[@]}"; do
        sbatch "${SCRIPT}"
    done
done
)
```

shell保留 `#!/bin/bash -l`、绝对工作目录、conda绝对环境，默认4 CPU、每CPU5G、100小时；日志在各任务目录outputs中。需要试跑或补算时不要重复提交仍在运行的同一被试。原结果存在时默认拒绝重算，确需重算用源单被试入口 `--overwrite`，并先停止其旧任务。

## 两类单被试全部完成后运行组图

```bash
mkdir -p /home/ChenQi_13/xiangmu/scripts/py/tfr_group_logs
sbatch <<'EOF'
#!/bin/bash -l
#SBATCH --job-name=TFR-group
#SBATCH --account=ChenQi_13
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --chdir=/home/ChenQi_13/xiangmu/scripts/py/5.time_frequency
#SBATCH --output=/home/ChenQi_13/xiangmu/scripts/py/tfr_group_logs/out_%j.txt
#SBATCH --error=/home/ChenQi_13/xiangmu/scripts/py/tfr_group_logs/err_%j.txt
set -euo pipefail
source /home/ChenQi_13/miniconda3/etc/profile.d/conda.sh
conda activate /home/ChenQi_13/miniconda3/envs/tfr_env
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -u 2.0.group_tfr.py
EOF
```

2.0按两份subjects.json检查声明队列，不自动缩成目前已完成的几人；任何缺失/失败/参数错配都会记录error并阻止该类成功组报告。单类用 `--category discrete`；明确的人工队列可用 `--category discrete --subjects sub21 sub22`。

组汇总先在每人内部平均trial，再按被试等权平均，trial数多的被试不获得更多组权重。每类独立出图，不计算类别差异。

## 保存内容

- 单被试：`results/tfr_raw_power_<category>/<sub>/<s1或s2>/`；`<recording>_power.npy` 为trial×通道×15频率×时间，float32；配套trials/drop CSV和 `mean_power.npz`（float64被试均值）。sub目录status.json为全被试完成状态。
- 单被试图：`figures/tfr_raw_power_<category>/<sub>/<lock>/overview.png/.pdf` 和channels下逐通道图。
- 组结果：`results/group_tfr_raw_power_<category>/<lock>/mean_power.npz`，上级有subjects.csv/status.json；组图为figures对应目录的overview和channels。
- `.npy` 可用 `np.load(path, mmap_mode='r')` 分块读；只读当前done报告的parts_json所列文件。组读取每人均值与trial档案形状，不重复扫描全部trial功率内容。

按16trial分批计算，避免一次堆积全部4D功率。以600trial、63通道估计，两锁时逐trial功率约350MB/人，另有图和元数据；总空间随实际trial数变化。

来源记录包括ICA、参考FIF、BrainVision头及MarkerFile的SHA-256；较大的原始二进制EEG记录大小/修改时间，并在结束前复查。记录滤波、坏通道/ICA排除、波形复现误差和丢弃trial。单被试重算会使该类旧组报告失效，组发布期间通过文件锁协调；只有对应status.json为done时才作为完整结果。

## 历史验证记录

实现验证、合成数据与当时的软件环境记录统一归档：

- [TFR计算、重建及输出验证](../../../_archive/documentation/20261117_readme_consolidation/files/scripts/py/5.time_frequency/VERIFICATION.md)
- [ICA补算与一致性校验验证](../../../_archive/documentation/20261117_readme_consolidation/files/scripts/py/5.time_frequency/VERIFICATION_ICA_REFIT.md)

历史验证只能说明对应版本和测试输入的表现，不代表服务器本轮真实EEG已计算成功。当前操作与参数直接维护本README；后续不再按单次修改另建使用说明。
