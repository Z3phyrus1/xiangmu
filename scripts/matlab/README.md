# MATLAB 实验程序

本目录包含双重决策（dual-decision）与控制（control）实验的 MATLAB 程序。主程序使用 Psychtoolbox 呈现线段方向刺激和随机点运动刺激、采集左右方向判断，并可通过并口向 EEG 采集系统发送事件 marker。

## 快速开始

1. 安装 MATLAB 和 [Psychtoolbox](http://psychtoolbox.org/)。
2. 将 MATLAB 当前工作目录切换到 `experiment`：

   ```matlab
   cd('experiment')
   ```

3. 检查 `launcher.m` 中的 marker 开关与并口地址：

   ```matlab
   marker.enabled = true;
   marker.address = hex2dec('0xCEFC');
   ```

   不连接 EEG marker 设备时，将 `marker.enabled` 改为 `false`。

4. 运行：

   ```matlab
   launcher
   ```

5. 按提示输入被试编号、姓名缩写、session 编号，并选择双重决策条件 `d` 或控制条件 `c`。

正式采集前请先用测试编号完整跑通一次练习和少量正式 trial，确认显示器、左右方向键、声音、数据保存和 marker 均正常。

## 环境与硬件

- MATLAB；
- Psychtoolbox：代码使用 `Screen`、`KbCheck`、`GetSecs`、`WaitSecs` 和 `DrawFormattedText` 等函数；
- 实验显示器：程序默认选择编号最大的屏幕，并启用 Psychtoolbox 同步测试；
- 键盘：正式反应键为左、右方向键；
- 可选的 EEG 并口：`marker_need/io64.mexw64` 和本机 inpoutx64 驱动必须与 MATLAB/Windows 架构兼容。

显示器观看距离和宽度目前在 `functions/prepScreen.m` 中设置：

```matlab
scr.subDist = 50; % cm
scr.width   = 300; % mm
```

更换实验设备后应重新核对这些参数。

## 目录结构

```text
matlab/
└─ experiment/
   ├─ launcher.m          # 实验入口
   ├─ functions/          # 设计生成、刺激呈现、反应采集与数据处理函数
   ├─ marker_need/        # io64 并口接口及相关历史/备用程序
   └─ data/               # 被试实验数据
```

关键函数包括：

| 文件 | 作用 |
| --- | --- |
| `launcher.m` | 获取被试信息、初始化 marker、生成设计并启动实验 |
| `functions/getVpCode.m` | 生成被试与 session 标识 |
| `functions/genDesign.m` | 设置 trial 数、刺激强度、平衡顺序与 block |
| `functions/prepScreen.m` | 打开 Psychtoolbox 窗口并记录屏幕参数 |
| `functions/prepStim.m` | 设置随机点、线段、文字、声音等刺激参数 |
| `functions/runTrials.m` | 控制练习和正式 block，逐 trial 写入文本数据 |
| `functions/runSingleTrial.m` | 执行一次单决策或双决策 trial |
| `functions/present_lines.m` | 呈现线段方向刺激 |
| `functions/present_RDM.m` | 呈现随机点运动刺激 |
| `functions/collect_response.m` | 采集方向键、计算正确率和反应时 |
| `functions/send_marker.m` / `clear_marker.m` | 写入并清零并口事件码 |

`marker_need/percept_orientation_pure_backup.m` 是备用/历史程序，不是当前 `launcher.m` 流程的入口。

## 被试编号与实验条件

程序依次询问：

- 被试数字编号：一位数字会自动补零；
- 被试姓名缩写：一位字符会在前面补 `_`；
- session 编号：一位数字会自动补零；
- 条件：`d` 表示双重决策，`c` 表示控制条件。

三部分直接拼接为 `vpcode`。例如数字编号 `18`、缩写 `cl`、session `1` 会形成 `18cl01`。

- 控制条件：150 个正式 trial；
- 双重决策条件：300 个正式 trial；
- 每个 block：50 个 trial；
- 可选练习：10 个 trial，练习阶段不发送 marker；
- 线段任务与运动任务的先后顺序根据被试编号和 session 奇偶性平衡。

双重决策条件会读取被试控制阶段的噪声估计：

```text
experiment/data/<被试目录>/<被试目录>_noise.mat
```

若该文件不存在，`genDesign.m` 会调用 `estimate_noise` 尝试根据已有控制条件数据估计。

## 运行流程

```text
launcher.m
  → getVpCode
  → genDesign
  → prepScreen / prepStim
  → runTrials
      → runSingleTrial
          → present_lines 或 present_RDM
          → collect_response
  → 保存设计、刺激和屏幕参数
```

如果目标数据目录已经存在，程序会询问是否继续并覆盖同名结果。选择覆盖前请先确认该目录不是有效的正式数据。

## 输出数据

每次实验写入：

```text
experiment/data/<被试前四位>/<session>/<vpcode>
experiment/data/<被试前四位>/<session>/<vpcode>.mat
```

- 无扩展名文件：`runTrials.m` 逐 trial 写入的制表符分隔文本；
- `.mat` 文件：实验结束后保存的 `design`、`visual`、`scr` 和 `const` 结构。

控制任务的噪声估计还会保存为：

```text
experiment/data/<被试前四位>/<被试前四位>_noise.mat
```

## Marker 设置

marker 总开关和地址位于 `launcher.m`。初始化调用 `marker_need/config_io.m` 和 `io64`；如果初始化报错，程序会给出警告并自动以 `marker.enabled = false` 继续运行。

当前流程会在刺激呈现及左右按键时发送 marker，短暂等待后清零。marker 编码的具体计算位于：

- `functions/present_lines.m`
- `functions/present_RDM.m`
- `functions/movingDots.m`
- `functions/collect_response.m`

首次连接新的 EEG 设备时，应使用示波器、采集软件或测试脚本确认：

- `marker.address` 与设备管理器中的并口地址一致；
- 驱动能够正常加载；
- 事件码和清零都能被采集；
- marker 时序与屏幕刺激翻转一致。

## 正式采集检查表

- [ ] MATLAB 能识别 Psychtoolbox，且同步测试通过。
- [ ] 实验窗口出现在正确显示器上。
- [ ] `prepScreen.m` 中的显示器尺寸与观看距离正确。
- [ ] 左、右方向键可正常记录。
- [ ] 控制/双重条件和 session 编号输入正确。
- [ ] 双重决策条件所需的噪声估计文件存在。
- [ ] 并口地址正确；不使用 marker 时已显式关闭。
- [ ] 测试数据写入预期的 `data/<被试>/<session>` 目录。
- [ ] 正式编号未与已有数据冲突。

## 异常退出

`launcher.m` 在 trial 执行报错时会调用 `sca` 关闭 Psychtoolbox 窗口并重新抛出错误。如果手动中断后仍停留在全屏窗口，可在 MATLAB 命令行执行：

```matlab
sca
ShowCursor
```
