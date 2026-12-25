# 达芬奇式四臂仿真 · 软件 RCM 与视觉切割

[English](README.en.md) · [快速开始](docs/QUICKSTART.md) · [四个 Python 示例](examples/README.md) · [有标记四臂回放，34 秒](docs/media/marked-four-arm-replay.mp4)

两把牵拉钳、一把弯剪和一台内窥镜共用一套运动学与安全护栏。可以从键盘采集 RGB-D 示范，让 14 状态控制器自主运行，或用 `MultiArmCutEnv` 接入外部策略。传感观测进入控制器，结构切口由独立评分器核实。

![四臂平台与脚端对接](docs/overview_si_instruments.png)

## 从这里开始

在仓库根目录使用 Python 3.11+ 虚拟环境。以下命令不启动模拟器。

```sh
python -m pip install -e ".[dev]"
davinci doctor
davinci demo
davinci teleop --offline --smoke --record recordings
davinci replay recordings/ep_0000
davinci bench report
```

首次录制用空目录。交互练习可运行 `davinci teleop --offline`，Windows 也可使用 `StartTeleop.cmd --offline`。CoppeliaSim 接入要求独占端口和暂存场景，尚未完成新版实景联调。

| 想做什么 | 入口 |
| --- | --- |
| 安装、运行、连接模拟器 | [快速开始](docs/QUICKSTART.md) |
| 查 48 维编码器、RCM、Lua 与后端扩展 | [架构](docs/ARCHITECTURE.md) |
| 双手操作、录制、回放、导出 HDF5 或 JSONL | [遥操作与数据](docs/TELEOP_AND_DATA.md) |
| 接入策略，检查动作回退与真值隔离 | [具身环境与安全](docs/EMBODIED_ENV_AND_SAFETY.md) |
| 查 M7 配对结果、失败案例与 Zenodo 复现 | [研究复盘](docs/RESEARCH_FINDINGS.md) |

**证据边界**　离线演示采用合成传感夹具。历史 M7 共 14/52 核实完成，联合策略对全固定在 12 个扰动配对中 0 胜、11 平、1 负。任务使用非解剖 PBD 试片，模型应变不代表实测组织力。M3 解剖定位受阻，无临床安全宣称。

完整历史由 `archive/research-2026` 与 `research-archive-2026` 封存于 `1f5da80f`。[有标记数据 v1](https://doi.org/10.5281/zenodo.25055325)由 Krist Abra 以 CC BY 4.0 发布。

## 来源与许可

- 代码、机器人本体 CAD 和原始持针钳按 [MIT](LICENSE) 发布。第三方资产保留各自许可。
- 解剖背景来自 [BodyParts3D](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html)，© The Database Center for Life Science，[CC BY 4.0](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html)。从 `isa_BP3D_4.0_obj_99.zip` 筛选模型并进行单位换算、体位与分腿姿态调整。[来源记录](models/anatomy/source_patient_manifest.json)
- [dVRK 器械网格](models/meshes/instrument/dvrk/SOURCE.json)及其 [MIT 许可](models/meshes/instrument/dvrk/LICENSE)，[Si 套管](models/meshes/cannula/dvrk/SOURCE.json)及其 [MIT 许可](models/meshes/cannula/dvrk/LICENSE)。关节限位数值参考 [sawIntuitiveResearchKit](https://github.com/jhu-dvrk/sawIntuitiveResearchKit)（cisst License），未复制其源码。
