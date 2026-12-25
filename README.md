# da Vinci RCM · 四臂协同仿真

[![Offline CI](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)](pyproject.toml)
[![License MIT](https://img.shields.io/badge/License-MIT-147D70)](LICENSE)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25055325.svg)](https://doi.org/10.5281/zenodo.25055325)

面向手术机器人与具身智能研究的四臂仿真平台。两把钳牵拉试片，一把弯剪沿目标线推进，内窥镜提供 RGB-D。你可以用键盘采集示范，也可以让策略在同一套安全护栏下接管。

**[在线交互回放](https://krist21a.github.io/davinci-multiarm-rcm-simulation/)**　·　[下载离线 HTML](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/download/v0.10.0/three-arm-replay.html)　·　[34 秒四臂演示](docs/media/marked-four-arm-replay.mp4)　·　[快速开始](docs/QUICKSTART.md)　·　[English](README.en.md)

| 四臂从脚端对接 | 双手遥操作 · 历史练习台 |
| :---: | :---: |
| [![三条器械臂和一条内窥镜臂的全景](docs/overview_si_instruments.png)](docs/overview_si_instruments.png) | [![历史控制台的内窥镜画面、左右手与辅助钳控制](docs/media/teleop-console.png)](docs/TELEOP_AND_DATA.md) |

**先看一次滑脱重抓。** 打开在线回放（或下载离线 HTML），选「H · 正向试拉纠偏」→「PSM1 卸载退出」→「PSM3 侧面」。一侧松钳时，另一侧能否夹住片边？这份 [v0.10.0 回放](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/v0.10.0) 收录 8 个机械工况、109 个关键时刻和 350 张原图。右图为旧版真值辅助界面，v1 录制的 RGB 不含标注或评分文字。

## 三分钟跑通第一回合

在完整源码目录中激活 Python 3.11+ 虚拟环境，任选一栏。Windows 中文路径建议使用 Python 3.13。右栏还需 Tk、已安装的 CoppeliaSim、指向安装目录的 `COPPELIASIM_ROOT` 和空闲端口 25670、25690。

<table>
<tr><th>离线体验 · 无需模拟器</th><th>交互采集 · CoppeliaSim + Windows</th></tr>
<tr><td valign="top"><pre>python -m pip install -e .
davinci doctor
davinci demo</pre></td><td valign="top"><pre>python -m pip install -e ".[sim]"
davinci doctor
davinci teleop --record recordings</pre></td></tr>
</table>

- **看自主决策**　默认合成回合在 32 次决策后得到 `9.0/9.0 mm` 和 `verified_done=True`。再运行 `davinci demo --all-scenarios`，观察 `relax_large` 如何用尽牵拉预算，在 3 mm 停止并保留失败。
- **采一段示范**　Windows 也可用 `StartTeleop.cmd --record recordings`。空格运行或暂停，F9 切换录制，暂停后 F5 分集。新版 CoppeliaSim 接口尚待实景联调，视觉完成默认不予核实。
- **无窗口录制与回放**　以下示例使用空目录。按键序列故意触发一次弱抓持否决，便于检查训练数据如何标记被拦截的动作。

```sh
davinci teleop --offline --smoke --record samples
davinci replay samples/ep_0000 --contact-sheet samples/frames.png
davinci bench report
```

## 从器械运动到策略训练

| 能力 | 实现与可检查的边界 |
| --- | --- |
| [四臂运动学](davinci_rcm/kinematics/) | 软件 RCM 约束杆轴，EndoWrist 支持 6 自由度正逆解。用腕部和两片钳口的实际网格识别型号，再核对抓持、牵拉或剪切能力 |
| [事务护栏](davinci_rcm/safety/) | `SafetyShield` 检查限位、RCM、碰撞、抓持和损伤。缺读数即拒绝。单条命令在推进前可回退，推进后发现危险则锁止，必须重置 |
| [视觉与接触](davinci_rcm/control/fsm.py) | 14 状态 FSM 根据新鲜视觉证据闭剪，处理遮挡、重抓、交接与松弛。Lua 双面网格接触模块监测受压和滑移，离线演示使用合成夹具 |
| [遥操作数据](davinci_rcm/teleop/) | 按列流式写入，录制内存不随帧数增长。每集原子发布 NPZ 和 SHA-256，保留逐臂提交掩码与暂停边界，可导出 HDF5 或 JSONL 索引 |
| [具身环境](davinci_rcm/env/cut.py) | `MultiArmCutEnv` 提供类 Gym 的 `reset/step/close`。引擎无关的 `SimBackend` 支持离线夹具、测试后端和 CoppeliaSim。在线奖励只反映安全否决，回合结束后独立评分 |

### 相机看到了切痕，材料就一定切通了吗？

[隐藏损伤反例](tests/test_env.py)在两个回合中使用相同动作，保留完全相同的 RGB、深度和 48 维编码器，只在第二个回合清空隐藏断边。奖励、终止标志和护栏回执保持一致。`score_episode()` 分别读出 **9 mm 已核实** 与 **0 mm 未切通**。

这也是策略接口的边界。在 `control_context()` 内请求结构评分会抛出 `TruthReadInControl`。`load_training()` 只加载 `obs_*` 与 `action`，不打开 `eval_*` 数组。环境接收单臂绝对目标，录制文件保存 24 维请求增量，训练前需按[动作约定](docs/TELEOP_AND_DATA.md)转换。

## 选择一条上手路径

| 指南 | 可独立运行的示例 |
| --- | --- |
| [快速开始](docs/QUICKSTART.md) | [四个示例的命令和预期结果](examples/README.md) |
| [架构、编码器和后端扩展](docs/ARCHITECTURE.md) | [01 · 四臂 RCM 与腕部正逆解](examples/01_rcm_kinematics.py) |
| [键盘、录制和导出](docs/TELEOP_AND_DATA.md) | [02 · 录制并核验一集](examples/02_teleop_record.py) |
| [研究发现与独立评分](docs/RESEARCH_FINDINGS.md) | [03 · 运行视觉切割状态机](examples/03_fsm_autonomous_cut.py) |
| [具身环境与安全](docs/EMBODIED_ENV_AND_SAFETY.md) | [04 · 策略循环与越界拒止](examples/04_embodied_env_policy.py) |

## 研究结果与复现

**调镜和牵拉一起用，完成得更多吗？** 在有标记 M7 的 52 个回合中，14 个获独立核实。剔除标称工况后，联合策略相对全固定为 **0 胜 / 11 平 / 1 负**，其中 9 对双方都未完成。`davinci bench report` 从[封存回执](validation/task/m7_marked_hinge_v1/)重算这张对照表，不读取原始 RGB-D。

**无标记判停受视野限制。** 四个复用开发初态曾全部完成四刀闭环。但非对称回松时，右钳抓持区连续 212 帧不可见，双次确认恢复为 0/4。开发结果不能外推到独立批次。[证据与失败分析](docs/RESEARCH_FINDINGS.md)

> 研究对象为非解剖 PBD 试片。模型应变不代表实测组织力。[M3 解剖定位仍受阻](config/task/fascia_benchmark.json)。本项目不作临床安全宣称。

科研分支 [`archive/research-2026`](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/tree/archive/research-2026) 与标签 [`research-archive-2026`](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/tree/research-archive-2026) 均指向 `1f5da80f`。归档保留了旧版脚本与 195 项锁定输入的[复核方法](docs/RESEARCH_FINDINGS.md#如何复核)。[Zenodo 有标记数据 v1](https://doi.org/10.5281/zenodo.25055325) 由 Krist Abra 以 CC BY 4.0 发布。

## 来源与许可

- 代码、机器人本体 CAD 和原始持针钳按 [MIT](LICENSE) 发布。第三方资产保留各自许可。
- 解剖背景来自 [BodyParts3D](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html)，© The Database Center for Life Science，[CC BY 4.0](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html)。从 `isa_BP3D_4.0_obj_99.zip` 筛选模型并进行单位换算、体位与分腿姿态调整。[来源记录](models/anatomy/source_patient_manifest.json)
- [dVRK 器械网格](models/meshes/instrument/dvrk/SOURCE.json)及其 [MIT 许可](models/meshes/instrument/dvrk/LICENSE)，[Si 套管](models/meshes/cannula/dvrk/SOURCE.json)及其 [MIT 许可](models/meshes/cannula/dvrk/LICENSE)。关节限位数值参考 [sawIntuitiveResearchKit](https://github.com/jhu-dvrk/sawIntuitiveResearchKit)（cisst License），未复制其源码。
