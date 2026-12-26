<div align="center">

# da Vinci RCM · 四臂协同仿真平台

**面向手术机器人与具身智能研究的四臂协同仿真、事务安全护栏与示范数据采集平台**

[![Offline CI](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)](pyproject.toml)
[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-111827)](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/v1.0.0)
[![License MIT](https://img.shields.io/badge/License-MIT-4B5563)](LICENSE)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25055325.svg)](https://doi.org/10.5281/zenodo.25055325)

**[在线交互回放（零安装）](https://krist21a.github.io/davinci-multiarm-rcm-simulation/)** ·
[下载离线 HTML](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/download/v0.10.0/three-arm-replay.html) ·
[34 秒四臂演示](docs/media/marked-four-arm-replay.mp4) ·
[快速开始](docs/QUICKSTART.md) ·
[系统架构](docs/ARCHITECTURE.md) ·
[English](README.en.md)

</div>

![四臂达芬奇式机器人平台全景：三条器械臂和一条内窥镜臂从手术台脚端对接](docs/overview_si_instruments.png)

### 可选 GPU 场景 · 胆囊床剥离

[![合成腹腔镜视野，弯剪在囊壁受阻](docs/media/chole-contact.png)](docs/CHOLE.md)

[运行与实测](docs/CHOLE.md) · [M15 弯剪录像](docs/media/chole-task.mp4) · [分局结果](docs/chole-task.json) · [M14 仿真录像](docs/media/chole.mp4) · [下载 M13 与 M14 弯剪逐帧对照页](docs/media/chole-compare.html) · [资产与许可](models/chole/README.md)

安装可选依赖 `python -m pip install -e ".[chole]"` 后，用 `davinci teleop --backend chole --kit scissors --fov 26` 进入 M15 弯剪近景。默认每次重置随机化解剖、四臂和光照，启用快速 RGB-D。先牵拉显露附着层，再按 H 逐段闭剪。工作台提示靠近组织、接触限位、张力过高及滑移。省略 `--kit scissors` 使用电钩。用 `--seed 17` 复现首局，`--fixed` 练习参考布局，`--quality high` 开启演示光学。画面由仿真生成，未经实机或临床标定。

> 下文的 v1 基准针对**非解剖 PBD 仿真试片**。原有 M3 解剖定位仍受阻，封存基准与上方可选场景独立。

---

## 核心指标与亮点速览

两条牵拉钳（PSM1 / PSM3）撑开可变形试片，一把单极弯剪（PSM2）沿目标线推进，一条 30° 斜视内窥镜（ECM）提供 RGB-D。**人类键盘遥操作、14 状态自主控制器与外部具身智能策略，全部共用同一套不可绕过的 `SafetyShield` 事务护栏与独立评分边界。**

| 维度 | 数值 / 状态 | 说明 |
| --- | --- | --- |
| **机构与编码器** | **4 臂 · 48 维** | PSM1（14）+ PSM2（13）+ PSM3（13）+ ECM（8），支持 6-DOF EndoWrist 与真实网格型号核验 |
| **自主控制状态机** | **14 状态 FSM** | 12 个执行/恢复状态 + `DONE` / `FAILED` 终态，覆盖遮挡、滑脱重抓、交接与松弛恢复 |
| **工程体量（v1.0.0）** | **270 跟踪文件 · 57 核心源码** | 从 13,328 个历史研究文件提纯而来（−97.97%），完整研究历史永久保存在归档分支 |
| **自动化验收** | **108 项双平台全绿** | Ubuntu 37s + Windows 1m04s，覆盖 Lua 5.4、全 CLI、4 个示例、HDF5 导出与 wheel 校验 |
| **封存基准锚点** | **52 份 M7 回执** | `davinci bench report` 离线逐份核验 SHA-256（14/52 完成，扰动配对 **0 胜 / 11 平 / 1 负**） |
| **零安装浏览器回放** | **8 工况 · 109 时刻 · 350 原图** | GitHub Pages 直接打开，逐帧切换侧视与片边视角观察双钳接触与滑脱重抓 |

### 四臂分工与穿刺点入路

| 腹壁上的器械入路与套管 | 三种 Si 器械末端闭合与张开对照 |
| :---: | :---: |
| <img src="docs/ports_si_instruments.png" alt="从体表观察三条器械杆与内窥镜各自通过腹壁穿刺点" width="520"> | <img src="docs/si_instrument_tips.png" alt="Maryland 双极钳、单极弯剪与 ProGrasp 抓钳末端开合对比" width="320"> |

| 机械臂 | 装配型号 | 在协同任务中的职责 | 编码器切片 |
| --- | --- | --- | --- |
| **PSM1** | Maryland 双极钳 · `420172` | 主抓持与左侧牵拉（`WASD`/`QE`/`F`） | `[0:14]`（14 维） |
| **PSM2** | 单极弯剪 · `420179` | 定位、进刀、闭剪与撤回（`IJKL`/`UO`/`H`） | `[14:27]`（13 维） |
| **PSM3** | ProGrasp 抓钳 · `420093` | 对侧辅助牵拉，主钳失抓时接手（`0–3`） | `[27:40]`（13 维） |
| **ECM** | 30° 斜视内窥镜 | 提供 RGB-D 观测、视野跟随与切后复核（`4–6` / 方向键） | `[40:48]`（8 维） |

---

## 系统分层架构

系统通过引擎无关的 [`SimBackend`](davinci_rcm/sim/backend.py) 与事务型 [`SafetyShield`](davinci_rcm/safety/shield.py) 解耦底层物理引擎与上层策略。所有动作提交前都要经护栏复核，所有控制逻辑都在 `control_context()` 中运行，结构断边真值仅向回合结束后的独立 [`EpisodeScorer`](davinci_rcm/benchmark/scorer.py) 开放。

```mermaid
flowchart BT
    E["物理与仿真后端 · Offline / Fake / CoppeliaSim<br/>（预留 Isaac Lab 等自定义 _Engine 扩展口）"]
    S["SimBackend · SafetyShield 事务护栏<br/>（预检拒止 / 暂写原子回退 / 步后不可逆锁止）"]
    O["只读 SensorObservation<br/>（RGB · 米制深度 · 48 维编码器）"]
    M["安全监控通道<br/>（仅向护栏返回枚举级 Veto）"]
    P["感知抽象 + 14 状态 CutTaskFSM"]
    T["v1 双手遥操作工作台<br/>（浅色医疗极简 Web UI + 流式 NPZ）"]
    A["MultiArmCutEnv · 外部策略<br/>（RL / ACT / Diffusion Policy / VLA）"]
    R["独立评分器 · EpisodeScorer<br/>（仅在 control_context 外创建与结算）"]
    D["EpisodeScore / eval_*<br/>（切通长度 · 偏轴 · 撕裂 · 核实完成）"]

    E -->|传感器与编码器| O
    E -->|受限内部读数| M
    M --> S
    O --> P & T & A
    P & T & A -->|动作请求| S
    S -->|提交或回退| E
    S -->|枚举回执| P & T & A
    E -->|只读结构快照| R
    O -->|视觉与闭剪撤回证据| R
    R --> D
```

---

## 三分钟快速上手

在完整源码目录中激活 Python 3.11+ 虚拟环境即可运行。**Windows 中文路径推荐使用 Python 3.13**；新版 `davinci teleop` 默认打开 `127.0.0.1` 本地浏览器工作台（无需 Tk 或额外 Web 依赖），如需连接 CoppeliaSim 实景交互，请另外安装 CoppeliaSim Edu 4.10 并设置 `COPPELIASIM_ROOT`（默认占用空闲端口 `25670` / `25690`）。

<table>
<tr>
<th width="50%">免仿真器 · 3 分钟离线体验</th>
<th width="50%">CoppeliaSim + Windows 交互采集</th>
</tr>
<tr>
<td valign="top"><pre>python -m pip install -e ".[dev,export]"
davinci doctor
davinci demo
davinci demo --all-scenarios</pre></td>
<td valign="top"><pre>python -m pip install -e ".[sim]"
davinci doctor
davinci teleop --record recordings
# 或双击 StartTeleop.cmd --record recordings</pre></td>
</tr>
</table>

### 统一 CLI 命令一览

| 命令 | 作用 | 是否需要仿真器 |
| --- | --- | :---: |
| `davinci doctor` | 检查 Python 版本、核心/可选依赖、4 臂 48 编码器、场景与 Lua 资产 | 否 |
| `davinci demo [--all-scenarios] [--record DIR]` | 运行 14 状态视觉切割演示（默认合成轨道，支持全部 8 种场景与录制） | 默认否 |
| `davinci learn {collect,train,eval,pipeline}` | 示范采集、零 `eval_*` 过滤切窗、NumPy 动作块策略训练与 `SafetyShield` 闭环评测 | 否 |
| `davinci teleop [--offline] [--ui {web,tk}] [--smoke] [--record DIR]` | 启动键盘双手遥操作工作台（默认浅色医疗极简 Web UI，可选 `--ui tk`；加 `--offline --smoke` 无窗口自检） | 可选 |
| `davinci replay <ep_dir> [--contact-sheet PNG] [--export-hdf5 H5] [--export-jsonl JSONL]` | 校验 SHA-256、打印动作/安全统计、生成缩略图拼图并导出 HDF5 / JSONL | 否 |
| `davinci bench report` | 只读核验 52 份 M7 封存回执与哈希，重建四策略配对对照表 | 否 |

```sh
# 零窗口录制并回放一集（固定按键序列故意在第 0 帧触发弱抓持否决，便于验证安全标注）
davinci teleop --offline --smoke --record samples
davinci replay samples/ep_0000 --contact-sheet samples/frames.png --export-hdf5 samples/demo.h5
davinci bench report
```

<details>
<summary>查看 v1.0.0 仓库目录结构（270 个跟踪文件）</summary>

```text
davinci-multiarm-rcm-simulation/
├── pyproject.toml           # 唯一包元数据与依赖定义（flit_core 构建，CLI: davinci）
├── StartTeleop.cmd          # Windows 一键启动 v1 遥操作控制台
├── davinci_rcm/             # 核心包（44 Python + 1 Lua）
│   ├── kinematics/          # 软件 RCM、6-DOF EndoWrist FK/IK、真实网格型号与能力校验
│   ├── sim/                 # SimBackend 抽象接口、Offline/Fake/CoppeliaBackend、transaction.lua
│   ├── safety/              # SafetyShield 事务护栏、TruthReadInControl 运行时隔离
│   ├── tissue/              # PBD 试片与双面接触/滑移监控、Lua 5.3/5.4 离线绑定
│   ├── perception/          # BasePerception、PerceptionResult（VALID/OCCLUDED/UNKNOWN）
│   ├── control/             # 14 状态 CutTaskFSM 与双钳自适应牵拉策略
│   ├── env/                 # MultiArmCutEnv（类 Gym 标准 API + 强制 SafetyShield）
│   ├── learning/            # 示范过滤切窗、ActionCodec、NumPy 动作块策略训练与护栏闭环评测
│   ├── teleop/              # 浅色极简本地 Web 工作台（兼容 --ui tk）、流式 NPZ、回放与导出
│   └── benchmark/           # EpisodeScorer 独立结构评分器、M7 封存回执核验
├── src/                     # 核心嵌入式 Lua 控制器、双面接触与 PBD 源码（12 文件）
├── scenes/                  # 4 个精选 .ttt 场景（主场景 + 内窥镜拾放 + 脚端对接 + 三臂对照）
├── config/                  # 运动学、碰撞、器械角色、任务阈值与 M7 协议配置（15 文件）
├── models/                  # 第三方网格、来源清单与许可证（完整保留 84 文件）
├── examples/                # 5 个独立可运行的入门示例脚本
├── tests/                   # 117 项离线单元测试（含 Lua 5.4、隐藏损伤反例与模仿学习闭环）
├── validation/task/m7_marked_hinge_v1/  # 52 份 M7 封存回执 JSON
└── docs/                    # 5 篇精品文档与精选图/视频素材
```

</details>

---

## 核心工程模块图文详解

### ① 软件 RCM、脚端对接与 6-DOF EndoWrist 运动学

腹腔镜器械可以沿杆轴进退或摆动，但器械杆经过腹壁的位置必须稳定在**远心运动点（RCM）**。控制器在每次动作前求解关节姿态并核验关节限位、RCM 漂移（≤0.5 mm）与网格碰撞；任何候选姿态发生碰撞即原子回退。器械能力也不再信任角色标签，而是基于腕部与双钳口中性网格匹配真实型号（如 `420179` 弯剪具备剪切能力，`420172`/`420093` 仅具备抓持/牵拉能力）。

| 早期三臂 RCM 运动学对照 | 脚端对接与人体解剖场景（BodyParts3D） |
| :---: | :---: |
| <img src="docs/rcm_preview.png" alt="三条器械杆分别绕各自固定穿刺点摆动" width="430"> | <img src="docs/foot_demo_240.png" alt="手术台脚端对接全身场景与体内器械杆位置" width="430"> |
| [观看三臂演示视频](docs/three_arm_rcm_demo.mp4) | [观看脚端对接演示视频](docs/foot_docking_rcm_demo.mp4)（24s / 481 步零碰撞回退） |

运行 [`examples/01_rcm_kinematics.py`](examples/01_rcm_kinematics.py) 可在离线环境验证四臂软件 RCM 误差（`< 1e-13 mm` 数值精度）、器械网格识别与 6-DOF EndoWrist 正逆解往返。

---

### ② 双面网格接触、滑移重抓与张力牵拉

试片看起来夹在钳口里，牵拉时却未必跟着走。项目通过 [`bilateral_contact_v1.lua`](src/tissue/bilateral_contact_v1.lua) 直接从两片钳口的三角网格计算双面受压点数、最深压缩深度与材料点滑移，并要求主/辅钳至少持续夹住 3 个节点才允许弯剪动作。抓持丢失时，一侧卸载退出、另一侧保持支撑，完成重抓后才恢复。

| 报警时片边仍在钳口内 | 重抓后材料贴合两侧齿面 |
| :---: | :---: |
| <img src="docs/bilateral_adaptive_v3/psm3_alarm_side.png" alt="右钳报警侧视图，双面受压点为 0" width="430"> | <img src="docs/bilateral_adaptive_v3/psm3_recovered_side.png" alt="右钳重抓恢复侧视图，持续受压点 17 个" width="430"> |
| PSM3 双面受压点 **0 个** | PSM3 持续受压点 **17 个**，最深 **3.681 mm** |

| 末刀准备位（三把器械协同撑开试片） | 双钳反馈牵拉期间的模型应变曲线 |
| :---: | :---: |
| <img src="docs/bilateral_adaptive_v3/08_before_9.png" alt="双钳撑开粉红色试片，弯剪位于中央切口准备末刀" width="430"> | <img src="docs/bilateral_tension_v1.png" alt="双钳反馈牵拉过程中的模型应变与牵拉位移曲线" width="430"> |
| [点此在浏览器交互回放 **H · 正向试拉纠偏 → PSM1 卸载退出 → PSM3 侧面**](https://krist21a.github.io/davinci-multiarm-rcm-simulation/) | *应变仅为仿真内部量，不代表实测组织受力* |

---

### ③ 14 状态视觉切割 FSM 与故障恢复

切口前缘会随牵拉与闭合不断形变。[`CutTaskFSM`](davinci_rcm/control/fsm.py) 保留原有 14 个枚举状态（12 个执行/恢复状态 + `DONE` / `FAILED` 终态），**仅消费 `PerceptionResult`（`VALID` / `OCCLUDED` / `UNKNOWN`）、编码器与枚举级安全信号**，在任何缺证据或拒答帧下都拒绝闭剪。

| 早期试片切割前后对照 | 持续遮挡暂停、主动调镜与恢复执行 |
| :---: | :---: |
| <img src="docs/tissue_cut_demo.png" alt="早期 PBD 试片切割前后外部与内窥镜对比" width="430"> | <img src="docs/fsm_full_occlusion_persistent.png" alt="灰球持续遮挡时状态机暂停并转动内窥镜恢复视野" width="430"> |
| PBD 约束断开记录切口，牵拉过载单独记录撕裂 | 灰球模拟持续遮挡，ECM 调整视野后重新定位并完成切割 |

`davinci demo --all-scenarios` 在离线合成轨道上跑通全部 8 种场景：

| 场景 | 终态 | 决策步数 | 切通长度 | 牵拉轮次 | 核实完成 | 说明 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| `nominal` | `DONE` | 32 | `9.0 / 9.0 mm` | 0 | ✅ | 标准四刀闭环 + 视觉确认 + 闭剪撤回 |
| `occlusion_transient` | `DONE` | 37 | `9.0 / 9.0 mm` | 0 | ✅ | 短时遮挡等待后自然恢复 |
| `occlusion_persistent` | `DONE` | 42 | `9.0 / 9.0 mm` | 0 | ✅ | 持续遮挡触发 ECM 调镜恢复 |
| `slip_regrasp` | `DONE` | 40 | `9.0 / 9.0 mm` | 0 | ✅ | 单侧抓持跌至预警线后停刀重抓 |
| `slip_handover` | `DONE` | 46 | `9.0 / 9.0 mm` | 0 | ✅ | 重抓失败后向对侧辅助臂交接 |
| `relax` | `DONE` | 41 | `9.0 / 9.0 mm` | 3 | ✅ | 常规松弛在 4×0.2 mm 预算内恢复 |
| **`relax_large`** | **`FAILED`** | **24** | **`3.0 / 9.0 mm`** | **4** | **❌ 预期** | 大幅松弛超预算，诚实返回 `retraction_exhausted` |
| `handover_tension` | `DONE` | 54 | `9.0 / 9.0 mm` | 3 | ✅ | 交接后再次出现松弛并成功恢复 |

---

### ④ 全新 v1 双手遥操作工作台与流式数据采集

`v1.0` 重新设计了键盘双手遥操作前端（[`davinci_rcm/teleop/web.py`](davinci_rcm/teleop/web.py) + [`web_ui.html`](davinci_rcm/teleop/web_ui.html)），弃用旧版深蓝+青绿配色，改为**浅色医疗极简（Light Clinical Minimalist）本地 Web 工作台**（零外部依赖，仅绑定 `127.0.0.1` 并附会话令牌；仍保留 `--ui tk` 备选）。雾白画布与纯白卡片突出独立评测进度、60 帧模型应变曲线、四臂编码器遥测与 `SafetyShield` 护栏事件流，深曜石圆角内窥镜视口还原粉红色组织与金属器械原色；快捷键收进右上角 `? 快捷键` 抽屉，并统一了 `davinci replay --contact-sheet` 拼图配色。

![全新的 v1 浅色医疗极简本地 Web 遥操作工作台：顶部状态与控制栏、深曜石内窥镜视口、右侧评测参考与应变曲线、四臂编码器遥测及 SafetyShield 护栏事件流](docs/media/teleop-console.png)

*上图为新版真实 `WebConsoleServer` 渲染的实拍截图（`1440×860`），视口内展示封存的 CoppeliaSim 三臂画面作为排版示例。实际录制落盘的 `obs_rgb` **不包含**任何瞄准框、叠字或评测分数；辅助臂仅读取归位标定、编码器与枚举级护栏信号。*

#### 键盘操作速查

| 区域 | 按键 | 功能 |
| --- | --- | --- |
| **左手 · PSM1** | `WASD` / `QE` / `F` / `G` / `R`·`T` | 平面平移 / 轴向进退 / 开合钳口 / 靠近参考点 / 外拉与回送 |
| **右手 · PSM2** | `IJKL` / `UO` / `H` | 平面平移 / 轴向进退 / 开合弯剪 |
| **辅助钳 · PSM3** | `0` / `1` / `2` / `3` | 停止 / 夹持 / 有限预算补拉 / 释放撤回 |
| **内窥镜 · ECM** | 方向键 / `4` / `5` / `6` | 手动调镜 / 跟随双手 / 跟随剪刀 / 回中固定 |
| **会话与显示** | `Space` / `Tab` / `Shift` / `F9` / `F5` / `V`·`C` | 运行·暂停 / 腕部切换 / 精细步进 / 录制开关 / 暂停后重置分集 / 标注·缩放 |

#### 流式录制 Schema 与零真值泄漏训练加载

[`TrajectoryRecorder`](davinci_rcm/teleop/recorder.py) 按列流式写入临时目录（内存占用与录制时长无关），关闭或 `F5` 重置时原子打包为 ZIP64 兼容的 `ep_NNNN/{meta.json, episode.npz}` 并计算 SHA-256。每帧保存原始 `obs_rgb`、`obs_depth_m`、`obs_qpos`（48 维）、`action`（24 维请求增量）、`action_applied`（逐臂提交掩码）、`segment_start`（暂停续录边界）、`safety_vetoed`/`safety_codes` 以及带 `eval_` 前缀的独立评分列。

```python
from davinci_rcm.teleop import load_training, read_episode, export_hdf5

# 训练加载器：校验 SHA-256，allow_pickle=False，物理上绝不打开 eval_* 或安全标签列
inputs = load_training("recordings/ep_0000")
# inputs.keys() -> {"obs_rgb", "obs_depth_m", "obs_qpos", "action"}

# 离线审核与筛选（排除被护栏拒绝的帧及跨暂停窗口的动作块）
meta, audit = read_episode("recordings/ep_0000")
accepted = ~audit["safety_vetoed"]
export_hdf5(["recordings/ep_0000"], "demos.h5")  # 兼容 ACT / robomimic 分组 HDF5
```

详见 [遥操作与示范数据协议](docs/TELEOP_AND_DATA.md) · 最小示例 [`examples/02_teleop_record.py`](examples/02_teleop_record.py)。

---

### ⑤ 具身智能标准环境 `MultiArmCutEnv` 与事务安全护栏

[`MultiArmCutEnv`](davinci_rcm/env/cut.py) 提供无需安装 Gymnasium 即可直接调用的 `reset / step / close` 接口，支持 `offline`、`fake` 与 `coppeliasim` 三个后端。每次 `step` 只接受一条绝对目标指令并强制经过 `SafetyShield`：

```python
from davinci_rcm.env import Action, JawAction, MultiArmCutEnv
from davinci_rcm.safety import TruthReadInControl, control_context

with MultiArmCutEnv(backend="offline", max_steps=4) as env:
    obs, info = env.reset(seed=42)
    with control_context():
        while True:
            q = dict(zip(env.encoder_names, obs.joint_positions, strict=True))
            if q["psm1_joint10"] > 0:
                action = JawAction("psm1", 0.0)
            elif q["psm3_joint10"] > 0:
                action = JawAction("psm3", 0.0)
            else:
                action = Action("ecm", (0.0, 0.0, 0.08))
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        # 在 control_context() 内读取结构评分必抛 TruthReadInControl
        try:
            env.score_episode()
        except TruthReadInControl:
            print("Scoring blocked inside control context.")

    # 离开控制域后，由独立评分器结算真实结构结果
    print(env.score_episode())
```

#### 单动作事务语义与隐藏损伤反例

| 发生阶段 | 后端行为 | 返回给策略的信号 |
| --- | --- | --- |
| 请求越界、不合法或缺读数 | 拒绝写入，物理时钟不动 | `reward=-1.0`，`action_applied` 全假 |
| 暂写后触发碰撞 / RCM 超限 | 原子恢复关节、试片、切割使能与接触缓存 | `reward=-1.0`，`rolled_back=True` |
| 检查点恢复失败或步后发生撕裂/过切/跌破抓持下限 | **不可逆锁止**，绝不伪装回退 | `terminated=True`，强制 `reset()` |

**如何证明在线接口没有偷传真值？** [`tests/test_env.py`](tests/test_env.py) 中的 `test_hidden_damage_changes_only_independent_outcome` 用完全相同的动作跑两次：第二次在每次闭剪后悄悄清空隐藏断边集合，保留相同的可见染色、RGB、深度与 48 维编码器。测试证实两回合在线返回的观测、奖励、`terminated` 与 `info`（除耗时外）**逐字节完全相同**，仅回合后的 `score_episode()` 准确分辨出 **9 mm 已核实** 与 **0 mm 未切通**。

详见 [具身环境与安全边界](docs/EMBODIED_ENV_AND_SAFETY.md) · 最小示例 [`examples/04_embodied_env_policy.py`](examples/04_embodied_env_policy.py)。

---

### ⑥ 端到端模仿学习闭环与 `SafetyShield` 护栏评测

[`davinci_rcm/learning/`](davinci_rcm/learning/) 在**零新增必需依赖**（纯 NumPy）下打通了 **“示范采集 → 过滤切窗 → 动作块策略训练 → 检查点 SHA-256 校验 → 护栏闭环评测”** 全链路。训练加载器严格只调用 `load_training()` 与只读 `safety_vetoed` / `segment_start` 掩码，物理上绝不打开 `eval_*` 列；单测通过拦截 `NpzFile.__getitem__` 验证零真值泄漏。

```sh
davinci learn pipeline
# 或直接运行独立示例：
python -B examples/05_imitation_policy.py
```

`4×12` 均值/最大值 RGB 空间池化 + `12` 帧可见性历史 + `48` 维编码器驱动双层 GELU MLP 动作块策略（`chunk_size=4`，步 0 加权防多模态分支模糊）。在 CPU 上 `1.46 s` 完成训练（`loss 1.6702 → 0.0053`，`raw=108 → kept=56 windows`），闭环实测结果如下：

| 策略 | 场景 | 步数 | 切通长度 | 过切 | 撕裂 | 护栏拦截 | 核实完成 | 说明 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `fsm_expert` | `nominal` | 32 | `9.0/9.0` | `0.0` | 0 | 0 | ✅ | 规则专家对照 |
| `fsm_expert` | `occlusion_transient` | 37 | `9.0/9.0` | `0.0` | 0 | 0 | ✅ | 短时遮挡等待恢复 |
| `fsm_expert` | `occlusion_persistent` | 42 | `9.0/9.0` | `0.0` | 0 | 0 | ✅ | 持续遮挡主动调镜 |
| `fsm_expert` | `relax_large` | 24 | `3.0/9.0` | `0.0` | 0 | 0 | ❌ | `retraction_exhausted`（内部支持信号） |
| **`chunk_policy`** | **`nominal`** | **15** | **`9.0/9.0`** | **`0.0`** | **0** | **0** | **✅** | 独立核实完成 |
| **`chunk_policy`** | **`occlusion_transient`** | **18** | **`9.0/9.0`** | **`0.0`** | **0** | **0** | **✅** | 黑帧等待后自动续切 |
| **`chunk_policy`** | **`occlusion_persistent`** | **23** | **`9.0/9.0`** | **`0.0`** | **0** | **0** | **✅** | 持续遮挡后主动调镜 |
| `chunk_policy` | `relax_large` | 15 | `9.0/9.0` | `0.0` | 0 | 0 | ✅* | *注：见下方诚实边界* |
| **`policy+ood`** | **`nominal`（噪声 2.5）** | **40** | **`0.0/9.0`** | **`0.0`** | **0** | **40** | **❌** | 护栏拦截 40/40，零撕裂零过切 |

> *诚实边界*：`relax_large` 中的软性张力回松（`median_strain=0.01`）在 `MultiArmCutEnv` 纯传感接口中不可观测，且在简化离线夹具中不是 `SafetyShield` 硬拒止项，因此 `chunk_policy` 直接切完并不代表学会了张力补偿。

详见 [`examples/05_imitation_policy.py`](examples/05_imitation_policy.py) · [具身环境与安全边界](docs/EMBODIED_ENV_AND_SAFETY.md)。

---

## 研究发现、阴性结果与真实物理边界

> **材料切通、相机确认、安全撤回，是三个必须分别检验的问题。**

### M5–M7 · 联合主动控制并未提高配对完成率

![M5 有标记试片的正常剪切、遮挡恢复与九毫米视觉终点核验](docs/m5_v4_hinge_closed_loop_v3_overview.png)

有标记基准 M7 在 13 个区块中各运行四种策略（共 52 回合），同一区块共享初态与扰动。`davinci bench report` 直接从 [`validation/task/m7_marked_hinge_v1/`](validation/task/m7_marked_hinge_v1/) 封存回执逐份校验 SHA-256 并重建下表：

| 工况 | 全固定 `fixed` | 仅调镜 `view` | 仅牵拉 `pull` | 联合 `both` |
| --- | :---: | :---: | :---: | :---: |
| 标称（基线核验） | 1/1 | 1/1 | 1/1 | 1/1 |
| 视角偏置 | 3/3 | 2/3 | 3/3 | 2/3 |
| 移动遮挡 | 0/3 | 0/3 | 0/3 | 0/3 |
| 大幅松弛 | 0/3 | 0/3 | 0/3 | 0/3 |
| 持续遮挡 | 0/3 | 0/3 | 0/3 | 0/3 |
| **合计** | **4/13** | **3/13** | **4/13** | **3/13** |

总计 **14/52** 核实完成。剔除标称区块后，在 12 个扰动配对中，联合策略相对全固定为 **0 胜 / 11 平 / 1 负**（9 对双方皆败，2 对双方皆成）。唯一负例发生在第 11 区块视角偏置，适合用于检验重放工具是否忠实保留失败。

---

### Phase 4 · 无标记素面试片视觉判停与视野边界

去除印刷标记与定位球后，真正的难点在于：**暗红侧壁在半切与全断中同时可见**，且现场工作视角还必须同时看到支撑区与远边。

| 进刀前：素面试片与张开弯剪 | 半切窗口：仍有斜向残余连接 | 全断窗口：两侧目标行完全分离 |
| :---: | :---: | :---: |
| <img src="docs/media/phase4_plain/open.png" alt="无标记素面试片与张开弯剪" width="275"> | <img src="docs/media/phase4_plain/partial.png" alt="半切窗口中可见暗红侧壁和残余连接" width="275"> | <img src="docs/media/phase4_plain/complete.png" alt="全断窗口中两侧目标行完全分离" width="275"> |

在 4.6 v16 开发闭环中，四条复用初态轨迹全部完成四刀切割、视觉判停、闭剪撤回与释放（16/16 准确闭剪）。下图展示第二刀后相机发生偏移时，内窥镜自主调整三次使偏移从 **66.2 → 34.9 → 4.5 → 0.0 px** 后重新确认并续切：

| 第一刀 · 3 行 | 第二刀 · 5 行 | 第三刀 · 7 行 | 第四刀 · 9 行 |
| :---: | :---: | :---: | :---: |
| <img src="docs/media/phase4_v16/cut-1.png" alt="第一刀切开前三行" width="210"> | <img src="docs/media/phase4_v16/cut-2.png" alt="第二刀切开前五行" width="210"> | <img src="docs/media/phase4_v16/cut-3.png" alt="相机恢复后第三刀切开七行" width="210"> | <img src="docs/media/phase4_v16/cut-4.png" alt="第四刀九行完整切通" width="210"> |
| 6 / 18 条连接 | 10 / 18 条连接 | 14 / 18 条连接 | 18 / 18 条连接 |

- **4.5 第三轮离线资格**：300 组机械条件、1,600 条轨迹，半切拦截 **1,200/1,200**，全断识别 **400/400**（395 个候选达标、5 个保守判未知）。
- **4.7 扰动与视野边界**：对称大幅回松 **2/4** 完成撤回释放（共享同一种机械初态）；非对称回松最大滑移降至 `0.0952 mm`，但因**右钳抓持区在全部 212 帧中不可见**，双次确认恢复仍为 **0/4**；调镜后第三刀 `v2` 仅 1/4 实际推进至 14/18（偏镜组远边跨度 351 px < 360 px）。**继续减小滑移并不能补回被遮挡的证据。** `Q6` 与 `Q7` 独立新批次尚未启动。

<details>
<summary>为什么场景里有人体，切割实验却使用独立试片？（M3 解剖可达性边界）</summary>

<p align="center">
  <img src="docs/feasibility_prostate_access_wrist.png" alt="保留膀胱与不同腕部弯折条件下的前列腺侧方目标可达性对照" width="680">
</p>

在保留膀胱的前提下，即使考虑腕部弯折，受测前列腺侧方目标仍无三臂同时可达解；模拟刚体牵开膀胱后也未通过完整几何检查。因此本项目保留人体场景用于对接、穿刺点与可达性研究，将切割与视觉算法研究诚实限定在非解剖 PBD 试片上。用户签署的门控 [`config/task/fascia_benchmark.json`](config/task/fascia_benchmark.json) 保持 `blocked`。

</details>

---

## 文档、示例与科研归档

| 精品文档 | 独立示例脚本（无需 CoppeliaSim） |
| --- | --- |
| [快速开始与环境配置](docs/QUICKSTART.md) | [示例运行说明](examples/README.md) |
| [系统架构、48 维编码器与后端扩展](docs/ARCHITECTURE.md) | [01 · 四臂 RCM 与 6-DOF 腕部正逆解](examples/01_rcm_kinematics.py) |
| [遥操作台与示范数据协议](docs/TELEOP_AND_DATA.md) | [02 · 无窗口录制并核验一集](examples/02_teleop_record.py) |
| [具身环境、安全护栏与隐藏损伤反例](docs/EMBODIED_ENV_AND_SAFETY.md) | [03 · 运行 14 状态视觉切割 FSM](examples/03_fsm_autonomous_cut.py) |
| [研究证据、阴性结果与复核路径](docs/RESEARCH_FINDINGS.md) | [04 · 策略循环、护栏拦截与独立结算](examples/04_embodied_env_policy.py) |
| | [05 · 端到端模仿学习与护栏闭环评测](examples/05_imitation_policy.py) |

### 科研归档与开放数据

- 完整科研历史（含 3,200+ 版本化实验脚本、1,200+ 验证目录、旧版 `check-replay` 与未运行的 `phase4_field_bite_v3`）永久固定在分支 [`archive/research-2026`](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/tree/archive/research-2026) 与标签 [`research-archive-2026`](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/tree/research-archive-2026)（均指向 `1f5da80f`）。
- 历史预览版本：[v0.9.0](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/v0.9.0)（有标记离线重放） · [v0.10.0](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/v0.10.0)（双面接触、独立保留组与 HTML 回放附件）。
- 公开回放数据集：[Zenodo v1（DOI: 10.5281/zenodo.25055325）](https://doi.org/10.5281/zenodo.25055325)，由 Krist Abra 以 CC BY 4.0 发布（覆盖有标记 M7 与 M5-v4/M6 原始数组，不含无标记权重或模拟器日志）。

---

## 来源与许可

- 本仓库代码、机器人本体 CAD 与原始持针钳按 [MIT License](LICENSE) 发布；第三方资产保留各自原许可。
- **解剖模型**：[BodyParts3D](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html)，© The Database Center for Life Science，[CC BY 4.0](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html)。从官方 `isa_BP3D_4.0_obj_99.zip` 筛选器官与体表模型，完成单位换算、体位与分腿姿态调整（[来源记录](models/anatomy/source_patient_manifest.json)）。
- **器械与套管网格**：[`jhu-dvrk/dvrk_model`](models/meshes/instrument/dvrk/SOURCE.json)（[MIT](models/meshes/instrument/dvrk/LICENSE)）与 [`jhu-dvrk/dvrk-cannulas`](models/meshes/cannula/dvrk/SOURCE.json)（[MIT](models/meshes/cannula/dvrk/LICENSE)）。
- **关节限位数值**：参考 [`jhu-dvrk/sawIntuitiveResearchKit`](https://github.com/jhu-dvrk/sawIntuitiveResearchKit)（cisst License），仅引用数值参数，未复制源码。
