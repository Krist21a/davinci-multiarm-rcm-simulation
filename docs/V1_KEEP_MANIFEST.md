# v1.0.0 保留资产清单（Step 1 审核稿）

基线为 `research-archive-2026`（`1f5da80f`）。清单针对工程仓库，Python 包目前只安装 `davinci_rcm`。下列场景、Lua 和配置仍在源码树中，尚未打入 wheel。Step 1 不移动、不改写、不删除旧文件。清单外文件也须等到 Step 6 核对引用后再决定去留。

## 1. 四个核心场景

| 仓库路径 | 保留用途 | SHA-256 前 12 位 |
| --- | --- | --- |
| `scenes/davinci_si_articulated_verified.ttt` | 默认主场景。三条器械臂、ECM、独立腕关节。供任务、遥操作和基准对照 | `8bff1b9e5af8` |
| `scenes/davinci_endoscope_task.ttt` | ECM 视觉拾放和器械场景的构建基底 | `df4b711f9881` |
| `scenes/davinci_foot_docking_rcm.ttt` | 脚端对接、RCM 与碰撞检查，内窥镜场景的构建基底 | `a48f396f319a` |
| `scenes/davinci_three_arm_rcm.ttt` | 早期无人体三臂 RCM 对照，使用独立的旧版 RCM 配置 | `834ef47a3f45` |

[场景常量](../scripts/build/simtools.py)和[旧场景说明](DETAILS_zh.md)给出了选择依据。`scenes/davinci_si_instruments.ttt` 是第五个受 Git 管理的场景。[器械安装](../scripts/build/install_instruments.py)会生成它，[腕部升级](../scripts/build/upgrade_si_articulation.py)仍读取它。迁移期保留，待构建链能复现后再决定是否仅放入科研归档。

## 2. 核心 Lua 源文件

路径相对于 `src/`。四个场景及试片共保留以下 14 个文件。内嵌脚本与可编辑源文件分别保留，以便核对场景内的实际控制逻辑。

| 功能 | 文件 |
| --- | --- |
| 脚端对接与场景面板 | `rcm_controller.lua`、`rcm_guarded_embedded.lua`、`rcm_panel.lua`、`patient_panel.lua` |
| 原始三臂场景 | `legacy/rcm_controller.lua`、`legacy/rcm_controller_embedded.lua`、`legacy/rcm_panel.lua` |
| 三条 PSM 与 ECM 的控制和面板 | `endoscope/rcm_controller.lua`、`endoscope/rcm_panel.lua` |
| 器械能力检查与腕部关节 | `instruments/capability_guard.lua`、`instruments/articulation.lua` |
| 可切割 PBD 试片 | `tissue/tissue.lua` |
| 双面接触、滑移和切缘 | `tissue/bilateral_contact_v1.lua`、`tissue/bilateral_cut_rim_v1.lua` |

[腕部构建脚本](../scripts/build/articulation.py)按内窥镜控制器、器械能力检查、腕部关节、试片的顺序拼接 Lua。双面接触和切缘模块由对应实验另行加载，不能假定所有场景已经内嵌。

另保留两份被冻结基准引用的 Lua，即 `tissue/cell_certificate_print.lua` 与 `tissue/m5_v4_transverse_hinge_v1.lua`。二者不进入通用控制接口。`src/rcm_controller_embedded.lua` 与 `src/rcm_guarded_embedded.lua` 当前逐字节一致，前者列为去重候选。旧回放仍可能读取 `src/tissue/legacy/tissue_v1.lua`，迁移前保留原路径。

## 3. 核心配置

路径相对于 `config/`。同名的 RCM 和碰撞配置按场景分开，避免用三臂配置驱动四臂场景。

| 用途 | 文件 |
| --- | --- |
| 对接、关节初值与布置 | `rcm_config.json`、`home_joint_positions.json`、`collision_pairs.json`、`registered_plan.json` |
| 原始三臂场景 | `legacy_rcm_config.json` |
| 内窥镜场景与拾放 | `endoscope/rcm_config.json`、`endoscope/collision_pairs.json`、`endoscope/endoscope.json`、`endoscope/ecm_plan.json`、`endoscope/task.json` |
| 器械场景与入路 | `instruments/roles.json`、`instruments/rcm_config.json`、`instruments/collision_pairs.json`、`instruments/access.json`、`instruments/port_plan.json` |
| 器械几何识别 | `instruments/420172.json`、`instruments/420179.json`、`instruments/420093.json`、`instruments/420006.json`、`instruments/legacy_lnd.json` |
| 任务阈值、预算及解剖门禁 | `task/cut_task.json`、`task/fascia_benchmark.json` |
| 双面接触演示和视觉参考 | `task/bilateral_demo_v2.json`、`task/m5b_protocol.json`、`perception/m5a_amendment_v6.json` |
| M7 复现入口与数据清单 | `task/m7_marked_hinge_v1.json`、`task/m6_hinge_support_v3.json`、`data/raw_data_manifest_v1.json`、`data/offline_regression_data_v1.json`、`data/external_data_inventory_v1.json` |

[角色配置](../config/instruments/roles.json)指定 PSM1 用 420172、PSM2 用 420179、PSM3 用 420093。420006 和 legacy_lnd 仍在[几何识别候选集](../scripts/build/instrument_guard.py)里。保留候选模型、几何文件、来源记录与许可证，禁止仅凭角色标签授予能力。

## 4. 迁移期间必须能追溯的依赖

- **演示**。保留 [demo v2](../scripts/task/run_bilateral_demo_v2.py) 到 v1、motion 和 contact 的旧脚本链，以及 `config/task/bilateral_*.json` 的 21 份协议。v2 记录了前版摘要，单独复制一份 JSON 无法复现旧演示。
- **M7**。以 [M7 协议](../config/task/m7_marked_hinge_v1.json) 的 `implementations` 和 [M6 注册记录](../validation/task/m6_hinge_support_v3/registration.json) 的 `sources` 为精确清单。后者列出 254 个输入，包含 26 份配置、7 份几何文件、2 份 Lua 和 1 个场景。保留其原路径和字节，连同 [M7 回执与交付清单](../validation/task/m7_marked_hinge_v1/)、[评分器](../scripts/analysis/marked_bench_replay.py) 和 [旧入口](../scripts/project.py)。迁移验收需要 `check-replay` 通过 195 项源码与配置检查，`report` 仍能读取 52 份回执。两项检查均不覆盖全部原始数组。
- **Zenodo**。保留[清单派生器](../scripts/data/zenodo_replay_manifest.py)、[公开回放核验记录](../validation/task/marked_bench_zenodo_public_replay_v1.json)、[复现步骤](GETTING_STARTED.md#replay)和 DOI [10.5281/zenodo.25055325](https://zenodo.org/records/25055325)。原始数组继续按哈希取用。不得为了通过回归重写锁定值。
- **研究历史**。Phase 3、Phase 4 的实验分支、未运行的 `phase4_field_bite_v3`、旧版规则与失败记录仍随科研归档保留。大文件与空目录依赖 Step 0 配套 ZIP。当前清单不授权删除原始数据、改动签署门禁或启动任何实验。

## 5. 新包的控制与评分边界

1. 研究对象是非解剖 PBD 试片。PBD 应变不代表实测组织力。M3 解剖定位仍受阻，不作临床安全宣称。
2. 冻结的 `cut_task.json` 中 `cut.control_source` 默认为 `truth`，旧[遥操作练习](TELEOP_zh.md)也读取模型节点。保留它们用于对照。新控制器只接收相机 RGB-D 和关节编码器观测，禁止把旧默认值或模型读数接入策略。
3. `SimBackend.observe()` 只声明 `rgb`、`depth_m`、`joint_positions` 三个字段。后续 `MultiArmCutEnv` 的动作必须经过 `SafetyShield`。结构断边和仿真真值仅供独立评分器读取，禁止经观测、奖励或 `info` 回流。违规读取应触发 `TruthReadInControl`。Step 1 仅预留接口和异常类型，尚未实现运行时拦截。
4. [旧版 CutTaskFSM](../scripts/task/cut_fsm.py) 的枚举实际含 14 个值（含 `DONE` 和 `FAILED`）。规划为 13 个状态时，须先明确状态映射和失败退出语义。本次不合并状态。
