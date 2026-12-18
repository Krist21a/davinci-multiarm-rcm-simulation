# 达芬奇式多臂机器人：视觉停刀与协同切割仿真基准

[English](README.en.md) · [三臂回放](docs/BILATERAL_DEMO_V2_zh.md) · [34 秒双语演示](docs/media/marked-four-arm-replay.mp4) · [安装与架构](docs/GETTING_STARTED.md) · [研究预览说明](docs/RELEASE_0_10_0.md) · [技术报告](docs/TECHNICAL_REPORT_V0_zh.md) · [开放数据](https://doi.org/10.5281/zenodo.25055325)

在非解剖 PBD 测试片上，剪刀能否仅凭内窥镜图像判断切到了哪里？另外两条机械臂调节牵拉、内窥镜主动改变视角，能否让更多回合完成？本项目用 **CoppeliaSim Edu 4.10** 将这两个问题分开检验：控制器用当前光学证据决定是否继续，独立评分器再用测试片的结构边表核实切割终点。

**研究预览版的结论**　有标记方案已在指定试件上完成视觉停刀。主动调镜与牵拉的组合没有提高该轮配对完成率。原无标记 Q3 开发评估未通过，Q4 尚未启动。以下开发试验单独报告，仅适用于指定的非解剖仿真试片。

**无标记开发进展**　[Phase 4.6 第十六版](docs/PHASE4_MARKERLESS_zh.md#调镜续切第十六版)首次在同一批次完成 **4/4** 条无标记自主切割轨迹。试片无印刷标记，剪刀无可见定位球。两条偏镜轨迹均自主调镜并续切。16 次闭剪全部准确，四条均完成闭剪撤回与双钳释放。[独立评分](validation/task/phase4_visual_resume_v16/resume/summary.json)仅覆盖四个重复机械条件，尚未进入 Q6、Q7。

**有标记对照**　[Phase 3 九行闭环](docs/PHASE3_CLOSED_LOOP_zh.md)在两种有标记试片准备条件下通过 4/4。双钳持续抓持，剪刀由视觉引导连续剪切并自主判停，闭合撤回后双钳释放。固定组和反馈组各通过 2/2。

![三条 PSM 器械臂和一条 ECM 内窥镜臂的场景总览](docs/overview_si_instruments.png)

## 第一次使用

复现本版请使用 [v0.10.0 研究预览版](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/v0.10.0)。下载其中的 `three-arm-replay.html`，用浏览器打开即可从侧面和片边检查双钳，不需要安装仿真器。

- [双钳牵拉和三臂剪切](docs/BILATERAL_DEMO_V2_zh.md)在 8 个已知工况全部复现。[4 个新工况](docs/BILATERAL_HOLDOUT_V1_zh.md)中有 2 个因 PSM3 跟随不足在预载阶段停止。
- [有标记视觉闭环](docs/PHASE2_VISUAL_zh.md)另用印刷试片，覆盖 6、7、8 mm 后段观测。接入限位修正后，6 个开发工况全部通过。两项仿真分别验证，当前没有在双面接触模型中实现同一套视觉闭环。

在包含 `scripts/project.py` 的版本根目录打开 PowerShell。以下示例假定 `python` 指向 Python 3.13。若已有项目虚拟环境，可将 `python` 换成 `.\.venv\Scripts\python.exe`。

```powershell
python -B scripts/project.py check-replay
python -B scripts/project.py report
```

这两条命令仅使用标准库和仓库文件。第一条核对评分器依赖及回执，第二条重建 52 条记录的结果表。两者均不启动模拟器。预期联合策略相对全固定为 0 胜、11 平、1 负。

| 目的 | 入口 | 所需环境 |
| --- | --- | --- |
| 查看场景 | 打开 [主场景](scenes/davinci_si_articulated_verified.ttt) | CoppeliaSim Edu 4.10 |
| 安装或检查离线依赖 | `python -B scripts/project.py setup` | Python 3.13，新环境需联网或有缓存 |
| 运行离线回归 | `python -B scripts/project.py test` | 锁定依赖和 Lua 5.4，缺失数据会单独标明 |
| 从图像和结构记录复核第 11 组 | `python -B scripts/project.py score --block 11` | [M7 数据包及恢复步骤](docs/GETTING_STARTED.md#replay) |

若本机需要独立的模拟器设置目录，使用 [本机配置模板](project.example.toml) 和 `sim-python` 入口。直接修改旧脚本会使冻结的 SHA-256 校验失败。研究进展以本页及[路线图](docs/DEVELOPMENT_ROADMAP_zh.md)为准。

<details>
<summary>近期实验记录与重放范围</summary>

**技术报告 v0：** [冻结基线、逐项证据与最短复现路径](docs/TECHNICAL_REPORT_V0_zh.md)。报告分别给出有标记任务完成率、策略接口的轨迹一致性，以及无标记检测未过门的原因。

**3.2 技术报告补遗：** [为什么首槽到达 9 mm 并撤回，却不算核实完成](docs/TECHNICAL_REPORT_PHASE32_ADDENDUM_zh.md)。附从 Git 内回执复核结果的命令。另见[七帧误差分解：为什么只有 `024_work` 超限](docs/PHASE32_LATE_ERROR_AUDIT_zh.md)。

**3.2 原始帧重放：** [七帧最小包的使用说明](docs/PHASE32_LATE_ERROR_REPLAY_zh.md)与[14 个 NPZ 的 SHA-256 清单](config/data/phase32_late_error_replay_v1.json)。[干净检出核验](validation/task/phase32_late_error_replay_check_v1.json)从这 14 个文件逐字节重现了七帧分量表。这是本地包，尚无公开下载地址，不属于旧 Zenodo v1。

**3.1 主动调镜（仅有标记）：** [旧失败证据与研究草案](docs/PHASE31_MARKED_VIEW_DRAFT_zh.md)。V1 两步提议器的[离线预检](validation/task/phase31_v1_optical_screen/decision.json)为 `V1_NOT_QUALIFIED`：七个登记输入均未产生过门提议，未启动现场轨迹。 [为何不启动 V2/V3](docs/TECHNICAL_REPORT_V0_zh.md#phase31-offline-closeout)。

**3.2 大幅松弛：** [旧回合](docs/PHASE32_RELAX_EVIDENCE_zh.md)与[离线指令筛查](validation/task/phase32_third_pull_screen_v1/decision.json)均保留。[新开发批](docs/PHASE32_TRACTION_DEV_V1_zh.md)首槽实际执行了较小的第三次牵拉，读到 `TARGET(9)` 并闭钳撤回，但后段工作视角误差超过冻结上限，未获核实完成。汇总器报错后封停为 `INCOMPLETE`；余五槽未启动。

</details>

## 有标记基线：停刀与协同是两个结果

**M5-v4：5/5 个预注册工况完成。** 在横向铰链导轨试件上，标称、0.5 mm 深度噪声、短时遮挡、松弛、滑脱重抓五种工况都由视觉读到 `TARGET(9)`，随后闭钳撤回。独立边表确认连续切开长度、最远完整损伤和最远局部损伤均为 9 mm，撤回没有新增损伤。[闭环报告](docs/M5_V4_HINGE_CLOSED_LOOP_V3.md) · [封存回执](validation/task/m5_v4_hinge_closed_loop_v3/completion.json)

**M6：规则基线封存，不是五工况验收通过。** v2 通过标称和视角偏置；v3 通过标称和大幅松弛，其中 `relax_large` 实际触发三次双臂光学比例牵拉，取得 `TARGET(9)` 并闭钳撤回。持续遮挡和移动遮挡都停在 5 mm，未通过。三个通过工况分布在两个版本，不合并成单一控制器的成绩。[M6 冻结记录与复现入口](docs/M6_HINGE_DEV.md)

**M7：52/52 条轨迹已评分，不等于 52 次任务成功。** 一个无扰动区块核对四种策略的起点；其余 12 个扰动区块各用同一初态和扰动比较四种策略。表中分子只计算取得视觉终点、结构确认 9 mm 且闭钳撤回的回合。

| 工况 | 全固定 | 仅主动调镜 | 仅主动牵拉 | 两者都启用 |
| --- | ---: | ---: | ---: | ---: |
| 无扰动（基线核验） | 1/1 | 1/1 | 1/1 | 1/1 |
| 视角偏置 | 3/3 | 2/3 | 3/3 | 2/3 |
| 大幅松弛 | 0/3 | 0/3 | 0/3 | 0/3 |
| 持续遮挡 | 0/3 | 0/3 | 0/3 | 0/3 |
| 移动遮挡 | 0/3 | 0/3 | 0/3 | 0/3 |

在 12 个扰动区块中，联合策略对全固定是 **0 胜、11 平、1 负**。松弛时主动牵拉曾使切割达到 9 mm，但没有终点回执、未获准撤回，仍计失败。全部 14 次目标签发经边表核实，无误签。三个种子改变的是同一试件上的扰动幅度；这次比较不构成 M6/M7 正式验收。[配对协议](config/task/m7_marked_hinge_v1.json) · [逐区块判定](validation/task/m7_marked_hinge_v1/decision.json) · [独立核验](validation/task/m7_marked_hinge_v1/audit.json) · [结果解读](docs/M7_MARKED_HINGE_V1.md)

## 无标记感知：Q3 为什么没有通过

开发评估先锁定 RGB-D 预测，再打开独立结构标签。第 9 行的 **128 个半切终态没有误发目标证书**，但这不等于检测头能可靠识别半切：在 `0.0005 m` 导轨档，**2/32 个半切被检测头明确判为全断**，两次都是另一道冻结光学判据拦住了签发。同一档还有 9 个全断回合的未切参考被拒读；全断只识别出 **23/32**，低于要求的 **26/32**。`UNKNOWN` 不算识别正确，也不授权补闭合。[Q3 协议](config/learn/s2q3_development_read_v1.json) · [开发判定](validation/task/markerless_stage2_v1/s2q3_development_read_v1/decision.json)

现有证据也不支持放宽入口门限。在 11 对已释放的训练／标定参考中，没有一对在距入口中心 2 像素以内同时具备足够的留出深度观测，无法据此判断中心平面预测是否准确。[入口留出验证](validation/task/markerless_stage2_v1/s2q3_entry_near_v1/decision.json) 的结论是 `NEAR_COVERAGE_LIMITED`，不是修订版通过。

**[Phase 4 无标记自主切割](docs/PHASE4_MARKERLESS_zh.md)**　初期试验由机械瞄准，后续试验用带噪 RGB-D 画面定位刀刃和切口，并复核进度。控制器沿用关节编码器和机械保护，仿真节点和断边只供独立评分。四个重复机械工况的开发结果不计入正式验收。[相机画面](docs/PHASE4_MARKERLESS_zh.md#实际相机画面) · [研究对照](docs/PHASE4_RESEARCH_COMPARISON_zh.md) · [Q 路线与备选条件](docs/S2C_Q_PLAN.md)

## 系统和研究边界

- **机械臂分工：** PSM1 主牵拉，PSM2 持剪刀切割，PSM3 辅助牵拉，ECM 提供内窥镜 RGB-D。软件 RCM（远心运动点）、EndoWrist、关节限位与碰撞检查约束动作。[运动学与护栏](docs/SI_KINEMATICS_AND_SAFETY_zh.md)
- **视觉和评分分离：** 工作视角定位器械与材料，闭钳复核视角读取终点；看见刀尖或达到某个机械位置，不等于看见材料已经切断。结构真值用于独立评分及规定的保护性否决，不代替视觉终点证据。
- **非临床：** 测试片不是人体组织；PBD 应变是模型量，不是测得的组织受力。M3 解剖定位仍受阻，场景中的人体网格不证明切割位置具有解剖意义。[路线图与定位限制](docs/DEVELOPMENT_ROADMAP_zh.md)

## 快速开始与复现边界

**看场景。** 用 CoppeliaSim Edu 4.10 打开[已核验的主场景](scenes/davinci_si_articulated_verified.ttt)并播放，无需 Python。此操作预览机械臂与场景，不会重现上表的实验。

**查结论。** Git 内的协议、判定 JSON 和核验报告足以查阅注册工况、分母和失败原因。重新计算逐帧光学判定则需要对应版本的原始 RGB-D、评分侧文件及所需模型；哈希清单不是这些数据的副本。参见 [M7 回放文件清单](validation/task/m7_marked_hinge_v1/replay_files.json) 和 [Q1–Q3 归档索引](validation/task/markerless_stage2_v1/markerless_q1_q3_archive_v1.json)。不要在原有输出目录上重跑，也不要把噪声重采样计作新机械回合。

**第 2 阶段统一入口（离线）。** `.\.venv\Scripts\python.exe -B scripts/bench.py report` 从 Git 中 52 份经 SHA-256 绑定的封存回执重新汇总 M7 表，不读取原始图像。`score --block 11` 则用冻结评分器从该区块的原始帧和独立边表重算四种策略，保留失败。这两个命令都不启动仿真器。[命令、外部路径映射与 Zenodo 重放包说明](docs/MARKED_BENCH_V1.md)。

**全固定策略接口 v1（已封停）。** 13 个登记区块中只启动了标称区块。现场闭环完成 9 mm 后，比较器报错，批次按规则封停为 `INCOMPLETE`。事后核验确认标称轨迹和评分回执与冻结记录一致；其余 12 个扰动区块未运行，不据此判定全固定接口通过。[批次判定](validation/task/marked_fixed_identity_v1/decision.json) · [标称轨迹核验](validation/task/marked_fixed_identity_v1/nominal_offline_audit.json)

**全固定策略接口 v2（独立工程确认）。** 不改策略、评分器或停机门槛，按原顺序新运行 13 条全固定轨迹。13/13 的记录轨迹和独立评分回执均与冻结基线一致；这不是 13 次任务成功。标称及三条视角偏置在 9 mm 完成（4/13）；六条遮挡和三条大幅松弛在 5 mm 闭钳拒绝（9/13）。[v2 判定](validation/task/marked_fixed_identity_v2/decision.json) · [证据清单](validation/task/marked_fixed_identity_v2/evidence_manifest.json)。这不改变历史 M7 的四策略对照结果。

**跑离线回归。** 已配置的 Windows 环境使用 Python 3.13；精确依赖见 [requirements-lock.txt](requirements-lock.txt)。Lua 相关测试需要 Lua 5.4：本机可用 CoppeliaSim 的 `lua.dll`，否则用 `LUA_LIBRARY` 指向任一 Lua 5.4 动态库。以下 PowerShell 命令使用新文件名，避免覆盖封存报告；离线回归不等于重新运行 M7。缺少原始数据包或外部构建产物的测试会注明原因并跳过，不计为通过；加 `--require-data` 则缺少数据包文件即失败，加 `--require-external` 则缺少外部构建产物即失败。[GitHub Actions](.github/workflows/offline-suite.yml) 在每次推送时运行同一套件。

```powershell
$id = [guid]::NewGuid().ToString('N')
.\.venv\Scripts\python.exe -B scripts/tests/run_offline_suite.py --out "validation/safety/regressions_$id.json"
```

**取离线回归数据。** 从 [data-offline-regression-v1](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/data-offline-regression-v1) 下载 `offline-regression-v1.zip`（53 个文件，SHA-256 `5e2fa2ee…e055`），在仓库根目录解压，先校验再运行：

```powershell
.\.venv\Scripts\python.exe scripts/data/verify_raw_bundle.py --manifest config/data/raw_data_manifest_v1.json --bundle offline-regression --require-complete
.\.venv\Scripts\python.exe -B scripts/tests/run_offline_suite.py --require-data --out "validation/safety/regressions_$id.json"
```

全部 9,609 个 Git 外原始文件的逐文件哈希见 [raw_data_manifest_v1.json](config/data/raw_data_manifest_v1.json)；有标记 M7 和 M5-v4/M6 的重放包已作为 [Zenodo 数据集 v1（DOI: 10.5281/zenodo.25055325）](https://doi.org/10.5281/zenodo.25055325) 公开发布，作者 Krist Abra，数据许可 CC BY 4.0；不含无标记模型或模拟器日志。另有 4 项测试读取冻结路径 `F:/davinci_m5_learn` 下的外部构建产物，不在数据包内，其他机器上仍会跳过。

**公开下载实测：** 匿名下载 M7 包后，整包 SHA-256 和 1,694 个成员的哈希全部匹配。在干净的 `ba90bf1` 检出中只恢复第 11 区块的 146 个文件，重评分得到全固定、仅牵拉完成，仅调镜、联合策略未完成，与四份封存回执一致。[公开重放核验记录](validation/task/marked_bench_zenodo_public_replay_v1.json)。这不是重新运行全部 52 条轨迹，也未测试 M5-v4/M6 包的公开下载。

[工程与场景搭建笔记](docs/DETAILS_zh.md) · [M5 光学终点演进](docs/M5_ENDPOINT.md) · [RGB-D 切缝分割实验](docs/VISIBLE_SLIT_TRAINING_zh.md)

## 数据来源与署名

- **解剖模型**：BodyParts3D, © The Database Center for Life Science, licensed under **CC Attribution 4.0 International**（[许可声明](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html) · [官方下载](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html)）。从官方 `isa_BP3D_4.0_obj_99.zip` 筛选器官与体表模型，完成单位换算、体位调整及分腿姿态处理。
- **器械网格**：[`jhu-dvrk/dvrk_model`](https://github.com/jhu-dvrk/dvrk_model)（MIT License，副本见 [`models/meshes/instrument/dvrk/LICENSE`](models/meshes/instrument/dvrk/LICENSE)）。
- **套管模型**：[`jhu-dvrk/dvrk-cannulas`](https://github.com/jhu-dvrk/dvrk-cannulas)（MIT License，副本见 [`models/meshes/cannula/dvrk/LICENSE`](models/meshes/cannula/dvrk/LICENSE)）。
- **器械关节限位数值**：[`jhu-dvrk/sawIntuitiveResearchKit`](https://github.com/jhu-dvrk/sawIntuitiveResearchKit)（cisst License，仅引用数值参数，未复制源码）。
- **机器人本体 CAD 与原始持针钳**：项目作者提供，与本仓库代码一起以 MIT License 发布（见 [LICENSE](LICENSE)）。
- **许可范围**：上述第三方资产保留各自原许可；仓库其余代码与资产以 MIT License 发布。
