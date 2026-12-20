# 达芬奇式四臂机器人 · 无标记视觉自主切割仿真

[English](README.en.md) · [逐刀实录](#四刀切开九行) · [扰动实验](#大幅回松后发生了什么) · [研究代码](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/tree/phase4-markerless) · [快速开始](#第一次使用) · [开放数据](https://doi.org/10.5281/zenodo.25055325)

**没有印刷标尺和刀尖定位球，机器人如何判断还要剪多远？**

在 CoppeliaSim 中，两把钳子拉住素面试片，剪刀臂根据内窥镜的彩色与深度图像进刀。每次闭剪后，内窥镜臂从广角和近景复核切口。第十六版的 **4/4 条开发轨迹**均完成四刀切割、视觉判停、闭剪撤回和双钳释放。

| 四臂仿真平台 | 内窥镜工作视角 |
| :---: | :---: |
| <img src="docs/overview_si_instruments.png" alt="三条 PSM 器械臂与一条 ECM 内窥镜臂的整体布置" width="640"> | <img src="docs/media/phase4_plain/open.png" alt="无人工标记工作视野，左侧钳口保持抓持，右侧剪刀张开进刀" width="560"> |
| PSM1 和 PSM3 牵拉，PSM2 剪切，ECM 取景 | [工作视野原图窗口](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/bf3cab448021e9c74f1337bf6d940930233ea25a/docs/media/phase4_plain/windows.json) · 可见钳口、刀刃和试片边缘 |

**2026 年 12 月 20 日 · 开发进展**　[Phase 4.6 第十六版](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/bf3cab448021e9c74f1337bf6d940930233ea25a/docs/PHASE4_MARKERLESS_zh.md#调镜续切第十六版)的 16 次闭剪全部准确，两条偏镜轨迹都自主调镜并续切。另一次[大幅回松实验](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/bf3cab448021e9c74f1337bf6d940930233ea25a/docs/PHASE4_RESEARCH_COMPARISON_zh.md#大幅回松后末刀返回的四轨核验)中，两条切断全部目标连接，四条均未获准撤回。两组均使用非解剖仿真试片，结果只适用于所列开发工况。

## 四刀切开九行

下面四张图来自**同一条偏镜轨迹**。每张都是一次闭剪后的原始近景，点击可以放大。观察粉色试片中央的缺口，第二刀之后视角曾被外部扰动。

| 第一刀 · 3 行 | 第二刀 · 5 行 | 第三刀 · 7 行 | 第四刀 · 9 行 |
| :---: | :---: | :---: | :---: |
| ![第一刀切开前三行](docs/media/phase4_v16/cut-1.png) | ![第二刀后切口达到第五行](docs/media/phase4_v16/cut-2.png) | ![相机恢复后第三刀达到第七行](docs/media/phase4_v16/cut-3.png) | ![第四刀后九行完整切通](docs/media/phase4_v16/cut-4.png) |
| 6 / 18 条连接 | 10 / 18 条连接 | 14 / 18 条连接 | 18 / 18 条连接 |

**相机如何找回切口？** 这条 0.1 mm 导轨轨迹中，第二刀后的画面偏移了 66.2 像素。视觉反馈驱动内窥镜调整三次，偏移依次降至 **34.9 → 4.5 → 0.0 像素**。两张新近景确认切口仍在第五行，机器人随后继续第三刀。

| 第十六版的四条轨迹 | 独立核验结果 |
| --- | --- |
| 全流程 | **4/4** 完成视觉判停、闭剪撤回和双钳释放，共 2,328 个仿真步 |
| 切割精度 | **16/16** 次闭剪准确，偏切 0 次。四条轨迹各切断全部 18 条中央连接 |
| 双钳抓持 | **136/136** 次支撑检查通过。监测期间，每侧最深接触点的深度均不低于 2.72 mm |
| 相机恢复 | 两条偏镜轨迹各自主调镜 3 次，两条对照轨迹未调镜 |
| 200 ms 性能对照 | 双视角处理 20/20 达标，耗时 70–182 ms。计入采集和相机往返后为 0/20，耗时 244–472 ms |

[实验方案](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/bf3cab448021e9c74f1337bf6d940930233ea25a/config/task/phase4_visual_resume_v16.json) · [控制器](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/bf3cab448021e9c74f1337bf6d940930233ea25a/scripts/task/run_phase4_visual_resume_v16.py) · [逐轨评分](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/bf3cab448021e9c74f1337bf6d940930233ea25a/validation/task/phase4_visual_resume_v16/resume/scores.json) · [结果汇总](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/bf3cab448021e9c74f1337bf6d940930233ea25a/validation/task/phase4_visual_resume_v16/resume/summary.json) · [图像来源](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/bf3cab448021e9c74f1337bf6d940930233ea25a/validation/task/phase4_visual_resume_v16/lock.json)

<details>
<summary>这四张图能证明什么？</summary>

图像来自 `phase4_visual_resume_v16 / probe_1_0` 的四次窄角复核，在仿真时间 19.55、24.75、30.25、35.45 秒采集。对应文件为 `sweep/01_park_narrow.npz` 至 `04_park_narrow.npz`。这里展示的是[原图浏览器](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/bf3cab448021e9c74f1337bf6d940930233ea25a/scripts/analysis/phase4_resume_gallery.py)导出的 RGB 画面，未叠加定位信息。

行数是独立核对的切割进度。控制器从带噪 RGB-D 画面估计刀刃与切口位置，关节编码器和机械保护可以否决动作。采集结束后先独立复读并封存视觉预测，再用仿真结构连接验证切断范围。撤回与释放由动作记录核验。

初始抓持和上料采用预设程序。四种机械初态沿用此前开发条件，不能据此估计新工况的成功率。完整原始轨迹与模型不在仓库内。

</details>

## 大幅回松后发生了什么

在 Phase 4.7 中，第二刀后向仿真施加大幅回松扰动。机器人需要恢复两侧支撑才能续切。下图按实际执行顺序比较两批独立记录，菱形标出第一次未通过的检查。

![第十六版四条均完成。大幅回松后两条在第二刀后停止，另两条切到九行却未通过终点复核](docs/media/phase4_v16/outcomes.svg)

- **两条停在第五行。** 0.5 mm 导轨组的两路观测出现冲突，0.1 mm 导轨组在主动回拉后触发过拉保护。两条都没有执行第三刀。
- **两条切到第九行。** 1.5 mm 导轨组和无导轨组均切断 18/18 条中央连接，广角相机却无法可靠确认切口末端。两条都停在第 692 步，剪刀未撤回，双钳未释放。

这批实际仿真中，12 次闭剪都切准了，**完整任务仍为 0/4**。[逐轨停机记录](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/bf3cab448021e9c74f1337bf6d940930233ea25a/validation/task/phase4_passive_resume_v1/dual/scores.json) · [物理核验](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/bf3cab448021e9c74f1337bf6d940930233ea25a/validation/task/phase4_passive_resume_v1/recovery/summary.json) · [大幅回松结果](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/bf3cab448021e9c74f1337bf6d940930233ea25a/validation/task/phase4_passive_resume_v1/dual/summary.json)

### 最后一条连接有多难辨认

| 仍有斜向连接 | 目标行完全切开 |
| :---: | :---: |
| ![半切样本，切口底部留有斜向连接](docs/media/phase4_plain/partial.png) | ![全断样本，切口底部两侧已经分离](docs/media/phase4_plain/complete.png) |

观察缺口最深处的暗红色侧壁。这两张[早期光学对照图](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/bf3cab448021e9c74f1337bf6d940930233ea25a/docs/media/phase4_plain/windows.json)采用相同窗口。试片厚度形成的侧壁在两种状态下都可见，单凭颜色很难判断是否还连着。

对 60 组存档画面做了 [1,020 次光学对照](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/bf3cab448021e9c74f1337bf6d940930233ea25a/validation/task/phase4_distal_diagnosis_v1/summary.json)后，我们用末刀前的图像标定侧壁宽度，并结合统一的曝光响应重新估计切口终点。下表比较同一批 **97 张存档画面**。

| 离线指标 | 原方案 | 新方案 |
| --- | ---: | ---: |
| 全断图中识别终点，且估计区间覆盖 9 mm | 45/47 | **47/47** |
| 有独立近景的全断图中，广角与近景判断一致 | 41/43 | **43/43** |
| 残余连接图误放行 | 0/5 | 0/5 |
| 较早切口图误放行 | 0/45 | 0/45 |

新方案补回了两次漏判，已判为全断的样本平均绝对误差从约 0.015 mm 增至 0.061 mm。两组纳入计算的样本分别为 45 张和 47 张。**离线结果不计入实际完成率**，仍需从抓持开始重跑并独立核验撤回和释放。

[对照方案](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/bf3cab448021e9c74f1337bf6d940930233ea25a/validation/task/phase4_rim_transfer_v1/start.json) · [五种方法的评分](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/bf3cab448021e9c74f1337bf6d940930233ea25a/validation/task/phase4_rim_transfer_v1/summary.json) · [测距实现](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/bf3cab448021e9c74f1337bf6d940930233ea25a/scripts/vision/phase4_rim_transfer.py) · [研究对照与失败记录](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/bf3cab448021e9c74f1337bf6d940930233ea25a/docs/PHASE4_RESEARCH_COMPARISON_zh.md)

## 从双钳抓持到自主判停

| 研究阶段 | 已验证的能力 | 适用范围 |
| --- | --- | --- |
| [Phase 2 · 双钳接触](docs/BILATERAL_DEMO_V2_zh.md) | 钳口双面接触，双钳牵拉与三臂剪切在 8 个已知工况复现 | [新机械条件](docs/BILATERAL_HOLDOUT_V1_zh.md)中 2/4 完成，另测的[有标记视觉闭环](docs/PHASE2_VISUAL_zh.md)通过 6/6 |
| [Phase 3 · 有标记协同](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/bf3cab448021e9c74f1337bf6d940930233ea25a/docs/PHASE3_CLOSED_LOOP_zh.md) | 视觉引导四刀、判停、撤回与释放，4/4 完成 | 两种初态，固定与反馈牵拉各 2/2 |
| [Phase 4.5 · 无标记识别](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/bf3cab448021e9c74f1337bf6d940930233ea25a/validation/task/phase4_projected_qualification_v3/summary.json) | 1,200 个半切全部拦截，400 个全断均识别，其中 395 个满足终点候选条件 | 四档共用 300 组机械条件，只评估识别能力 |
| [Phase 4.6–4.7 · 无标记闭环](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/bf3cab448021e9c74f1337bf6d940930233ea25a/docs/PHASE4_MARKERLESS_zh.md) | 已完成指定工况下的自主切割，正在验证扰动后的恢复 | 后续需验证双钳独立牵拉、实体遮挡及 Q6、Q7 新批次 |

## 第一次使用

[有标记演示视频 · 34 秒](docs/media/marked-four-arm-replay.mp4) · [三臂回放](docs/BILATERAL_DEMO_V2_zh.md) · [安装与架构](docs/GETTING_STARTED.md) · [研究预览说明](docs/RELEASE_0_10_0.md) · [技术报告](docs/TECHNICAL_REPORT_V0_zh.md)

**选择版本。** [开发分支](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/tree/phase4-markerless)包含上面的无标记控制器和评分记录。[v0.10.0 研究预览版](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/v0.10.0)保留早期基线。下载该版本的 `three-arm-replay.html` 并用浏览器打开，即可从侧面和片边检查双钳，无需安装模拟器。

在包含 `scripts/project.py` 的版本根目录打开 PowerShell。以下示例假定 `python` 指向 Python 3.13。若已有项目虚拟环境，可将 `python` 换成 `.\.venv\Scripts\python.exe`。

```powershell
python -B scripts/project.py check-replay
python -B scripts/project.py report
```

这两条命令用于核对历史 M7 有标记基线，仅使用标准库和仓库文件。第一条核对评分器依赖及回执，第二条重建 52 条记录的结果表。两者均不启动模拟器。预期联合策略相对全固定为 0 胜、11 平、1 负。

| 目的 | 入口 | 所需环境 |
| --- | --- | --- |
| 查看场景 | 打开 [主场景](scenes/davinci_si_articulated_verified.ttt) | CoppeliaSim Edu 4.10 |
| 安装或检查离线依赖 | `python -B scripts/project.py setup` | Python 3.13，新环境需联网或有缓存 |
| 运行离线回归 | `python -B scripts/project.py test` | 锁定依赖和 Lua 5.4，缺失数据会单独标明 |
| 从图像和结构记录复核第 11 组 | `python -B scripts/project.py score --block 11` | [M7 数据包及恢复步骤](docs/GETTING_STARTED.md#replay) |

若本机需要独立的模拟器设置目录，使用 [本机配置模板](project.example.toml) 和 `sim-python` 入口。直接修改旧脚本会使冻结的 SHA-256 校验失败。可按[路线图](docs/DEVELOPMENT_ROADMAP_zh.md)查阅研究阶段，最新开发结果见[无标记实验记录](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/bf3cab448021e9c74f1337bf6d940930233ea25a/docs/PHASE4_MARKERLESS_zh.md)。

<details>
<summary>早期技术报告、回放范围与失败记录</summary>

**技术报告 v0：** [冻结基线、逐项证据与最短复现路径](docs/TECHNICAL_REPORT_V0_zh.md)。报告分别给出有标记任务完成率、策略接口的轨迹一致性，以及无标记检测未过门的原因。

**3.2 技术报告补遗：** [为什么首槽到达 9 mm 并撤回，却不算核实完成](docs/TECHNICAL_REPORT_PHASE32_ADDENDUM_zh.md)。附从 Git 内回执复核结果的命令。另见[七帧误差分解：为什么只有 `024_work` 超限](docs/PHASE32_LATE_ERROR_AUDIT_zh.md)。

**3.2 原始帧重放：** [七帧最小包的使用说明](docs/PHASE32_LATE_ERROR_REPLAY_zh.md)与[14 个 NPZ 的 SHA-256 清单](config/data/phase32_late_error_replay_v1.json)。[干净检出核验](validation/task/phase32_late_error_replay_check_v1.json)从这 14 个文件逐字节重现了七帧分量表。这是本地包，尚无公开下载地址，不属于旧 Zenodo v1。

**3.1 主动调镜（仅有标记）：** [旧失败证据与研究草案](docs/PHASE31_MARKED_VIEW_DRAFT_zh.md)。V1 两步提议器的[离线预检](validation/task/phase31_v1_optical_screen/decision.json)为 `V1_NOT_QUALIFIED`：七个登记输入均未产生过门提议，未启动现场轨迹。 [为何不启动 V2/V3](docs/TECHNICAL_REPORT_V0_zh.md#phase31-offline-closeout)。

**3.2 大幅松弛：** [旧回合](docs/PHASE32_RELAX_EVIDENCE_zh.md)与[离线指令筛查](validation/task/phase32_third_pull_screen_v1/decision.json)均保留。[新开发批](docs/PHASE32_TRACTION_DEV_V1_zh.md)首槽实际执行了较小的第三次牵拉，读到 `TARGET(9)` 并闭钳撤回，但后段工作视角误差超过冻结上限，未获核实完成。汇总器报错后封停为 `INCOMPLETE`；余五槽未启动。

</details>

## 历史基线与复现

<details>
<summary>有标记基线 · M5、M6、M7 的判停结果与策略对照</summary>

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

</details>

<details>
<summary>早期无标记 Q3 为什么未通过</summary>

开发评估先锁定 RGB-D 预测，再打开独立结构标签。第 9 行的 **128 个半切终态没有误发目标证书**，但这不等于检测头能可靠识别半切：在 `0.0005 m` 导轨档，**2/32 个半切被检测头明确判为全断**，两次都是另一道冻结光学判据拦住了签发。同一档还有 9 个全断回合的未切参考被拒读；全断只识别出 **23/32**，低于要求的 **26/32**。`UNKNOWN` 不算识别正确，也不授权补闭合。[Q3 协议](config/learn/s2q3_development_read_v1.json) · [开发判定](validation/task/markerless_stage2_v1/s2q3_development_read_v1/decision.json)

现有证据也不支持放宽入口门限。在 11 对已释放的训练／标定参考中，没有一对在距入口中心 2 像素以内同时具备足够的留出深度观测，无法据此判断中心平面预测是否准确。[入口留出验证](validation/task/markerless_stage2_v1/s2q3_entry_near_v1/decision.json) 的结论是 `NEAR_COVERAGE_LIMITED`，不是修订版通过。

原 Q3 的失败结论保留。后续 Phase 4 的测试片、评估批次和分母另行报告。[早期封存](docs/MARKERLESS_STAGE1_CLOSEOUT_zh.md) · [Q 路线与备选条件](docs/S2C_Q_PLAN.md)

</details>

## 系统和研究边界

- **机械臂分工：** PSM1 主牵拉，PSM2 持剪刀切割，PSM3 辅助牵拉，ECM 提供内窥镜 RGB-D。软件 RCM（远心运动点）、EndoWrist、关节限位与碰撞检查约束动作。[运动学与护栏](docs/SI_KINEMATICS_AND_SAFETY_zh.md)
- **视觉和评分分离：** 工作视角定位器械与材料，闭钳复核视角读取终点；看见刀尖或达到某个机械位置，不等于看见材料已经切断。结构真值用于独立评分及规定的保护性否决，不代替视觉终点证据。
- **非临床：** 测试片不是人体组织；PBD 应变是模型量，不是测得的组织受力。M3 解剖定位仍受阻，场景中的人体网格不证明切割位置具有解剖意义。[路线图与定位限制](docs/DEVELOPMENT_ROADMAP_zh.md)

<details>
<summary>复现实验、原始数据与离线回归</summary>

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

早期数据清单所列的 9,609 个 Git 外原始文件的逐文件哈希见 [raw_data_manifest_v1.json](config/data/raw_data_manifest_v1.json)；有标记 M7 和 M5-v4/M6 的重放包已作为 [Zenodo 数据集 v1（DOI: 10.5281/zenodo.25055325）](https://doi.org/10.5281/zenodo.25055325) 公开发布，作者 Krist Abra，数据许可 CC BY 4.0；不含无标记模型或模拟器日志。另有 4 项测试读取冻结路径 `F:/davinci_m5_learn` 下的外部构建产物，不在数据包内，其他机器上仍会跳过。

**公开下载实测：** 匿名下载 M7 包后，整包 SHA-256 和 1,694 个成员的哈希全部匹配。在干净的 `ba90bf1` 检出中只恢复第 11 区块的 146 个文件，重评分得到全固定、仅牵拉完成，仅调镜、联合策略未完成，与四份封存回执一致。[公开重放核验记录](validation/task/marked_bench_zenodo_public_replay_v1.json)。这不是重新运行全部 52 条轨迹，也未测试 M5-v4/M6 包的公开下载。

[工程与场景搭建笔记](docs/DETAILS_zh.md) · [M5 光学终点演进](docs/M5_ENDPOINT.md) · [RGB-D 切缝分割实验](docs/VISIBLE_SLIT_TRAINING_zh.md)

</details>

## 数据来源与署名

- **解剖模型**：BodyParts3D, © The Database Center for Life Science, licensed under **CC Attribution 4.0 International**（[许可声明](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html) · [官方下载](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html)）。从官方 `isa_BP3D_4.0_obj_99.zip` 筛选器官与体表模型，完成单位换算、体位调整及分腿姿态处理。
- **器械网格**：[`jhu-dvrk/dvrk_model`](https://github.com/jhu-dvrk/dvrk_model)（MIT License，副本见 [`models/meshes/instrument/dvrk/LICENSE`](models/meshes/instrument/dvrk/LICENSE)）。
- **套管模型**：[`jhu-dvrk/dvrk-cannulas`](https://github.com/jhu-dvrk/dvrk-cannulas)（MIT License，副本见 [`models/meshes/cannula/dvrk/LICENSE`](models/meshes/cannula/dvrk/LICENSE)）。
- **器械关节限位数值**：[`jhu-dvrk/sawIntuitiveResearchKit`](https://github.com/jhu-dvrk/sawIntuitiveResearchKit)（cisst License，仅引用数值参数，未复制源码）。
- **机器人本体 CAD 与原始持针钳**：项目作者提供，与本仓库代码一起以 MIT License 发布（见 [LICENSE](LICENSE)）。
- **许可范围**：上述第三方资产保留各自原许可；仓库其余代码与资产以 MIT License 发布。
