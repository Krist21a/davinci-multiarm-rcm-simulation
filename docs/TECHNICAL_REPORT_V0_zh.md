# 视觉停刀、协同收益与轨迹复现：多臂切割仿真基准技术报告 v0

代码与结果快照：[研究分支提交 `07fff50`](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/tree/07fff50e423cfee9e034e53f43c5da750038d6ea) · 有标记重放数据：[Zenodo v1](https://doi.org/10.5281/zenodo.25055325) · [本报告离线核验回执](../validation/task/phase2_report_v0_check.json)

## 摘要

本基准分别检验三件事：控制器能否从内窥镜图像判断何时停刀；调镜和牵拉能否让更多扰动回合完成；改用策略接口后，同一控制器能否保持原轨迹。答案并不相同。在指定的有标记铰链试件上，M5-v4 完成了全部五个登记工况。M7 的联合策略相对全固定，在十二个扰动配对中 **0 胜、11 平、1 负**，没有显示完成率收益。此后新接口重现了全部十三条全固定轨迹，其中仅四条完成；另外九条按原样停机，也是复现成功。独立的无标记开发评估未通过 Q3，不能用来替代有标记基线。本报告整理既有证据，没有采集新轨迹。

## 试件、控制与评分

在 CoppeliaSim Edu 4.10 的非解剖 PBD 测试片上，PSM1 和 PSM3 分别负责主、辅牵拉，PSM2 持剪，ECM 提供 RGB-D。软件远心点、关节限位、碰撞检查和状态机限制可执行的动作。[系统运动学及护栏](SI_KINEMATICS_AND_SAFETY_zh.md)

有标记方案用工作视角定位器械和材料，用闭钳复核视角读取终点。机械监视器可否决动作，但不能用结构边表或模型应变替视觉签发终点；不同曝光的证据也不能拼作一次闭合许可。对于 M7，**完成**要求新鲜的主复核 `TARGET(9)`、独立结构评分与 9 mm 终点一致，并闭钳撤回至就绪位、撤回不产生新增损伤。仅留下一个 9 mm 的结构切口不算完成。本报告沿用封存的试件、阈值、预算和评分器，所有失败保留。[M5 闭环规则](M5_V4_HINGE_CLOSED_LOOP_V3.md) · [M7 配对协议](../config/task/m7_marked_hinge_v1.json)

## 冻结基线

| 问题与统计单位 | 冻结结果 | 直接证据 |
| --- | --- | --- |
| M5-v4：每个登记工况能否视觉停刀？ | 5/5。标称、0.5 mm 深度噪声、短时遮挡、松弛、滑脱重抓均读到 `TARGET(9)` 并闭钳撤回；边表确认连续切开、最远完整及局部损伤均为 9 mm。 | [矩阵](../validation/task/m5_v4_hinge_closed_loop_v3/matrix.json) · [完成回执](../validation/task/m5_v4_hinge_closed_loop_v3/completion.json) |
| M6 v2：规则协调器是否通过各自门槛？ | 2/5：标称和视角偏置通过。大幅松弛虽达到 9 mm，却未实际触发要求的牵拉反馈；持续和移动遮挡均停在 5 mm。 | [v2 矩阵](../validation/task/m6_hinge_dev_v2/matrix.json) |
| M6 v3：修订后的支撑读数能否驱动牵拉？ | 2/2：只登记了标称和大幅松弛。后者实际触发三次双臂牵拉并完成。**不能**把 v2 的视角偏置和 v3 的松弛合并成一套控制器的成绩，两类遮挡也未被后续探针解决。 | [v3 矩阵](../validation/task/m6_hinge_support_v3/matrix.json) · [规则基线封存](M6_HINGE_DEV.md) |
| M7：启用联合策略是否比全固定完成更多配对？ | 52/52 个策略回合均有评分；只在 12 个扰动区块上比较胜负。联合对全固定为 0 胜、11 平、1 负。 | [逐区块判定](../validation/task/m7_marked_hinge_v1/decision.json) · [独立核验](../validation/task/m7_marked_hinge_v1/audit.json) |
| 接口 v2：替换策略入口后，全固定是否改变行为？ | 13/13 条记录轨迹和归一化评分回执一致；其中仅 4/13 完成。它检验工程等价性，不是第五种策略，也不是增加了 13 个独立试件。 | [v2 判定](../validation/task/marked_fixed_identity_v2/decision.json) · [证据清单](../validation/task/marked_fixed_identity_v2/evidence_manifest.json) |

### M7 配对结果

每格为「独立核实完成数 / 已评分数」。每个区块内四种策略共享初态与扰动。标称区块核验起点，不纳入胜负；三个种子改变同一机械试件的扰动幅度及分配顺序，不代表三个独立机械家族。[Git 回执重算表](../validation/task/phase2_report_v0_check.json) · [逐工况解释](M7_MARKED_HINGE_V1.md)

| 工况 | 全固定 | 仅调镜 | 仅牵拉 | 联合 |
| --- | ---: | ---: | ---: | ---: |
| 标称（不入配对统计） | 1/1 | 1/1 | 1/1 | 1/1 |
| 视角偏置 | 3/3 | 2/3 | 3/3 | 2/3 |
| 大幅松弛 | 0/3 | 0/3 | 0/3 | 0/3 |
| 持续遮挡 | 0/3 | 0/3 | 0/3 | 0/3 |
| 移动遮挡 | 0/3 | 0/3 | 0/3 | 0/3 |

十一平不等于十一对都成功：其中九对是双方均未完成。唯一的负例是视角偏置第 11 区块，全固定和仅牵拉完成，仅调镜和联合未完成。它因此适合演示评分器能否保留失败，却不适合估计新种子的成功率。大幅松弛时，主动牵拉曾使结构切口达到 9 mm，但没有取得终点回执；两类遮挡下四种策略均停在 5 mm。全批实际签发的 14 个目标均获边表核实，无误签。这是对已签发目标的核查，不是未见场景的风险上界。[判定与失败原因](../validation/task/m7_marked_hinge_v1/audit.json)

### 为什么 13/13 一致，而只完成 4/13？

工程比较的分母是冻结基线的 **13 条全固定轨迹**，判据不是 `DONE`。v1 在标称回合完成后因 RPC 客户端覆盖比较器的同名函数而封停，登记结论仍为 `INCOMPLETE`；事后只读核验只支持标称轨迹一致，不能补计其余区块。[v1 原判定](../validation/task/marked_fixed_identity_v1/decision.json) · [标称核验](../validation/task/marked_fixed_identity_v1/nominal_offline_audit.json)

v2 单独登记，沿用同一策略、比较器和安全门槛；先把接口调用计数落盘，再比较。逐条完整运行记录只排除新生成的运行 UUID；评分回执单独校验原始运行文件的哈希，并排除运行文件哈希和专用进程 PID 这类每次执行必变的标识。没有把数值容差放宽到“足够接近”。标称和三个视角偏置回合在 9 mm 完成；六次遮挡因需调镜、三次大幅松弛因需牵拉恢复，均在 5 mm 闭钳拒绝。接口正确重现这九次拒绝，因而是 **13 次匹配，4 次任务完成**。新采集的 v2 数组仍在本地，不属于既有 Zenodo 数据集；Git 发布了比较所依据的回执与哈希。[v2 协议](../config/task/marked_fixed_identity_v2.json) · [v2 判定](../validation/task/marked_fixed_identity_v2/decision.json)

## 单独的无标记结论

Q3 是旧试件上的**开发评估**，不是在线切割。预测先锁定，再打开结构标签。第 9 行四档合计 128 个半切终态，组合判据没有误发目标证书。但在 `0.0005 m` 导轨档，检测头把 **2/32** 个半切明确判为全断；同档全断只识别出 **23/32**，低于登记的 **26/32**。另一道判据拦住错误签发，并不能抵消检测头未过门；`UNKNOWN` 既不算认对，也不许可再闭合。结论保留为 `Q3_DEVELOPMENT_CRITERIA_NOT_MET`，不进入 Q4。[Q3 协议](../config/learn/s2q3_development_read_v1.json) · [分层计数与判定](../validation/task/markerless_stage2_v1/s2q3_development_read_v1/decision.json)

入口深度留出核验中，11 对参考在中心附近没有一对具备足够观测，因此不能确定中心预测对错，更不能借此放宽门槛。P2 仅是待机械筛查的备选试件，不是已批准的替代基准；这条线不改变有标记 M6/M7 的评分。[入口核验](../validation/task/markerless_stage2_v1/s2q3_entry_near_v1/decision.json) · [后续放行条件](S2C_Q_PLAN.md)

## 最短复现路径（Windows PowerShell，不启动模拟器）

**只复核上表：** 在新目录检出报告所用的代码，指定已安装的 Python 3.13.5 解释器。此命令只需标准库；它校验交付清单和 52 份封存回执，不读原始图像。显式指定路径可避免 Windows 的 `py` 启动器或 `PATH` 选错解释器。

```powershell
git clone --branch system-p0-baseline https://github.com/Krist21a/davinci-multiarm-rcm-simulation.git davinci-report-v0
if ($LASTEXITCODE -ne 0) { throw 'Choose a fresh clone directory' }
Set-Location davinci-report-v0 -ErrorAction Stop
git switch --detach 07fff50e423cfee9e034e53f43c5da750038d6ea
if ($LASTEXITCODE -ne 0) { throw 'Could not pin the code revision' }
$basePython = Read-Host 'Absolute path to the Python 3.13.5 python.exe (no quotes)'
& $basePython -B scripts/bench.py report
```

预期 `scored_slots: 52`，`disturbed_both_vs_fixed` 为 `win: 0, tie: 11, loss: 1`。同一干净检出若尚无 NPZ，要求逐帧评分应因缺文件报错，不能用回执冒充原始帧重放。

**从原始数据重评分一个区块：** 从 [Zenodo 公开记录](https://zenodo.org/records/25055325) 下载 `m7-marked-replay-public-v1.zip` 及同名 `.sha256` 到同一目录，不需要 M5-v4/M6 包、F 盘或模拟器。在上述干净检出中安装[锁定依赖](../requirements-lock.txt)，仅向无旧采集文件的检出解压：

```powershell
& $basePython -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed' }
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-lock.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
$data = Read-Host 'Directory containing the downloaded M7 ZIP and .sha256'
$zip = Join-Path $data 'm7-marked-replay-public-v1.zip'
$pin = 'b9a5d5e45c2337e8e98accd51ea1c2f3e767f0f7d644be141cfe18f209f16e5e'
$sidecar = ((Get-Content -LiteralPath "$zip.sha256" -Raw).Trim() -split '\s+')[0]
if ($sidecar -ne $pin -or (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $pin) { throw 'Wrong archive' }
$manifest = Join-Path $env:TEMP ("marked-replay-" + [guid]::NewGuid() + ".json")
& $py -B scripts/data/zenodo_replay_manifest.py --out $manifest
if ($LASTEXITCODE -ne 0) { throw 'Manifest derivation failed' }
if (Get-ChildItem validation/task/m7_marked_hinge_v1 -Recurse -Filter *.npz | Select-Object -First 1) { throw 'Use a fresh checkout without M7 arrays' }
& $py -B -m zipfile -e $zip .
if ($LASTEXITCODE -ne 0) { throw 'Extraction failed' }
& $py -B scripts/data/verify_raw_bundle.py --manifest $manifest --bundle m7-marked-replay-public --require-complete
if ($LASTEXITCODE -ne 0) { throw 'Incomplete or changed M7 files' }
& $py -B scripts/bench.py score --block 11
```

预期 `matched_all_four_receipts: true`；`verified_done` 中 `fixed`、`pull` 为真，`view`、`both` 为假。命令退出码为零表示**重放与回执一致**，并不要求四种策略都完成。不要为复核此表调用现场 `run fixed-identity*`，也不要在历史输出目录重新采集。

## 发布前检查与适用范围

- **本次实测：** 在 `07fff50` 的干净检出、零个 M7 NPZ 的起点重算主表，验证缺数据时明确失败。随后使用[先前匿名下载并留存的公开 ZIP](../validation/task/marked_bench_zenodo_public_replay_v1.json)，核对整包 SHA-256、全部 1,694 个成员，再从原始数据重评分第 11 区块。复用了已装依赖的 Python 3.13.5 环境；本次未重新下载 ZIP、重做整机安装、重放其他 12 个区块或测试 M5-v4/M6 包的公开下载。[本次核验回执](../validation/task/phase2_report_v0_check.json)
- **CI 的含义：** [该代码提交的 Windows 离线 CI](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/actions/runs/48708980417) 成功：877 项，6 项跳过，0 失败、0 错误。CI 不是实景复现，也不是对本报告后续编辑的远端测试。`--require-data` 与 `--require-external` 分别要求原始回归数据和外部构建产物；不是复核 M7 主表的前置条件。[运行模式说明](MARKED_BENCH_V1.md)
- **引用与许可：** Krist Abra (2026), *Marked hinge RGB-D and scorer sidecars for the da Vinci-style multi-arm simulation benchmark*, v1, Zenodo, [DOI: 10.5281/zenodo.25055325](https://doi.org/10.5281/zenodo.25055325)，数据许可 CC BY 4.0。代码使用 [MIT](../LICENSE)，第三方资产沿用各自许可。DOI 指向有标记数据，不是本报告、无标记模型或整套运行环境的 DOI。
- **发布判断：** 可以引用上述冻结结果及其离线复现材料；本报告不将整个项目标为 `v1.0-rc`。经现场验证的是单一试件上的全固定接口，不是任意插件或新策略。PBD 应变不是测得的组织力，场景不证明解剖定位、组织保护或临床安全。第 2 阶段的这份报告不签署任何实验门槛，也不启动第 3、4 阶段；新问题仍须先登记硬上限、停止条件和结论。

<a id="phase31-offline-closeout"></a>

## 后记：3.1 遮挡调镜为何停在离线筛查

这不是 v0 的新增现场样本。下表单列 [3.1 候选定义](../config/task/phase31_marked_view_v1_draft.json)、[一次 V1 离线筛查的七行回执](../validation/task/phase31_v1_optical_screen/decision.json)及由此可作的设计判断。M7 的历史成绩不变。

| 候选 | 证据类型 | 结论 |
| --- | --- | --- |
| V1：静态预测两步 | 实现并筛查了七个归档输入 | 六个首次遮挡输入各有 16 种角度范围内的第一步，没有一步兼顾视场和至少 1 px 的净空改善。另一个只剩一次修正的输入上，最佳可用额外净空为 2.115 px，低于 3.0 px 门槛。判定为 `V1_NOT_QUALIFIED`。 |
| V2：只把预测延长到三步 | 根据必要条件推断；未实现、未运行 | 必须先通过与 V1 相同的第一步筛选才会展开第二、第三步。六个输入的可展开第一步集合均为空；增加预测步数不会改变这一点。 |
| V3：对静态及运动预测取较差净空 | 根据必要条件推断；未实现、未运行 | 若没有可关联的运动观测，首步按静态规则；若有关联，取较差值不会优于静态分支。两种情况都不能把已被排除的第一步变成合格动作。 |

V3 的推断还需要核对**改善的起点**，不能仅凭“取最小值”下结论。按[冻结净空定义](../config/task/phase31_v1_optical_screen.json)，净空余量等于非负像素距离减 10 px，下界为 −10 px。六个首次受阻输入的静态起点恰为 −10 px，因此较差预测的起点也只能是 −10 px。若静态分支保不住视场，运动预测不能豁免该条件；若静态分支达不到第一步所需的 −9 px，取两者较小值也达不到。这个结论只适用于草案规定的动作集合、净空定义和逐步单调改善规则，不是对其他调镜方法的否定。

据此，**按当前草案停止 3.1，不启动开发或确认批**。只有 V1 有实际筛查结果；不把 V2/V3 记为两次实验失败。三版均无现场轨迹，没有任务完成率、重获率或策略收益可报。拟议的 18 条开发和 40 条确认是上限，不是必须花完的配额；不补跑、不放宽条件，也不自动转入 3.2。

## 后记：3.2 大幅松弛的停机时点

[逐区块的光学与结构核查](PHASE32_RELAX_EVIDENCE_zh.md)区分了两类失败：有的回合尚未切到 9 mm；有的结构切口已达 9 mm，但工作视角的支撑跨度越带，未进入终点复核。M6 v3 的成功回合单列，不作为 M7 的第四个配对。这是对已运行轨迹的再分析，没有新增样本。
