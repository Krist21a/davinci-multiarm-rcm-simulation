# Phase 2.9 · 双钳持续抓持与第四剪停机复核

**重抓之后，双钳持续抓持并完成四剪、回位和释放的开发工况从 6/16 增至 15/16。把扰动前的初始持钳也算进去，只有 4/16 组在两个阶段都达标。** 另有 4 组未参与选参的工况，3 组完成。两次停机都发生在第四剪闭合前。

[登记方案](../config/task/bilateral_continuous_v1.json)要求保住[上轮](BILATERAL_MULTIPOINT_V1_zh.md)所有已完成的释放。本轮有 1 组开发工况从完成变为停机，故 `releases_retained`、`progress`、`development_target_met` 和 `holdout_target_met` 均为假。保留旧策略和所有原始失败记录。

## 怎样判断夹住

**深点**是距当时的变形片边至少 2.50 mm、实际被两侧钳面压住的材料节点。沿片边按节点位置插值，沿片内方向测量深度。节点须位于相对的内表面之间，到每个表面的距离均大于零且小于接触层半厚。逐帧核对材料位置、钳口位姿、接触编号和滑移，重抓闭合后另用钳口三角网格重建双面接触。

- 原动作保护仍要求每把钳至少 3 个持续接触点、最深点达 2.50 mm、预载及重抓时材料跟随至少 80%，并满足应变、运动、剪切和释放要求。每组只允许一次重抓。
- 本轮预登记的持续抓持要求从重抓闭合至剪刀回位，每个物理步、每把钳都有至少两个深点。记录到单个深点即不达标。原有保护允许继续的轨迹仍照常记录。没有到达回位和无接触释放的工况也计为失败。
- 另查扰动前的 285 步，覆盖初始预载、保持和前两剪。两阶段同时达标还要求完成后续任务，排除主动张开、撤出和重入的空钳阶段。这个额外指标更接近从一开始便夹牢的要求。

## 分开看每个阶段

| 工况 | 初始预载通过 | 扰动前双钳逐步达标 | 实际恢复牵拉 | 重抓后持续达标并释放 | 两阶段达标并释放 |
|---|---:|---:|---:|---:|---:|
| 0.50 mm 开发组 | 8/8 | 0/8 | 8/8 | 8/8 | 0/8 |
| 0.70 mm 开发组 | 8/8 | 4/8 | 8/8 | 7/8 | 4/8 |
| 开发组合计 | 16/16 | 4/16 | 16/16 | 15/16 | 4/16 |
| 未参与选参的新工况 | 4/4 | 4/4 | 4/4 | 3/4 | 3/4 |

16 组沿用厚度 0.50、0.70 mm，摩擦系数 0.40、0.90，PSM1 初始进钳 2.50、3.60 mm，沿片边扰动 ±0.40 mm 的全交叉组合。4 组独立工况分为两对，分别为 0.55 mm、摩擦系数 0.55、进钳 3.20 mm、扰动 ±0.35 mm，以及 0.65 mm、摩擦系数 0.80、进钳 3.40 mm、扰动 ±0.45 mm。先登记输入再运行落点试验。各对正反向扰动前的准备及节点、位姿轨迹均匹配。另跑正常、PSM3 松钳、PSM1 双向滑移 4 组历史对照，完整节点及牵拉钳位姿轨迹哈希全部复现。对照与先导试验不进入上述分母。

**初始抓持的薄弱点在 PSM1。** 薄片组中，PSM1 有 246–279 步仅剩一个深点。初始指令 2.50 mm 由既有策略校正到 3.20 mm 后，薄片低摩擦组前 6 步有节点 171、195 两个深点，第 7 步起仅剩 171。0.70 mm 测试片在初始指令 3.60 mm 下，4 组的 285 步全部只有一个深点。PSM3 在开发组扰动前每帧都有至少两个深点。初始牵拉达到跟随门槛不能保证深处支撑有余量。

**重抓后两把钳都保住了深点。** 开发组复核 3,096 帧、75,756 条双面接触记录，独立工况复核 739 帧、18,198 条记录，包含停机前实际观察到的部分。没有一帧少于两个深点。两组停机后的状态未知，不外推至回位。完成释放的 15 组开发工况里，PSM1 每帧至少 2 个深点，PSM3 在薄片和厚片上分别至少 6 个和 5 个。PSM3 在上一轮薄片的 8 组里都曾只剩一个深点。

**报警类别仍有差异。** 16 组开发工况都检测到滑移信号，其中 4 组同时浅咬，主报警仍为 `weak`，这 4 组实际完成动作，原始结果保留拒绝。若坚持主报警必须为 `slip`，开发组只有 11/16 组完成。独立工况主报警均为 `slip`，3/4 组完成。开发组和独立工况分别执行 63 次、15 次剪切闭合，未记录撕裂、碰撞拦截或运动失败。每个完成工况都有 442 个常规步、4 次闭合、18 条预期约束失效，最终双钳零接触。

## 哪项改变起了作用

先导在同一开发工况比较 PSM3 沿片边的落点，使用 0.50 mm 接触层、摩擦系数 0.40、PSM1 初始指令 2.50 mm、反向滑移。另设正常对照。三组都通过预载、恢复、持续抓持和释放。每帧计算每个深点在两侧较小的压缩余量，再取第二大值，最后取整个重抓后区间的最小值。按该值最大、并列时位移最小的登记规则选取。

| PSM3 沿边位置 | 相对原位 | 预载 0.20 mm 时材料跟随 | 第二个深点最小压缩余量 | 减载限速触发次数 |
|---|---:|---:|---:|---:|
| 3.25 mm | 0 | 0.16595 mm | 0.00397 mm | 10 |
| 3.15 mm | −0.10 mm | 0.19594 mm | 0.08796 mm | 0 |
| **3.10 mm** | **−0.15 mm** | **0.19998 mm** | **0.10309 mm** | **0** |

[控制策略](../scripts/task/bilateral_continuous_policy.py)按已知接触层厚度缩放这项偏移，0.50 mm 及以下使用全量，0.60 mm 及以上不移动，中间线性插值。只移动初始空钳落点。PSM1 在撤出后基于实时片边和闭合网格预测覆盖，若 3.20 mm 能覆盖至少两个深点、数量不低于当前指令，优先使用该落点，并在实际闭合、重载第一步、30 步保持结束时复核。16 个开发工况有 6 组在本轮的两种选择规则下给出不同落点。

原有 20 个反馈时刻均保留。重抓后若任一钳不足两个深点，或两钳各只有两个深点，则把单次减载限制在 0.005 mm 内。其余情况继续使用原有 0.025 mm 限制。**选定落点后的主批次没有触发新增限速。** 本轮改善伴随落点变化，不能归功于限速，也没有单独分离两把钳各自的贡献。

第三、第四剪复核末步的模型应变与目标 0.110 的平均绝对误差，在两轮都完成的 15 组上由 0.01146 变为 0.01132。独立工况 3 组完成者为 0.01095。计算使用常规步 356 和 427，停机组缺少末次读数，不填零。

## 第四剪前的两次停机

| 工况 | 停机位置 | 核对结果 |
|---|---|---|
| 开发组 0.70 mm、摩擦 0.90、初始 3.60 mm、反向 0.40 mm | 第 374 步，张开结束，未推进 | 相对原规划点偏移在张开前为 0.05080 mm，张开后为 0.05188 mm，超过 0.050 mm |
| 独立组 0.55 mm、摩擦 0.55、初始 3.20 mm、反向 0.35 mm | 第 389 步，推进结束，未闭合 | 已更新一次目标。原规划点偏移 0.04659 mm，更新后目标误差 0.05632 mm，实测尖端误差 0.05231 mm |

两组都在第 7 行停止，仅执行前三剪、损失 14 条预期约束，没有后续闭合或释放记录。第二组说明重新定位也可能增加误差。不能依据终点的事后观测断定原指令实际执行一定通过。

另做[末次减载配对诊断](../scripts/task/run_bilateral_last_unload_v1.py)，只重跑开发工况及其对照。正常对照和原反向停机均复现。正反两组试验分别与主批次前 354 个常规步完全匹配，只在第三剪复核第 28 步把当次减载量从 0.00923 mm 改为 0.005 mm。正向顺利释放，反向偏移反而增至 0.05209 mm，仍在推进前停止。[诊断目标未达成](../validation/task/bilateral_last_unload_v1/summary.json)。此改法未并入主策略，也未替换原有工况。

## 复现与核查

在[已配置环境](GETTING_STARTED.md)中从仓库根目录运行。每批使用全新目录。四个工作进程会使用本机 24780–24783 及 24800–24803 端口。不要在上一批退出之前启动下一批。

```powershell
$py = '.\.venv\Scripts\python.exe'
$root = Join-Path $env:TEMP ('continuous-' + [guid]::NewGuid().ToString('N'))
& $py -B scripts/project.py sim-python -- scripts/task/run_bilateral_continuous_v1.py --workers 4 --out "$root\pilot"
if ($LASTEXITCODE) { throw "Inspect $root" }
& $py -B scripts/analysis/verify_bilateral_continuous_v1.py "$root\pilot" --out "$root\pilot.json" --csv "$root\pilot.csv"
if ($LASTEXITCODE) { throw "Inspect pilot evidence" }
if ($null -eq (Get-Content -LiteralPath "$root\pilot.json" -Raw | ConvertFrom-Json).selected_mm) { throw "No selection" }
& $py -B scripts/project.py sim-python -- scripts/task/run_bilateral_continuous_v1.py --workers 4 --pilot "$root\pilot.json" --out "$root\screen"
if ($LASTEXITCODE) { throw "Inspect screen output" }
& $py -B scripts/analysis/verify_bilateral_continuous_screen.py "$root\screen" --pilot "$root\pilot.json" --out "$root\summary.json" --csv "$root\summary.csv"
if ($LASTEXITCODE) { throw "Inspect comparison evidence" }
Write-Output $root
```

- [采集程序](../scripts/task/run_bilateral_continuous_v1.py)先写入所有工况和输入哈希。[先导复核](../scripts/analysis/verify_bilateral_continuous_v1.py)给出[落点试验摘要](../validation/task/bilateral_continuous_v1/pilot.json)和[先导表](../validation/task/bilateral_continuous_v1/pilot.csv)。
- 主批次使用[包含两种停机位置的复核入口](../scripts/analysis/verify_bilateral_continuous_screen.py)。它调用先导复核程序核对完整轨迹，对停止轨迹复核已执行的每一步、剪刀指令、材料目标和损伤。[逐组结果](../validation/task/bilateral_continuous_v1/summary.csv)的 `pre_below_two` 列统计初始 285 步，`below_two_steps` 列统计重抓闭合到回位或停机。`completed` 要求主报警相符，`multi_pass` 接受经核实的复合报警，`continuous_pass` 还要求重抓后逐帧达标并释放。[完整摘要](../validation/task/bilateral_continuous_v1/summary.json)保留独立分母、停止原因和原始数据哈希。
- [诊断复核](../scripts/analysis/verify_bilateral_last_unload_v1.py)需要诊断原始目录和本次主批次原始目录，按顺序作为位置参数传入。它绑定归档先导和主批次摘要，校验原始记录哈希。新跑的目录不会替换归档证据。
- [策略测试](../scripts/tests/test_bilateral_continuous_v1.py)和[停机与诊断测试](../scripts/tests/test_bilateral_continuous_screen.py)覆盖落点、深点余量、反馈限幅、分母、越界及错误计分。

## 解释边界与下一步

这些结果来自同一张无标记测试片的确定性仿真，接触层、材料节点及钳口位姿由仿真提供。受压点、应变和材料位移不能换算成真实夹持力，也不能排除网格节点之间的局部穿插。新工况只检查了两对输入，不能据此估计现实成功率。

下一步先在预载前后增加 PSM1 第二个深点的连续性检查，特别关注薄片第 7 步及 3.60 mm 进钳。另行研究第四剪规划到闭合的材料运动，保留 0.050 mm 界限。两项分别登记和验证，并为下一版预留新的独立工况。
