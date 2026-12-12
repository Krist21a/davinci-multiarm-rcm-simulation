# Phase 2.6 · 双钳自适应抓持

**最终复跑中，12 组均完成双侧牵拉、四次剪切和释放。** 其中 11 组按计划触发一次脱落或滑移，11 次均检测到并重新夹稳。正常对照没有施加扰动。

在[上一轮的 12 个工况](BILATERAL_ROBUSTNESS_V1_zh.md)上，PSM1 和 PSM3 先夹住无标记的 PBD 测试片，再试着向两侧各拉 0.05 mm。控制器检查同一批双面受压材料点有没有跟着钳口移动。只有通过试拉和完整预载，PSM2 才能开始剪切。

| 版本 | 通过初始抓持和预载 | 实际施加 / 计划扰动 | 检出并重抓 / 实际扰动 | 完成四剪并释放 |
|---|---:|---:|---:|---:|
| Phase 2.5 固定夹持 | 9/12 | 8/11 | 8/8 | 9/12 |
| v1 单侧补夹 | 11/12 | 10/11 | 10/10 | 11/12 |
| v2 双侧联动 | 12/12 | 11/11 | 11/11 | 11/12 |
| v3 双侧补夹幅度减半 | 12/12 | 11/11 | 11/11 | 12/12 |

最终 12 组各有 442 个常规监测步，另计重抓和预载修正。要求稳定抓持的时段内，两侧每步的最深受压点都达到 2.702 mm 以上，原门槛为 2.500 mm。每侧预载指令均为 0.20 mm，最小实际跟随量为 0.17224 mm，原门槛为 0.160 mm。48 次剪切中的最大目标偏移为 0.03697 mm，小于 0.050 mm。

每组均准确剪到第 9 行，断开 18 条指定约束，未发生撕裂、碰撞拦截或运动失败。剪刀回到准备位后，两钳张开并退出，残留接触为零。Phase 2.5 已完成的 9 组和 v2 已完成的 11 组，其材料节点与两把牵拉钳的位姿记录在 v3 中逐字节复现。低摩擦组也复现了选中方案的试跑轨迹。

## 三个原先未通过的工况

| 工况 | Phase 2.5 的停机原因 | 实测变化 |
|---|---|---|
| PSM1 指令咬入 2.50 mm | 最深受压点仅 1.853 mm | 松钳后将指令调至 3.20 mm，最深受压点达到 2.786 mm。预载结束仍有 9 个持续受压点，材料跟随 0.200 mm。 |
| 接触层厚度 0.50 mm | PSM3 预载第 3 步只剩 2 个持续受压点 | 夹紧开度按 PSM1、PSM3 顺序调至 0.006、0.004 rad。PSM3 预载结束仍有 13 个持续受压点，材料跟随 0.197 mm。 |
| 摩擦系数 0.40 | PSM3 的材料跟随量只有 0.107 mm，要求至少 0.160 mm | v3 复测后 PSM1、PSM3 预载跟随量分别为 0.200、0.175 mm。第 2 剪后重抓并完成剩余两剪。 |

2.50 mm 门槛检查的是**最深双面受压点到当前变形片边的距离**。设定进钳 2.50 mm，甚至钳尖超过 2.50 mm，都不能保证材料在这个深度已被压紧。持续受压点数和材料跟随量也要分别核对。

## 为什么重抓成功仍可能停机

低摩擦组第一次试拉时，PSM1、PSM3 的跟随量分别是 0.04164 和 0.03586 mm。两侧都需要至少 0.040 mm。v1 单独补夹 PSM3 后，PSM3 提升到 0.05000 mm，PSM1 降到 0.03719 mm，系统在剪切前停止。

v2 在这次补夹中也收紧了 PSM1。两侧复测分别达到 0.05002 和 0.05000 mm。第 2 剪后让 PSM3 主动松开。重抓恢复时，PSM3 的材料跟随了 0.11332 mm，保留 17 个持续受压点。第 4 剪前两钳仍有 8 和 17 个持续受压点，但目标材料对角线的中点从规划到闭合前移动了 **0.05590 mm**，触发原有的 0.050 mm 限制。此时只有 3 次剪切事件，切口到第 7 行，14 条目标约束断开。该次计为重抓成功、全程失败。

## 低摩擦下补夹多少

保留 v2 停机结果作为对照。再把两侧补夹幅度分别减半，补齐另外三种组合。控制器只在 0.05 mm 试拉出现单侧不足时调用这段逻辑，决策只使用当前夹持参数和实测跟随量。下表中 PSM1 是持续支撑侧，PSM3 是打开后重新夹紧的一侧。角度为在原始开度上减去的量。

| 补夹组合 | PSM1 减小量 (rad) | PSM3 减小量 (rad) | PSM3 预载跟随 (mm) | 第 4 剪目标偏移 (mm) | 结果 |
|---|---:|---:|---:|---:|---|
| v2 对照 | 0.0040 | 0.0050 | 0.19998 | 0.05590 | 停机 |
| 只减半 PSM3 | 0.0040 | 0.0025 | 0.17479 | 0.05868 | 停机 |
| 只减半 PSM1 | 0.0020 | 0.0050 | 0.19998 | 0.01160 | 完成 |
| 两侧减半 | 0.0020 | 0.0025 | 0.17461 | 0.02094 | 完成 |

三组新试跑均通过预载和重抓，另外一组正常对照复现了原有轨迹。每个低摩擦试跑与 v2 在最初夹紧、试拉两步和卸载两步的材料节点与钳口位姿一致。按[事先登记的规则](../config/task/bilateral_adaptive_v3.json)，在能完成四剪和释放的组合中选取两侧补夹角度之和最小的一组。只减半 PSM1 的目标偏移最小。两侧减半的总补夹量更小，故选用后者。两侧补夹后的开度分别为 0.0090 和 0.0065 rad。

试跑只用于选择幅度。v3 的完整复跑使用同一套参数，不把试跑的成功工况拼入完整批次。

## 低摩擦工况的重抓画面

| 第 2 剪后，PSM3 张开 | PSM3 重新夹紧并牵拉 |
|---|---|
| ![PSM3 张开，材料仍在钳口之间](bilateral_adaptive_v3/psm3_alarm_side.png) | ![PSM3 恢复夹持，材料发生变形](bilateral_adaptive_v3/psm3_recovered_side.png) |

原图来自 CoppeliaSim 侧向传感器。张开时双面受压点为零。重抓恢复时 PSM3 保留 17 个持续受压点，最深位置为 3.681 mm，实际外移 0.13412 mm，指令为 0.13413 mm。到剪刀回到准备位时仍有 16 个从此次重抓开始持续受压的点。[第 4 剪前的全景](bilateral_adaptive_v3/08_before_9.png)可查看两侧牵拉钳和中间剪刀的位置。

两侧牵拉钳的尖端标记球已在仿真副本中隐藏。沿用[双钳网格接触模型](BILATERAL_GRIP_V1_zh.md)，允许材料滑移和脱落。侧视图里细齿与插值显示面仍有局部穿插，判断是否夹住要同时看双面受压和实际材料位移。

## 控制器怎样决定是否重夹

1. **厚度补偿**。接触层厚度来自本次仿真设置。以 0.60 mm 为基准，每薄 0.10 mm，最终开度减少 0.005 rad，开度下限为 0.004 rad。厚度大于等于 0.60 mm 时保留原始值。两把钳的初始开度参数分别是 0.011 和 0.009 rad。
2. **咬入检查**。夹紧后，按变形片边计算双面受压点的最深位置。两侧均至少有 3 个双面受压点但只有一侧深度不足时，保持剪刀处于闭合准备位，只松开不足的一侧。确认张开后没有残余夹持，再分两步向内调整，最多推进 0.70 mm，设定上限为 3.60 mm。只调整一次，重新夹紧后仍须达到原来的 2.50 mm 门槛。
3. **小幅试牵拉**。使用原有预载的第一档。每侧外拉 0.05 mm，经过两个物理步后，计算持续受压材料点沿外拉方向的位移中位数。两侧都达到 0.040 mm 才继续。已通过的两步计入原来的 128 步，后续仍需完成每侧 0.20 mm 外拉、120 步保持和至少 0.16 mm 的实际材料跟随量。
4. **试拉不足时的处理**。若只有一侧不足，两臂先回到试拉前的位置。松开不足的一侧，分级重新夹紧，v1 和 v2 开度最多减少 0.005 rad，v3 最多减少 0.0025 rad。从第二版开始，还会在另一侧跟随量已达 80% 但不足 90% 时，保持该侧持续压紧并进一步减小开度，v2 最多减小 0.004 rad，v3 最多减小 0.002 rad。90% 仅用于决定是否联动调整。试牵拉和最终预载仍按 80% 判定。若两侧同时不足或复测仍失败，立即保持并终止。
5. **剪切和故障恢复**。沿用 [Phase 2.4](BILATERAL_REGRASP_V1_zh.md) 的抓持监测、重抓和剪切间歇反馈，使用已校正的角度和位置。预载阶段的修正只允许在剪刀闭合准备位进行。剪切阶段仍仅允许一次入口重抓。运动、碰撞、RCM、切口和释放判据均保持原值。

## 证据与复现

- [原始工况表](../config/task/bilateral_robustness_v1.json) · [v1 登记](../config/task/bilateral_adaptive_v1.json) · [v2 登记](../config/task/bilateral_adaptive_v2.json)。
- [调整策略](../scripts/task/bilateral_adaptive_policy.py) · [夹紧与试拉](../scripts/task/bilateral_adaptive_trial.py) · [第一版运行器](../scripts/task/run_bilateral_adaptive_v1.py) · [联动版运行器](../scripts/task/run_bilateral_adaptive_v2.py) · [第一版复核](../scripts/analysis/verify_bilateral_adaptive_v1.py) · [联动版复核](../scripts/analysis/verify_bilateral_adaptive_v2.py)。
- [第一版明细](../validation/task/bilateral_adaptive_v1/cases.csv) · [第一版复核摘要](../validation/task/bilateral_adaptive_v1/summary.json) · [联动版明细](../validation/task/bilateral_adaptive_v2/cases.csv) · [联动版复核摘要](../validation/task/bilateral_adaptive_v2/summary.json)。
- [补夹幅度试验和完整复跑](../scripts/task/run_bilateral_adaptive_v3.py) · [v3 复核](../scripts/analysis/verify_bilateral_adaptive_v3.py) · [试跑明细](../validation/task/bilateral_adaptive_v3_pilot/cases.csv) · [试跑摘要](../validation/task/bilateral_adaptive_v3_pilot/summary.json)。
- [v3 完整复跑明细](../validation/task/bilateral_adaptive_v3/cases.csv) · [v3 完整复核摘要](../validation/task/bilateral_adaptive_v3/summary.json)。

按[上手说明](GETTING_STARTED.md)配置环境，在仓库根目录运行。以下命令按顺序采集多个独立批次，每批使用四对本地端口（24780–24783 和 24800–24803）。每次复现使用新目录。采集命令结束只说明试验流程已结束，请查看完整批次离线复核的 `comparison.target_met` 与各项分母。若只想采集最终版本，可在设置 `$py` 和 `$root` 后直接设置 `$setting = 'half_both'`，跳到 `$v3 = Join-Path ...` 并运行下一行的采集命令。跨批次核对仍需要所有原始目录。

```powershell
$py = '.\.venv\Scripts\python.exe'
$root = Join-Path $env:TEMP ('adaptive-grip-' + [guid]::NewGuid().ToString('N'))
$v1 = Join-Path $root 'single'
$v2 = Join-Path $root 'paired'
& $py -B scripts/project.py sim-python -- scripts/task/run_bilateral_adaptive_v1.py --workers 4 --out $v1
if ($LASTEXITCODE) { throw "Inspect $v1" }
& $py -B scripts/analysis/verify_bilateral_adaptive_v1.py $v1 --out "$v1\summary.json" --csv "$v1\cases.csv"
if ($LASTEXITCODE) { throw "Check evidence in $v1" }
& $py -B scripts/project.py sim-python -- scripts/task/run_bilateral_adaptive_v2.py --workers 4 --after-first $v1 --out $v2
if ($LASTEXITCODE) { throw "Inspect $v2" }
& $py -B scripts/analysis/verify_bilateral_adaptive_v2.py $v2 --first $v1 --out "$v2\summary.json" --csv "$v2\cases.csv"
if ($LASTEXITCODE) { throw "Check evidence in $v2" }
$pilot = Join-Path $root 'pilot'
& $py -B scripts/project.py sim-python -- scripts/task/run_bilateral_adaptive_v3.py --workers 4 --out $pilot
if ($LASTEXITCODE) { throw "Inspect $pilot" }
& $py -B scripts/analysis/verify_bilateral_adaptive_v3.py $pilot --first $v1 --second $v2 --out "$pilot\summary.json" --csv "$pilot\cases.csv"
if ($LASTEXITCODE) { throw "Check evidence in $pilot" }
$setting = (Get-Content -LiteralPath "$pilot\summary.json" -Raw | ConvertFrom-Json).comparison.selected
if (-not $setting) { throw "No completed pilot setting" }
$v3 = Join-Path $root 'confirmed'
& $py -B scripts/project.py sim-python -- scripts/task/run_bilateral_adaptive_v3.py --workers 4 --setting $setting --out $v3
if ($LASTEXITCODE) { throw "Inspect $v3" }
& $py -B scripts/analysis/verify_bilateral_adaptive_v3.py $v3 --first $v1 --second $v2 --pilot $pilot --out "$v3\summary.json" --csv "$v3\cases.csv"
if ($LASTEXITCODE) { throw "Check evidence in $v3" }
(Get-Content -LiteralPath "$v3\summary.json" -Raw | ConvertFrom-Json).comparison
Write-Output $root
```

v2 采集脚本末尾仍会提示使用第一版复核程序。请按上面的命令使用 `verify_bilateral_adaptive_v2.py`。它增加了对第 4 剪前目标偏移停机的复核，第一版程序只识别试拉复测失败。

每批在启动仿真前保存工况和源码摘要。工况目录包含试拉前的候选姿态、两片钳面三角网格、材料节点、两钳位姿、反馈决策和切口约束。发生校正时，`setup.npz` 另存额外动作和被拒绝的试拉轨迹。复核程序用相对钳面网格的刚体旋转检查实际角度，按材料点重新计算深度与跟随量，并检查试拉通过后纳入正式预载的前两步。对照以 `support.npz` 的 SHA-256 为准，文件含监测阶段的全部材料节点、两把牵拉钳的位姿和测试片平面坐标轴。剪刀动作和切口约束另行复核。

开发中有一次联动版试跑在预载后因运行器引用错误中断。原记录单独保留，修复后从新目录启动完整批次。机械拒绝与程序故障分开记录。前两版的低摩擦失败均计入各自完整批次，后续结果独立记录。

## 适用范围

每个完整批次对每个工况只运行一次。控制策略根据上一轮已知失败设计，属于开发集验证。现阶段使用仿真已知厚度和网格真值。材质、闭合角和应变均未通过组织力学标定，未测量夹持力，也没有验证离散节点之间的连续接触或潜在局部压伤。原任务入口和历史研究保持不变。
