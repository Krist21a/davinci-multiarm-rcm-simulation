# Phase 2.3 · 剪切间隙的双臂应变反馈

在[三臂剪切](BILATERAL_CUT_V1_zh.md)的标称场景中，PSM1 和 PSM3 始终夹住测试片，PSM2 执行四次剪切。每次剪刀闭合并退回入口后，控制器根据当前中线应变对称调整两侧牵拉量。切割和进剪期间保持牵拉姿态。

固定组和反馈组均连续剪开 9 个材料行，标称 9 mm。四次剪后复核的平均绝对误差从 0.01086 降至 0.00682，降低 **37.2%**。首次剪切后的全部 266 步中，平均绝对误差从 0.01019 降至 0.00715，降低 **29.8%**。

![首次闭合后固定组与反馈组的中线应变和每侧外拉量](bilateral_tension_v1.png)

## 调节过程

| 剪后复核 | 固定组应变 | 反馈组应变 | 反馈组每侧外拉量（mm） |
|---|---:|---:|---:|
| 3 行 | 0.10492 | 0.10492 | 0.200 |
| 5 行 | 0.11490 | 0.11146 | 0.142 |
| 7 行 | 0.12216 | 0.11353 | 0.017 |
| 9 行 | 0.13130 | 0.12721 | 0.000 |

本次将 0.110 选为工程试验的目标值，取自前期标称场景的剪切初段。它没有经过组织力学标定。误差在 ±0.002 以内时保持原位。超过范围时，按目标减去读数乘以 6 mm 计算增量，每次每侧最多移动 0.025 mm。外拉量限制在 0 至 0.20 mm。两侧均以首次夹紧时的姿态为零点，所以外拉量归零时夹持仍在。

- 第一次剪后读数低于目标，已在外拉上限。第二、三、四剪后分别执行 3、5、1 次成对回调，合计 9 次。本次轨迹只实际触发减小外拉，增加外拉的分支由离线测试覆盖。
- 第四剪后触及回调下限，复核时应变比目标高 0.01721。仅靠撤销预载未能把末段应变降到目标。剪刀退回准备位后，反馈组应变为 0.12729。
- 原指标取切口前方尚未剪断的若干横边的应变中位数，取样行随切口推进而变化。额外跟踪同一条始终保留的横边（从零开始的第 9 行、第 11 至 12 列）作为独立检查。剪刀回到准备位、牵拉钳仍闭合时，这条边的应变由固定组的 0.18959 降至反馈组的 0.16722。
- 两组记录的中缝坐标直到第 271 步首次调整前逐项相同。每组均监测 442 步，PSM1 和 PSM3 分别保持 9 和 7 个相同的原始接触节点。两侧每步最深受压点的最小深度分别为 2.716 和 3.628 mm。
- 两组均只有 18 条目标中缝约束断开。未发生撕裂、额外接缝释放、碰撞拦截或运动失败。剪刀回到准备位后两钳张开，退出期间没有残余夹持和新增断边。

## 如何复现

在本机按[上手说明](GETTING_STARTED.md)准备 CoppeliaSim Edu 4.10.0、项目虚拟环境和仿真配置。在仓库根目录运行下列 PowerShell 命令。每次使用全新的输出目录。

```powershell
$py = '.\.venv\Scripts\python.exe'
$pair = Join-Path $env:TEMP ('bilateral-tension-' + [guid]::NewGuid().ToString('N'))
foreach ($mode in 'fixed','feedback') {
    $dest = Join-Path $pair $mode
    & $py -B scripts/project.py sim-python -- scripts/task/run_bilateral_tension_v1.py --mode $mode --out $dest
    if ($LASTEXITCODE) { throw "Simulation stopped. Inspect $dest" }
}
& $py -B scripts/analysis/verify_bilateral_tension_v1.py "$pair\fixed" "$pair\feedback" --out "$pair\score.json" --trace "$pair\trace.csv"
if ($LASTEXITCODE) { throw "Comparison failed. Inspect $pair" }
Write-Output $pair
```

[运行器](../scripts/task/run_bilateral_tension_v1.py)按组启动、关闭独立的无界面实例，默认使用本机 24783 和 24803 端口。安装位置不同可另传 `--launch-simulator`。两组均先按 Phase 2.2 进行四级预载和 120 步保持。每剪有 30 个复核步，控制器在第 16、19、22、25、28 步读取应变。固定组只记录建议，反馈组在两侧逆解都通过后发送指令并复核姿态。任一拒绝都会让本次试验停止，不继续剪切。

[复核脚本](../scripts/analysis/verify_bilateral_tension_v1.py)从 `centre.npz` 中的中缝坐标和静息长度重算两项应变，复核动作时序、双臂位置、切口拓扑和接触网格。单个运行的 `passed` 表示机械流程完成，成对比较以 `score.json` 的结果为准。原始 `tracking.pull_mm` 存放控制器设定值。CSV 的两列外拉量按前 8 步的四级加载计划和后续反馈记录给出逐步指令量。

## 证据与适用范围

- [预设方案](../config/task/bilateral_tension_v1.json)和[调节规则](../scripts/task/bilateral_tension_policy.py)
- [完整评分](../validation/task/bilateral_tension_v1/score.json)、[442 步对照数据](../validation/task/bilateral_tension_v1/trace.csv)和[回归与文件校验记录](../validation/task/bilateral_tension_v1/evidence.json)

本次仅比较一对相同标称条件下的确定性仿真。使用仿真坐标和离散测试片应变，未接入力传感器或视觉估计。结果不能推断真实组织受力、材料安全阈值、扰动下的成功率或自动重抓能力。固定组保持了 Phase 2.2 的运动指令、逐步应变和接触记录。原有场景、历史任务和封存数据未改动。
