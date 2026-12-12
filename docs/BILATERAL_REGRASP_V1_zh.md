# Phase 2.4 · 牵拉钳滑移、脱落与自动重抓

在[双臂应变反馈](BILATERAL_TENSION_V1_zh.md)的三臂仿真中，PSM1 和 PSM3 抓持测试片，PSM2 剪切。这个独立入口在每个受监测的物理步检查材料点相对钳口的位移和双面压紧情况。只允许剪刀闭合并退回入口时自动重抓一次。

## 现场对照

| PSM3 张开，双面受压点为零 | PSM3 重抓并完成牵拉复核 |
|---|---|
| ![张开时材料位于两钳面之间，失去夹持](bilateral_regrasp_v1/psm3_alarm_side.png) | ![恢复时钳面夹紧材料](bilateral_regrasp_v1/psm3_recovered_side.png) |

两张图均由 CoppeliaSim 原生侧视传感器直接输出。左图中材料仍位于钳口之间，但未受到两侧压紧。右图的接触由夹紧前后两片钳面网格和受压节点复核。PBD 测试片是离散网格，齿尖附近仍可出现局部穿插。验证范围限于采样节点和材料位移，不涵盖整个表面的连续碰撞。

## 一次抓持怎样判定

- 每侧首次夹紧后记下所有受压材料点。每步将这批点变换至当前钳口坐标系，在 XZ 平面计算相对初始位置的位移中位数。即使某个点已经离开接触区，它仍参与计算。这样可以区分整体平移与材料在钳口内滑动。
- 两侧均需同时有真实钳面压紧。每把钳至少保留 3 个从本次夹紧开始持续受压的点，且当前最深受压点距变形后片边至少 2.5 mm。零接触记为脱落，连续点不足或深度不够记为抓持不足。满足这些条件时，位移中位数达到 0.15 mm 判为滑移。该阈值是本轮工程选择。
- 报警后锁住剪刀运动和开合。双侧同时异常、再次异常、剪刀未在复核入口闭合或任何保护条件不满足时，立即保持并终止。可以重抓时，仅将异常侧张开、撤出，按刚观测到的片边重新进入并分级夹紧。对两侧接触做独立三角网格复核，只有重抓侧重新记录参考点。
- 以每步不超过 0.025 mm 的指令增量恢复原来外拉量。再连续保持 30 步，同时复查另一侧钳口、剪刀姿态、切口约束、碰撞、RCM 和中线应变。恢复前要求材料点外移中位数达到指令的 80%，中线应变与扰动前相差不超过 0.015。恢复后根据当前测试片位置重新计算下一剪。

## 四个独立实例

| 场景 | 首个异常步 | 恢复后最深受压点 | 重新夹紧后持续受压点 | 结果 |
|---|---|---:|---:|---|
| 正常对照 | 无 | — | — | 完成 9 行，零误报 |
| PSM1 沿片边移动 0.40 mm | 滑移 0.342 mm，仍有 8 个受压点 | 2.742 mm | 9 | 恢复，完成 9 行 |
| PSM3 张开至 0.075 rad | 0 个受压点 | 3.671 mm | 11 | 恢复，完成 9 行 |
| 剪刀张开时 PSM3 脱落 | 第 162 步失去全部接触 | — | — | 原位停止，0 次闭剪，0 条断边 |

三条完成轨迹的前 285 步材料节点与两把牵拉钳的位姿逐项相同。正常对照的 442 步中缝坐标与 Phase 2.3 反馈组存档一致。两次可恢复扰动均在第 2 剪结束、剪刀退到入口后施加。扰动只操作钳口或腕部，不写入接触数据。普通逐步监测回调在下一个物理步识别异常并执行互锁。

每条恢复轨迹有 442 个常规步和 77 个额外监测步，含报警步，期间剪刀闭合不动，切口维持 5 行。两侧重抓分别发生在不同试验。PSM1 和 PSM3 的重新外拉指令均为 0.14191 mm，材料点外移中位数分别为 0.14191 和 0.14190 mm。扰动前中线应变为 0.11146，恢复后分别为 0.11124 和 0.11368。三条完成轨迹均只断开 18 条目标中缝约束，四次闭剪，无撕裂，最终松开无残余接触。

停机对照在首次开剪后施加同样的 PSM3 张开动作。报警时刀片开度保持 0.5 rad，停机读回的姿态和时间与报警帧相同。该组的 `result.json` 保留 `passed=false` 和 `phase=stopped`，离线复核单独判断停机是否符合预期。

## 如何复现

按照[上手说明](GETTING_STARTED.md)准备环境。在仓库根目录运行 PowerShell。命令依次启动和关闭四个临时实例，使用全新输出目录。

```powershell
$py = '.\.venv\Scripts\python.exe'
$root = Join-Path $env:TEMP ('bilateral-regrasp-' + [guid]::NewGuid().ToString('N'))
foreach ($scenario in 'nominal','slip','drop','open_drop') {
    $out = Join-Path $root $scenario
    & $py -B scripts/project.py sim-python -- scripts/task/run_bilateral_regrasp_v1.py --scenario $scenario --out $out
    if ($LASTEXITCODE) { throw "Inspect $out" }
}
& $py -B scripts/analysis/verify_bilateral_regrasp_v1.py $root --out "$root\summary.json"
if ($LASTEXITCODE) { throw "Inspect $root" }
Write-Output $root
```

- [方案](../config/task/bilateral_regrasp_v1.json)、[逐步检测](../scripts/task/bilateral_grip_monitor.py)、[仿真入口](../scripts/task/run_bilateral_regrasp_v1.py)、[离线复核](../scripts/analysis/verify_bilateral_regrasp_v1.py)、[复核摘要](../validation/task/bilateral_regrasp_v1/summary.json)。
- 每次启动前保存 `protocol.json`。各组 `support.npz` 记录全部测试片节点与两把钳的位姿，`centre.npz` 保存常规步的中缝坐标。结合 `result.json` 复算接触、相对运动、应变和控制决策。关键帧另存钳口三角网格。各次运行的时间戳和进程信息会影响记录文件哈希。
- 初次试跑发现旧入口重置场景参数。第一版扰动试验由扰动脚本预先锁住剪刀。两批开发记录均保留，未计入上表。最终版本仅由监测回调在检测到异常后锁定，另加开剪状态的停机检查。
- 本轮使用仿真真值和合成材料，每种工况一次。采样点接触与应变不能推断真实夹持力。尚未验证视觉检测、任意干扰下的成功率或刀片张开时自动恢复。Phase 2.3 末段应变仍高于 0.110。原任务入口和已封存的研究协议保持不变。
