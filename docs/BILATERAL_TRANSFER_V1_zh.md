# Phase 2.13 · 试拉首步与双面支撑位置

**8 组无剪切预载均通过，4 个对照的试片节点及双钳位姿逐帧复现。** 本轮只验证抓持、材料跟随和释放。每组取自 [Phase 2.12 复查](BILATERAL_RESERVE_V1_zh.md) 的一个不同准备条件。滑移在第 285 步之后才注入，故未把正反方向重复计算为两个预载样本。工况名保留原方向后缀便于核对。

| 工况 | PSM3 原跟随 mm | 本轮跟随 mm | PSM1 最小双点压缩余量 mm | 动作 |
|---|---:|---:|---:|---|
| H | 0.14632 | 0.19909 | 0.08554 | PSM1 纠偏后，PSM3 卸载、重新闭合并复测 |
| F 邻域 | 0.17234 | 0.17173 | 0.12566 | PSM1 空钳居中 |
| E 邻域 | 0.19554 | 0.19554 | 0.10118 | 原有余量纠偏 |
| I | 0.19175 | 0.19175 | 0.11064 | 原有余量纠偏 |
| 正常 | 0.17224 | 0.17224 | 0.08278 | 原轨迹 |
| B 正向 | 0.19570 | 0.19570 | 0.06518 | 原轨迹 |
| C 反向 | 0.19998 | 0.19998 | 0.12373 | 原轨迹 |
| D 反向 | 0.18875 | 0.18875 | 0.09556 | 原有单深点纠偏 |

## 两个不同的问题

H 的首次 0.05 mm 试拉中，PSM3 的持续接触节点沿牵拉方向的位移中位数在第 1 步为 0.04270 mm，第 2 步为 0.04769 mm。旧判据检查第 2 步时已通过，但到第 4 步材料只跟随 0.0786 mm，至第 8 步达到 0.1463 mm，并未在后续 120 步追上。新增检查使用已有协调规则中的 90% 比例。第 1 步低于该比例且第 2 步仍低于试拉指令时，在原 80% 检查通过后触发一次预警。实际的 80% 不合格优先处理。

PSM3 在原有一次复测预算内卸载、张开，闭合角从 0.00875 rad 调整至 0.00625 rad。复测首步跟随 0.05000 mm。整个过程包含一次 14 步空钳纠偏、两步试拉和 12 步卸载重夹。通过的试拉仍计入标准 128 步预载。未改动摩擦、接触层、求解器或滑移后的干预次数。

F 邻域的两个深点沿片边方向相对 PSM1 末端的位置均为负，分别为 −1.363、−0.461 mm。初次闭合时余量充足，随后两个点都在末端同侧承担负载。新增规则在首次闭钳时检查深点沿片边的投影区间是否包含末端原点。若未包含并且还有校正机会，先用真实钳面网格验证预计覆盖，再按原动作空钳移动。两点实际压缩余量中的较小值在预载过程从上轮最低 0.02676 mm 提高至 0.12566 mm。PSM3 跟随略降，但仍超过 0.160 mm 要求。

## 核验与边界

[登记条件](../config/task/bilateral_transfer_v1.json)在首次采集前固定。[控制器](../scripts/task/run_bilateral_transfer_v1.py)仅使用已观测接触、位姿和片边方向。[复核程序](../scripts/analysis/verify_bilateral_transfer_v1.py)核对初始快照、双侧网格、两次试拉、支撑侧连续性、动作预算、应变、位移及最终无接触释放。两把钳在接受闭合时和 128 步预载中每帧均需至少两个双面受压点，咬入深度各不低于 2.50 mm。完整预载要求每侧至少三个持续接触节点随指令移动 0.160 mm，PSM1 第二大压缩余量不低于 0.050 mm。压缩余量和应变是仿真量。

这组已知条件用于开发，首步预警的泛化能力仍需新样本验证。[结果与逐步曲线](../validation/task/bilateral_transfer_v1/summary.json)中，每组的 `transport_mm` 为接受闭合后的 128 个样本，不包含先前被拒绝的试拉。该次试拉的两步记录分别见 `decision.first_mm` 和 `decision.probe_mm`。

## 复现

在[已配置仓库](GETTING_STARTED.md)内，将 `$stress` 设为 Phase 2.12 原始复查目录。该目录须与已存档的原始哈希匹配。每次使用全新输出目录。

```powershell
$py = '.\.venv\Scripts\python.exe'
$root = Join-Path $env:TEMP ('transfer-' + [guid]::NewGuid().ToString('N'))
& $py -B scripts/project.py sim-python -- scripts/task/run_bilateral_transfer_v1.py --workers 4 --out "$root\trial"
if ($LASTEXITCODE) { throw 'Inspect collection' }
& $py -B scripts/analysis/verify_bilateral_transfer_v1.py "$root\trial" --archive $stress --out "$root\summary.json"
if ($LASTEXITCODE) { throw 'Inspect transfer evidence' }
```
