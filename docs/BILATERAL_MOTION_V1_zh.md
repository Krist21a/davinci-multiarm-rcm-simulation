# Phase 2.14 · 第四剪对准和动态牵拉

**第二轮的 12 组挑战和 4 个对照全部完成。** 第一轮有一组在第四剪前停机。两轮分别登记和采集，共 32 次运行。第二轮全部工况的第四剪对准偏移峰值、闭合前目标残差和尖端误差最大值依次为 0.03306、0.04431、0.04031 mm。

## 工况与判据

沿用 [2.13 试拉和支撑检查](BILATERAL_TRANSFER_V1_zh.md)。E、F、两者的邻域、H、I 各试两个滑移方向，每对在第 285 步前有相同准备和负载历史。另设正常、D 反向、C 反向、B 正向四个对照。以下数据都是已知工况的开发结果。

- 接受闭合至扰动前和重抓后的稳定段要求两把钳每帧各有至少两个双面受压点，咬入至少 2.50 mm。初始段 PSM1 第二大压缩余量至少 0.050 mm。每侧在 0.200 mm 预载下至少跟随 0.160 mm。
- 必须实施指定方向的扰动。检出滑移后暂停剪切，PSM3 需保留至少两个深点。PSM1 实际退出、重入并重新加载后才能继续。
- 第 356 至 374 步共 19 个对准样本与起点的距离均须小于 0.050 mm。闭合前，材料目标相对指令的残差和实测尖端误差也各须小于 0.050 mm。保留刀刃扫掠、姿态与冲程限制。
- 需要核实第 3、5、7、9 行共四次闭合、18 条指定断边、零撕裂、剪刀回位和双钳无残留接触。单项失败保留在分母中。

## 第一轮 · 减小对准期间的试片移动

[第一轮方案](../config/task/bilateral_motion_v1.json)仅在真实纠偏后、第三剪复查期、剩余牵拉量不高于 0.100 mm 且应变高于目标死区时分段减载。第 348、351、354 步的调整上限分别为 0.0125、0.005、0.005 mm。更严格的已有约束继续生效，没有增加等待时间或反馈次数。

E 反向和 E 邻域反向的[原始峰值](../validation/task/bilateral_reserve_v1/path.json)分别为 0.07053 和 0.05708 mm，分段减载后降至 0.02531 和 0.02301 mm。代价是部分工况的后段应变离目标更远。例如 E 邻域反向在第 356 和 427 步的平均绝对误差由 0.01063 增至 0.01168。这里的应变是模型量。

12 组挑战全部通过预载、报警和重新抓持，但只有 11 组通过第四剪及释放。4 个对照均通过。I 反向在张刀结束时只移动了 0.01220 mm，随后 15 步推进过程中继续移位，闭合前残差达到 0.05629 mm，尖端误差 0.05227 mm。程序停在第三剪之后。[第一轮证据](../validation/task/bilateral_motion_v1/summary.json)与[逐组表](../validation/task/bilateral_motion_v1/summary.csv)保留此次停机。

## 第二轮 · 在推进前更新方向

[第二轮方案](../config/task/bilateral_motion_v2.json)在原有第四次张刀结束时读取最近两个三步位移。仅当原有判断未更新目标、没有回移，且两位移同向、后段幅度增大、净偏移仍在向外增长时，才朝当前测点修正。改变量最多 0.0125 mm，冲程最多 2 mm。判定时没有使用推进或闭合后的数据。

| 触发修正的工况 | 第一轮残差 mm | 第二轮残差 mm | 第一轮尖端误差 mm | 第二轮尖端误差 mm |
|---|---:|---:|---:|---:|
| E 反向 | 0.03702 | 0.02455 | 0.04103 | 0.02855 |
| E 邻域反向 | 0.03354 | 0.02115 | 0.03755 | 0.02514 |
| I 反向 | 0.05629 | 0.04414 | 0.05227 | 0.04011 |

其余 13 组运动指令相同。两轮有 15 组的试片、牵拉末端与中线应变记录完全相同。I 反向在第一轮停机，第二轮继续完成了第四剪和释放。

[核验程序](../scripts/analysis/verify_bilateral_motion_v2.py)逐组检查第 374 步及此前的试片节点、牵拉末端、应变和剪刀命令，再独立重建目标、逆解所产生的末端位姿和闭合误差。无修正时要求指令及全程轨迹保持一致。[第二轮证据](../validation/task/bilateral_motion_v2/summary.json)包含各时点和运动指令摘要，另有[逐组表](../validation/task/bilateral_motion_v2/summary.csv)。

## 复现

先按[上手指南](GETTING_STARTED.md)设置本机环境。两批采集都要求新的输出目录。严格跨批配对需将 `$archive` 指向含 `factorial01` 和 `stress01` 的 2.12 原始存档，将 `$pilot` 指向 2.13 原始存档。第二轮比对另需与第一轮记录哈希相符的 `$reference`。JSON、CSV 是摘要，不能代替原始证据。单独复跑完整任务可使用演示入口，无需这些旧目录。

```powershell
$py = '.\.venv\Scripts\python.exe'
$root = Join-Path $env:TEMP ('motion-' + [guid]::NewGuid().ToString('N'))
& $py -B scripts/project.py sim-python -- scripts/task/run_bilateral_motion_v1.py --workers 4 --out "$root\v1"
if ($LASTEXITCODE) { throw 'Inspect v1 collection' }
& $py -B scripts/analysis/verify_bilateral_motion_v1.py "$root\v1" --archive $archive --pilot $pilot --out "$root\v1.json" --csv "$root\v1.csv"
if ($LASTEXITCODE) { throw 'Inspect v1 evidence' }
& $py -B scripts/project.py sim-python -- scripts/task/run_bilateral_motion_v2.py --workers 4 --out "$root\v2"
if ($LASTEXITCODE) { throw 'Inspect v2 collection' }
& $py -B scripts/analysis/verify_bilateral_motion_v2.py "$root\v2" --archive $reference --out "$root\v2.json" --csv "$root\v2.csv"
if ($LASTEXITCODE) { throw 'Inspect v2 evidence' }
```
