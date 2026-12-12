# Phase 2.2 · 双钳牵拉下的三臂剪切

PSM1 和 PSM3 从两侧夹紧同一张测试片，各外拉 0.20 mm。保持 120 步后，PSM2 沿中缝剪切四次。剪刀闭合退回准备位，随后两侧松开并撤离。该场景使用[双面接触抓持](BILATERAL_GRIP_V1_zh.md)，未启用工具与节点固连。

两轮独立启动的本机仿真都完成了标称 9 mm 的中缝剪切。这里用材料坐标计长，每行的初始间距为 1 mm。变形后切口在画面中的长度会随牵拉改变。

## 复现

按[本机设置](GETTING_STARTED.md)准备项目虚拟环境和 CoppeliaSim Edu 4.10.0。在仓库根目录用 PowerShell 运行以下命令。每次使用新的输出目录，仿真和复核都成功后再查看结果。

```powershell
$py = '.\.venv\Scripts\python.exe'
$out = Join-Path $env:TEMP ('bilateral-cut-' + [guid]::NewGuid().ToString('N'))
& $py -B scripts/project.py sim-python -- scripts/task/run_bilateral_cut_v1.py --out $out
if ($LASTEXITCODE) { throw "Simulation stopped. Inspect $out" }
& $py -B scripts/analysis/verify_bilateral_cut_v1.py $out
if ($LASTEXITCODE) { throw "Verification failed. Inspect $out" }
Write-Output $out
```

[运行器](../scripts/task/run_bilateral_cut_v1.py)启动独立的无界面实例并在结束时关闭。默认使用本机 24783 和 24803 端口。程序安装位置不同可在脚本名后加 `--launch-simulator` 和可执行文件路径。仿真器只在临时副本中加载[抓持模块](../src/tissue/bilateral_contact_v1.lua)和[切口侧壁渲染](../src/tissue/bilateral_cut_rim_v1.lua)，不会保存或覆盖原始场景。旧的未切割演示和已封存任务保持原样。

- `01_loaded.png` 至 `11_clear.png` 是仿真器直接导出的俯视图，文件名含 `reverse` 的图从另一面观察。诊断相机仅显示片面前后约 7 mm 的范围，周围前景和部分器械杆被裁去。两把牵拉钳的标记球隐藏。
- `10_ready.png` 显示切口和撤回的剪刀。`psm1_after_cut_side.png` 与 `psm3_after_cut_reverse.png` 显示松开前的钳口。
- `protocol.json` 记录启动前的参数和源码哈希。`result.json` 记录动作、抓持、应变、剪刀闭合事件和仿真器退出情况。若中途拒绝动作，先看 `phase` 和 `error`。
- [离线复核器](../scripts/analysis/verify_bilateral_cut_v1.py)读取原始边表、逐步记录和 14 份网格快照。它重新计算两把钳的接触、初始牵拉跟随量、每次剪切损伤和终点，单独运行无需连接仿真器。

## 本机结果

[预先记录的判据](../config/task/bilateral_cut_v1.json)规定四次闭合的终点、最大推进量、抓持条件和失败时的停止行为。[验证摘要](../validation/task/bilateral_cut_v1/summary.json)包含本次输出文件哈希与完整回归统计。

| 剪刀闭合次数 | 连续切开的材料行数 | 本次中缝断边 | 闭合后中线应变 |
|---|---:|---:|---:|
| 1 | 3 | 6 | 0.1049 |
| 2 | 5 | 4 | 0.1150 |
| 3 | 7 | 4 | 0.1223 |
| 4 | 9 | 4 | 0.1313 |

- 从预载开始到剪刀回到准备位共监测 442 步。每步均检查来自闭合时的同一批节点。PSM1 有 9 个节点持续受压，PSM3 有 7 个。两侧每步最深受压点距当前片边的最小值分别为 2.716 和 3.628 mm。
- 初始预载时，持续受压区域的外移中位数分别为 0.200 和 0.172 mm。右侧有滑移。全部监测步的中线应变为 0.0711 至 0.1318。
- 18 条断边全部位于目标中缝，每行一条横边和一条对角边。无意外撕裂、额外接缝释放、运动失败或碰撞拦截。两把牵拉钳松开后接触数归零，至退出完成边表保持不变。
- 第二轮增加逐步应变检查、剪前目标复核和双面取景。两轮的动作指令、七个检查点的节点坐标及断边表完全一致。两次运行使用同一标称场景，不能据此推断扰动条件下的成功率。

## 边界

剪切规划使用仿真节点和标定的运动学模型，根据剪刀转轴与工具尖端的偏移调整方向。每次闭合前复核尖端位置、刀片扫掠范围和下一行余量，沿用原控制器的刀片扫掠切断约束。画面只用于检查。当前没有通过视觉估计切口终点，也没有动态调节牵拉、自动重抓或扰动恢复。

测试片是非解剖的离散位置动力学模型。0.60 mm 接触层厚度和 0.7 摩擦系数均为建模假设。应变是无量纲的模型读数，不能换算成实际组织受力。此结果仅用于机械流程的仿真集成验证。
