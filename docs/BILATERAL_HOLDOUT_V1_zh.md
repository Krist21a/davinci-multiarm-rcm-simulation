# Phase 2.18 · 独立的双钳机械工况

**2/4 组通过。** K 的正反两组都从预载、滑移重抓走到第四剪及释放。J 的两次预载均被拦截，未发出剪切命令。因此不能宣称双钳在全部新条件下稳定。

[输入登记](../config/task/bilateral_holdout_v1.json) · [运行器](../scripts/task/run_bilateral_holdout_v1.py) · [全部结果](../validation/task/bilateral_holdout_v1/summary.json) · [有标记视觉工况的单独结果](PHASE2_VISUAL_zh.md)

在 [2.15 复现](BILATERAL_DEMO_V2_zh.md)之后，固定 2.14 第二轮的控制器和评分程序。两组此前未用于选参的厚度、摩擦、入钳和滑移量组合各取正反方向。每对共享准备动作、试拉结果与注入前的历史（计划注入时刻为第 285 步后）。四组是同一仿真试件上的工程检查，不能当作四个独立物体。

| 条件 | 压缩层厚度 mm | 摩擦系数 | PSM1 初始入钳 mm | 片边扰动 mm |
|---|---:|---:|---:|---:|
| J | 0.608 | 0.63 | 3.47 | ±0.392 |
| K | 0.672 | 0.67 | 3.53 | ±0.413 |

| 运行 | PSM1 预载跟随 mm | PSM3 预载跟随 mm | 第四剪对准峰值 mm | 第四剪尖端误差 mm | 结果 |
|---|---:|---:|---:|---:|---|
| J 正向 | 0.20002 | 0.15576 | — | — | 预载停止 |
| J 反向 | 0.20002 | 0.15576 | — | — | 预载停止 |
| K 正向 | 0.20002 | 0.19818 | 0.00835 | 0.01040 | 完成并释放 |
| K 反向 | 0.20002 | 0.19818 | 0.01432 | 0.01505 | 完成并释放 |

J 的 PSM3 在 0.050 mm 试拉的前两步均跟随 0.04920 mm，未触发首步预警。到 0.200 mm 完整预载时，7 个持续接触节点的中位跟随为 0.15576 mm，低于原门槛 0.160 mm。初始深点足够仍可能在后续加载中滑移。两次均停在正反扰动注入之前，实际只有一个不同的失败初始条件，不能据此推断扰动方向的影响。

预载、报警、重抓、深处接触、目标移动、四剪及最终释放均沿用 [2.14 判据](BILATERAL_MOTION_V1_zh.md)。一次失败保留在原方向和该对的分母中。不同视角的视觉闭环与本页无标记的接触仿真分别报告，不汇总为一项成功率。

## 核验依据

冻结的入钳核验程序从同级 `nominal` 目录读取两份入口网格。本批没有正常工况。[独立核验入口](../scripts/analysis/verify_bilateral_holdout_v1.py)先在原目录核实四个登记位置，再在临时目录加入 [PSM1](../validation/task/bilateral_holdout_v1/reference/psm1_entry.npz) 和 [PSM3](../validation/task/bilateral_holdout_v1/reference/psm3_entry.npz) 网格。两份网格与前两轮运动筛查和两轮复现的正常入钳记录逐字节一致，均不计入本批分母。

公开包只移除了 J 两份错误堆栈中的本机绝对路径前缀，保留函数、异常及原始测量。原始和公开文件的 SHA-256 对照见[去路径记录](../validation/task/bilateral_holdout_v1/public.json)。重算结果中这两处 `result_sha256` 不同，其余评分应相同。核验程序写完结果后以 1 退出，表示本批未通过全部工况。请检查报告，不能将退出码改为通过。

## 本机检查

先按[上手指南](GETTING_STARTED.md)配置环境。若从发布附件 `bilateral-holdout-public.zip` 中恢复文件，将 `$raw` 指向解压后含 `registration.json` 的目录，跳过仿真命令即可。所有输出都使用新路径。

```powershell
$py = '.\.venv\Scripts\python.exe'
$dir = Join-Path $env:TEMP ('holdout-' + [guid]::NewGuid().ToString('N'))
$raw = Join-Path $dir 'raw'
& $py -B scripts/project.py sim-python -- scripts/task/run_bilateral_holdout_v1.py --out $raw --workers 4
if ($LASTEXITCODE) { throw 'Inspect collection' }
& $py -B scripts/analysis/verify_bilateral_holdout_v1.py $raw --out "$dir\results.json"
if (-not (Test-Path -LiteralPath "$dir\results.json")) { throw 'Incomplete audit' }
Get-Content -Raw "$dir\results.json" | ConvertFrom-Json | Select-Object scheduled, qualified, by_pair, target_met
```
