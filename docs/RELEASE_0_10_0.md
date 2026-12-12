# v0.10.0 · Phase 2 研究预览

2026-12-13 · [版本附件](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/v0.10.0) · [安装与复核](GETTING_STARTED.md) · [开发路线](DEVELOPMENT_ROADMAP_zh.md)

**已知工况可以复现，新工况仍有失败。** 双钳机械任务和有标记视觉任务在不同的试片配置下运行。前者使用仿真坐标控制和双钳接触求解，后者用相机图像控制定位、推进、复查和停刀。两者尚未整合为同一套带视觉反馈的双面接触系统。

| 试验 | 结果 | 解释 |
|---|---:|---|
| [无剪切预载](BILATERAL_TRANSFER_V1_zh.md) | 8/8 | 实测材料跟随、压缩余量和松钳 |
| [三臂运动筛查](BILATERAL_MOTION_V1_zh.md) | 15/16 → 16/16 | 保留第一次 I 反向的第四剪停机 |
| [双钳机械里程碑](BILATERAL_DEMO_V2_zh.md) | 8/8 | 新实例复现，7 组含滑移重抓。首次摘要字段顺序故障单列 |
| [有标记后段定位和闭环](PHASE2_VISUAL_zh.md) | 4/6 → 6/6 | 每批 33 张后段工作图，最大高估 0.07818 → 0.05104 mm。两轮均有 6 组完成物理回位 |
| [独立机械工况](BILATERAL_HOLDOUT_V1_zh.md) | 2/4 | J 正反两次均在扰动前停止，PSM3 跟随 0.15576 mm，要求 0.160 mm |
| [独立视觉工况](PHASE2_VISUAL_zh.md) | 3/4 | 2.85°、2 mm 首剪上限时，第 9 行部分断开，复查未知，未获回位许可 |

两项独立验证都未达到全组通过的目标。视觉试验中的 +0.070 mm 为有符号总高估上限。独立组最大低估幅度 0.33381 mm。没有据此认定边界本身达到相同精度。本版保留此前的研究结论和用户签署的门槛。无标记 Q3、历史 3.2 和解剖定位状态不变。

## 查看演示和复核数据

| 附件 | 用途 |
|---|---|
| `three-arm-replay.html` | 单文件浏览器回放。8 组、109 个关键时刻、350 张仿真原图。选 H 正向，切到 PSM1 卸载退出，再检查 PSM3 侧面 |
| `bilateral-milestone.zip` | 回放、8 组原始数组、图像、报告。解压后使用下方离线入口 |
| `bilateral-holdout-public.zip` | 4 组独立机械工况。只移除两处失败记录中堆栈的本机路径前缀，[对照记录](../validation/task/bilateral_holdout_v1/public.json)列明对应哈希 |
| `marked-visual-evidence.zip` | 有标记试验的原始输入、评分数据、命令及结构记录。使用[专用解包器](PHASE2_VISUAL_zh.md)恢复。三个批次共 728 个文件，按内容去重为 409 份 |
| `SHA256SUMS.txt` | 上述四个文件的 SHA-256 |

在本版源码目录使用 PowerShell。先根据[安装指南](GETTING_STARTED.md)准备环境。以下命令只复核已下载的机械里程碑，不会启动模拟器。

```powershell
$py = '.\.venv\Scripts\python.exe'
$archive = Join-Path $HOME 'Downloads\bilateral-milestone.zip'
$dir = Join-Path $env:TEMP ('milestone-' + [guid]::NewGuid().ToString('N'))
Expand-Archive -LiteralPath $archive -DestinationPath $dir
& $py -B scripts/project.py demo --profile milestone --out $dir --verify-only
if ($LASTEXITCODE) { throw 'Evidence mismatch' }
```

## 版本检查

- [严格回归](../validation/safety/regressions_phase2_release_v0_10_0.json)使用 Python 3.13.5、锁定依赖、Lua 5.4、回归数据和本机外部冻结文件。1,159 项测试通过，失败、错误和跳过均为 0。公开数据包不含单独授权的训练环境和本地 DLL。
- 同一工作站仅导出 Git 跟踪文件，另用已安装的锁定环境运行一般回归。1,159 项中通过 1,157 项，2 项因缺少原始数据跳过。该副本成功核验从发布 ZIP 解压的全部 8 个机械演示工况及回放文件。
- M7 复核 195 项依赖和 52 条回执。原配对比较仍为 0 胜、11 平、1 负。此项检查没有从图像重新运行 M7。旧版跨环境数值限制仍见 [v0.9.0](RELEASE_0_9_0.md)。
- 三批视觉数据均从发布包恢复。独立视觉批次的失败结论和完整评分 JSON 在本机逐字节复现。独立机械批次的公开数据重算得到相同结果。两批未通过的独立验证会在写完报告后返回 1。

## English summary

The eight-case mechanical milestone reproduced the simulated grasp, retraction, cut sequence, recovery and release. The separate marked benchmark verified all six paired development runs after updating its optical working limit. The update changed sweep checks while the executed joint commands stayed the same. On previously unused inputs, two of four mechanical trials and three of four visual trials passed. The two mechanical stops occurred during preload. One visual trial reached 8 complete rows with a partially cut ninth row and no withdrawal permit.

For a quick inspection, open `three-arm-replay.html` locally. To audit the mechanical milestone, extract `bilateral-milestone.zip` and run the command above. Use `scripts/data/phase2_evidence.py restore` and the [visual replay instructions](PHASE2_VISUAL_zh.md) for the marked data. These are non-anatomical simulations. The results do not establish measured tissue force, physical hardware performance or clinical suitability.
