# 从光学前缀到闭环剪切 · Phase 2.16–2.18

**在 6 个已知条件下，有标记视觉闭环全部到达并核实 9 mm 终点。在 4 个新条件下，3 个通过，另 1 个停在完整 8 mm。** 试验没有解锁无标记控制。

## 可比观测从哪里来

[前一轮审计](PHASE2_MARKED_LATE_MARGIN_zh.md)在 M6 v3 和 M7 中找到了 72 张可评分后段工作帧，全部停留在 7 mm。历史 3.2 批次仅在 6 和 8 mm 有七张参考帧，原有超限结论保持不变。本次重新启动独立的有标记铰链试片场景，使用原来的图像读数、运动学和终点判据。没有续跑封存批次。

本次视觉试验沿用有标记 M5-v4 的试片固定和牵拉模型。[双钳机械演示](BILATERAL_DEMO_V2_zh.md)使用离散双面接触和无标记试片，两项结果分开统计。本次有标记闭环的定位和停刀使用图像，牵拉准备、应变和抓持监测仍有非视觉信号。

- 交叉设计采用 2.90°、3.00°、3.10° 三个工作偏航角。每个角度测试 2 和 3 mm 的首剪推进上限。首剪后每次最多再推进 2 mm。光学复查给出实际前缀，控制器不能从首剪上限推定进度。
- 工作图为 1280 × 960 RGB-D，视场角 70°。闭钳回到入口后使用 2560 × 1920、20° 的复查图。图像用于重建材料工作轴、目标位置、外侧印刷站点和三标记刀尖。每次闭合都重新取图检查扫掠余量。
- 独立评分先从图像复算上述结果，再按图像哈希、时刻、关节和开合状态匹配保留的试片节点、末端和结构边表。对每次推进使用原逆解器重算命令。只有主视图签发 TARGET(9)，结构前缀、最远完整行和部分行都为 9，闭钳回位后边表不变，才认可终点。保留 5 剪预算和原碰撞、应变及 RCM 限制。

## 误差与修正

沿工作轴比较第 10 行保护边界到刀尖的剩余距离。用材料边界估计减去同一行的真实中心，加上实际末端减去光学刀尖，得到有符号误差。正值代表高估可前进距离。原零噪声上限为 **+0.070 mm**，没有设置对称的低估通过线。下表同时给出最小值和平均绝对误差，便于判断保守程度。多帧属于同一轨迹，不能按帧数计算独立成功率。

[图像算法](../scripts/vision/phase2_work.py)将工作图中边界像素的半宽、半高沿工作轴投影。相机坐标中，边界深度为 z、焦距为 f 像素、单位工作轴为 u 时，沿轴预留量为 `z × (|uₓ| + |uᵧ|) / (2f)`。仅在光学前缀 6 至 8 mm 时从工作限位中扣除。该量描述固定深度下像素覆盖的投影范围，不能界定形变或相机标定造成的全部误差。未改变目标、工具姿态或原有余量。

## 2.16 · 同图对照

[登记方案](../config/task/phase2_optics_v1.json) · [6 组评分](../validation/task/phase2_optics_v1/summary.json)

这 6 组仍用原视觉算法控制，候选限位只做旁路计算。126 次曝光中，33 张后段工作帧均可评分，未发现重复的图像文件。每个前缀在三个工作角度下都有张刀和闭刀画面。光学前缀分别为 0 → 2 → 4 → 6 → 8 → 9 和 0 → 3 → 5 → 7 → 9。全部闭钳回位，结构与复查相符。3.10° 下两组分别有 3 张和 1 张工作帧超限，所以原始完整验收为 **4/6**。

| 前缀 mm | 帧数 | 原最大高估 mm | 候选最大高估 mm | 原平均绝对误差 mm | 候选平均绝对误差 mm | 候选最大低估幅度 mm |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 12 | 0.06672 | 0.03968 | 0.10580 | 0.10891 | 0.28504 |
| 7 | 12 | 0.07230 | 0.04572 | 0.10530 | 0.09645 | 0.23458 |
| 8 | 9 | 0.07818 | 0.05104 | 0.11476 | 0.10564 | 0.25234 |
| 全部 | 33 | 0.07818 | 0.05104 | 0.10806 | 0.10349 | 0.28504 |

候选限位在这批图像上的高估超限数为 0/33，低估帧从 11 张增加到 15 张。6 mm 的平均绝对误差小幅增加。即使修正后，仍有 18 张图的材料边界分量单独超过 +0.070 mm，刀尖分量抵消了其中部分误差。该上限只约束两项之和，因此不能从结果推出材料边界本身达到 0.070 mm 精度。

## 2.17 · 在剪切控制中使用视觉余量

[登记方案](../config/task/phase2_visual_control_v1.json) · [接入后的评分](../validation/task/phase2_visual_control_v1/summary.json)

重开 6 个场景。各工况首张工作图与对应的开发输入逐字节相同。闭环从 RGB-D 获取当前材料位置和方向、刀尖和工具朝向，再根据光学前缀、剩余行程、目标和扫掠余量求取推进命令。每次推进后，闭合前都重新取图。复查读到 9 mm 并且主视图签发许可，才执行闭钳退出。

图像修正实际改变了 18 次扫掠余量计算，涵盖 9 次推进规划和 9 次闭合检查。最小闭合余量为 0.74533 mm。其他行程限制先起作用，因此 6 对运动命令全部相同，对应工作图和复查图也完全相同。不能把这两轮视为 12 条独立轨迹，也不能由此推断新策略提高了物理完成率。

[控制器测试](../scripts/tests/test_phase2_optics.py)另构造距闭合门槛仅 0.015 mm 的例子。图像修正为 0.030 mm 时，闭合请求在发送前被拒绝。丢失刀尖标记同样停止。两项均为单元测试，未计入仿真分母。

本批 6/6 通过，逐帧结果与 2.16 的旁路估计一致，均无超限。两批都完成了 6 次物理回位，变化在于工作限位是否符合原误差判据。

## 2.18 · 未参与开发的视角

[独立方案](../config/task/phase2_visual_holdout_v1.json) · [完整记录](../validation/task/phase2_visual_holdout_v1/summary.json)

固定图像算法、控制器和评分器后，将工作偏航角扩展至 2.85° 和 3.15°。22 张后段工作图与前两批无哈希重叠。该项验证没有达到全部四组通过的目标。

| 角度 | 首剪上限 mm | 光学复查记录 mm | 核验 |
|---|---:|---|---|
| 2.85° | 2 | 0、2、4、6、8、未知、备用视图未知 | 完整 8，部分 9，闭钳停止 |
| 2.85° | 3 | 0、3、5、7、9 | 通过 |
| 3.15° | 2 | 0、2、4、6、8、9 | 通过 |
| 3.15° | 3 | 0、3、5、7、9 | 通过 |

未通过的一组用完 5 次闭合预算。主图和备用诊断图均未签发 TARGET。独立结构表显示最后一行只断了一部分。程序保留闭钳状态，没有返回准备位，未计为完成。不能仅凭本次数据把不完全剪切归因于余量修正。

全部 22 张后段工作图的最大高估为 0.04563 mm，无高估越界。与相同图像的原估计相比，平均绝对误差从 0.15065 增至 0.15806 mm。14 张为低估，最大低估幅度从 0.30675 增至 0.33381 mm。8 张仍有材料边界分量单独越过 +0.070 mm。下一步应研究印刷站点投影与真实中线之间的差异，并单独检验接近终点时的低估影响。

## 复核和复现

按[安装指南](GETTING_STARTED.md)配置锁定环境，先恢复[公开回归数据包](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/data-offline-regression-v1)。原始 M5 注册依赖其中 51 个文件。保留仓库签入的原始摘要。

### 从发布附件恢复

下载 [v0.10.0](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/v0.10.0) 的 `marked-visual-evidence.zip`。相同字节的 NPZ 只存一次。下面示范恢复闭环集成批次并核验。可把 `$id` 换为 `phase2_optics_v1` 或 `phase2_visual_holdout_v1`。解包器验证整个存档和每个成员，目标目录必须是新目录。核验不需要启动 CoppeliaSim。

```powershell
$py = '.\.venv\Scripts\python.exe'
$id = 'phase2_visual_control_v1'
$zip = Join-Path $HOME 'Downloads\marked-visual-evidence.zip'
$out = Join-Path $env:TEMP ('recheck-' + [guid]::NewGuid().ToString('N'))
& $py -B scripts/data/phase2_evidence.py restore $zip $id --out "$out\raw"
if ($LASTEXITCODE) { throw 'Evidence restore failed' }
& $py -B scripts/analysis/verify_phase2_optics.py "$out\raw" --spec "config/task/$id.json" --out "$out\score.json"
$expected = if ($id -eq 'phase2_visual_holdout_v1') { 1 } else { 0 }
if ($LASTEXITCODE -ne $expected -or -not (Test-Path -LiteralPath "$out\score.json")) { throw 'Inspect the recorded gates' }
(Get-FileHash "$out\score.json").Hash -eq (Get-FileHash "validation/task/$id/summary.json").Hash
```

独立验证批次 `phase2_visual_holdout_v1` 应产生同一份未通过记录，评分器会在写完报告后返回 1。此时请继续检查输出文件哈希。这个退出码与报告内的 `qualified: false` 一致。

### 重新采集

下面以 2.16 为例。2.17 会核对本机首张工作图与开发记录的哈希。2.18 仅作复现，新的独立验证需另行登记。

```powershell
$py = '.\.venv\Scripts\python.exe'
$id = 'phase2_optics_v1'
$spec = "config/task/$id.json"
$out = Join-Path $env:TEMP ('optics-' + [guid]::NewGuid().ToString('N'))
$raw = Join-Path $out 'raw'
& $py -B scripts/project.py sim-python -- scripts/task/run_phase2_optics.py --spec $spec --out $raw --workers 3
if ($LASTEXITCODE) { throw 'Inspect simulator output' }
& $py -B scripts/analysis/verify_phase2_optics.py $raw --spec $spec --out "$out\score.json"
if ($LASTEXITCODE) { throw 'Inspect trial decisions and evidence' }
```

[采集入口](../scripts/task/run_phase2_optics.py) · [独立重算](../scripts/analysis/verify_phase2_optics.py)。核验要求输入和哈希一致。跨设备渲染或浮点差异可能导致重放被拒绝，请保存失败记录。
