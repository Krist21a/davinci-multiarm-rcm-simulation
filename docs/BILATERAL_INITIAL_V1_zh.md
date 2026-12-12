# Phase 2.10 · 双钳初始落点与全程抓持复核

**开发组从闭钳开始到滑移前，两把钳逐帧都有至少两个深点的工况从 4/16 提高到 16/16。连同重抓后的持续抓持和最终释放一起要求，结果从 4/16 提高到 15/16。** 原来能完成的一组薄片工况改为停机，故开发组完成释放的总数仍是 15/16，未达到登记的全部保留条件。没有替换历史版本或调整签署门槛。

**新的四组里只有一组同时达标。** 两组在初始区间只有一个足够深的受压点，却能完成抓取、四剪和释放。另有一组夹持达标，在第四剪闭合前触发定位保护。运动完成、深处夹持和报警类型要分别报告。

| 工况 | 初始区间双钳达标 | 恢复牵拉 | 重抓后达标并释放 | 两区间达标并释放 | 两区间达标且主报警为滑移 |
|---|---:|---:|---:|---:|---:|
| 开发组 0.50 mm | 8/8 | 8/8 | 7/8 | 7/8 | 3/8 |
| 开发组 0.70 mm | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| **开发组合计** | **16/16** | **16/16** | **15/16** | **15/16** | **11/16** |
| 上轮新工况，本轮作历史复查 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |
| 本轮预留新工况 | 2/4 | 4/4 | 3/4 | 1/4 | 1/4 |

开发组交叉使用接触层 0.50、0.70 mm，摩擦系数 0.40、0.90，初始指令 2.50、3.60 mm，PSM1 沿边滑移 ±0.40 mm。历史组 A 和 B 分别沿用 0.55、0.65 mm 两对工况。另有正常、PSM3 松钳、PSM1 双向滑移 4 个对照，材料和两把牵拉钳的完整轨迹哈希全部复现。12 对正反向扰动各自的前 285 步和准备过程匹配。对照、无剪切先导和额外诊断均不进入上表。

开发组薄片的四个正向滑移都同时触发浅咬和滑移信号。原报警优先级把主报警判为 `weak`，因而原始结果保留 `rejected`。这四组实际完成了恢复、四剪、回位与无接触释放。表中最后一列仍按更严格的主报警要求计数。

## 怎样核对双钳抓持

对照[上轮记录](BILATERAL_CONTINUOUS_V1_zh.md)，先查 PSM1 的初次落点，再把第四剪的定位单独复核。所有数据都来自同一无标记合成测试片。夹持由相对的钳口网格、接触层和摩擦模型产生。标记球、离尖端的球形距离和固定到 TCP 的材料绑定都不作为抓持依据。

**深点**须出现在仿真的接触记录里。用每步的材料坐标、钳口位姿和闭合三角网格重新计算相对内表面，确认节点位于两侧之间，到各侧的距离均在零与接触层半厚之间。沿当前变形片边插值，沿片内方向测得至少 2.50 mm 才计入。接触层半厚减去到该侧的距离是这一侧的压缩余量，双面余量取两侧较小值。

1. 初始区间包括接受的闭钳快照和扰动前全部 285 个物理步，覆盖预载、保持和前两剪。每把钳每帧至少两个深点。预载时每把钳外拉 0.20 mm，至少 3 个持续接触节点的跟随中位数须达到 0.16 mm。
2. 注入滑移后检查报警、松开、撤出、空钳移动和重新闭合。单列此间另一把支撑钳的深点数。被扰动钳主动张开期间没有持续夹持要求。只允许一次恢复，重载跟随率至少 80%。
3. 重抓区间从实际重新闭合起，直至剪刀回位。每把钳每步至少两个深点。合格还需要检出规定信号、实际恢复牵拉、完成四剪、确认 18 条预期约束失效并无接触释放。停机组只报告已观察区间，计入原分母。主报警必须是滑移的原始判据另计。

两区间都合格不要求始终由相同的两个节点承载。逐帧的第二深节点深度与两个深点的压缩余量按不同顺序计算，前者按深度排序，后者只在已达深度的节点中按余量排序。应变、压缩余量和材料跟随都不能换算成实测夹持力。

## 初始落点怎样选出

[无剪切登记](../config/task/bilateral_initial_v1.json)保留上轮 PSM3 落点与全部运动、接触和试牵拉参数。先运行 12 组，再对正向偏移全部失败的浅入位薄片单独登记 [4 组反向试验](../scripts/task/run_bilateral_initial_reverse_v1.py)。两批各含一次正常对照，预载的全部材料和钳口轨迹与原对照相同。两批共 16 组均完成无损释放，其中 11 组符合额外的深点要求，含两个对照。候选须在该类的所有测试片上通过闭钳和 128 步预载，按全区间最差的 PSM1 第二大双面余量选择。

| 初始深度指令 | 接触层 | 沿边偏移 | 通过数 | 最差第二大余量 |
|---|---|---:|---:|---:|
| 2.50 mm | 0.50 mm | +0.05、+0.10、+0.15 mm | 0/3 | 均为 0 |
| 2.50 mm | 0.50 mm | −0.05 mm | 0/1 | 0 |
| 2.50 mm | 0.50 mm | **−0.10 mm** | 1/1 | **0.12789 mm** |
| 2.50 mm | 0.50 mm | −0.15 mm | 1/1 | 0.10018 mm |
| 3.60 mm | 0.50、0.70 mm | −0.20 mm | 2/2 | 0.09364 mm |
| 3.60 mm | 0.50、0.70 mm | **−0.25 mm** | 2/2 | **0.11655 mm** |
| 3.60 mm | 0.50、0.70 mm | −0.30 mm | 2/2 | 0.10752 mm |
| 3.60 mm | 0.50、0.70 mm | +0.15 mm | 1/2 | 0 |

**第 7 步的差别。** 0.50 mm 接触层、摩擦系数 0.40、初始指令 2.50 mm 时，既有探测策略把入位指令校正到 3.20 mm。上轮原落点的节点 195 到片边仍有 2.811 mm，仿真却已不再报告它受到双面夹持。沿片边从 1.40 mm 移到 1.30 mm 后，对应深度 2.706 mm，节点 171 和 195 都在双面接触集合中。深度达标与实际夹持必须同时检查。

[完整试验登记](../config/task/bilateral_initial_cut_v1.json)冻结两轮结果。接触层从 0.50 到 0.55 mm 时，浅入位偏移从 −0.10 mm 线性减至零。初始指令从 3.40 到 3.60 mm 时，在前一结果与 −0.25 mm 之间线性过渡，区间外取相邻端值。偏移只作用于 PSM1 初始空钳落点。确认撤出且无接触后，恢复沿边 1.40 mm，再按当前片边和原重抓规则重新进钳。

### 开发组的夹持余量

初始区间共 4,576 帧、115,546 条双面接触记录。重抓后至回位或停机共 3,100 帧、76,052 条。各区间内 PSM1 始终有至少两个相同的深点，PSM3 至少五个。PSM1 主动松钳至再次闭合前，PSM3 每帧至少五个深点。初始外拉 0.20 mm 时，最小材料跟随中位数为 0.17093 mm，超过 0.16 mm 要求。

| 区间 | PSM1 第二深点最小深度 | PSM3 第二深点最小深度 | PSM1 最少双面接触点 | PSM3 最少双面接触点 |
|---|---:|---:|---:|---:|
| 闭钳及扰动前 | 2.689 mm | 2.776 mm | 9 | 14 |
| 重抓闭合后 | 2.735 mm | 2.783 mm | 9 | 14 |

两轮均完成释放的 14 组中，第三、第四剪复核末步的模型应变相对目标 0.110 的平均绝对误差从 0.01130 变为 0.01127。只比较同一批有完整读数的工况，不给缺失的末次读数补零。

## 第四剪单独复核

先按原规则检查张开结束时材料目标相对规划点的偏移，达到 0.050 mm 就停止推进。仅在通过这道检查、第四剪预测偏移达到限值、张刀后距离原目标更近且张刀期间位移在当前偏移方向上的投影为负时，保留原来实测的瞄点。其余情况沿用既有刷新规则。闭合前仍要求材料相对指令目标和相对实测刀尖的误差分别小于 0.050 mm。没有增加运动次数、等待步或推进距离。

| 代表工况 | 实际结果 |
|---|---|
| 厚片 0.70 mm、摩擦 0.90、3.60 mm、反向 | 上轮张刀结束偏移 0.05188 mm。本轮改动初始落点后偏移 0.03886 mm，未触发刷新，闭合前实测尖端误差 0.03177 mm，完成释放。 |
| 薄片 0.50 mm、摩擦 0.40、3.60 mm、反向 | 本轮张刀前偏移 0.05014 mm，张刀结束为 0.05162 mm。第 374 个常规步停止，未执行第四次推进和闭合。前三剪到第 7 行，共 14 条预期约束失效，没有回位和释放记录。 |
| 历史组 A 反向 | 与上轮至第四次张开结束的 449 帧材料和牵拉钳位姿完全相同。张开前后距离从 0.02786 mm 减至 0.01291 mm，预测偏移 0.07581 mm。本轮实际保留原瞄点，闭合前目标残差从 0.05632 mm 降至 0.04659 mm，实测尖端误差从 0.05231 mm 降至 0.04258 mm，完成释放。 |

历史组 A 的配对能区分两种瞄准指令。厚片与薄片两组在张刀前就有不同的材料轨迹，不能把它们的变化归于第四剪的瞄准分支。

## 未参与选参的两对工况

- C 组使用 0.525 mm、摩擦系数 0.60、初始指令 3.20 mm、沿边滑移 ±0.375 mm。两组初始偏移均为 −0.05 mm。正向完整通过。反向的第四剪预测偏移只有 0.01325 mm，未触发刷新。实际推进后目标偏移 0.05639 mm，实测尖端误差 0.05239 mm。第 389 个常规步停止，未执行第四次闭合。两把钳在已观察期间均达到两个深点。
- D 组使用 0.625 mm、摩擦系数 0.75、初始指令 3.50 mm、沿边滑移 ±0.425 mm。线性插值得到 −0.125 mm。两组 PSM1 从闭钳起到扰动前 285 步结束都只有节点 171 达到深度要求，第二深受压点的最小深度为 1.819 mm，重抓之后达标且完成释放。该对照说明入位偏移在标定点之间做线性插值，无法保证第二个深点落在受压区。

## 额外配对诊断

主批次出现新的薄片停机后，单独[登记第二候选](../scripts/task/run_bilateral_initial_alternate_v1.py)。按无剪切试验原排名，只把这一对薄片工况的初始沿边偏移从 −0.25 mm 改成 −0.30 mm。重新运行正常对照、未改动的反向停机对照及两个试验方向。两次对照的轨迹哈希与原记录一致，两个试验方向在扰动前的轨迹也相同。

- 反向组第四剪张开结束的偏移从 0.05162 mm 降至 0.04253 mm，闭合前实测尖端误差 0.04665 mm，完成释放。
- 正向组对应数值为 0.01238 mm 和 0.01634 mm，完成释放。主报警仍为 `weak`。

[诊断复核](../scripts/analysis/verify_bilateral_initial_alternate_v1.py)确认两组均符合双区间和释放要求，按主报警规则仅 1/2 通过。[诊断结果](../validation/task/bilateral_initial_v1/alternate.json)独立保留。这项改动只在一对已知开发输入上试过，不能回填原 16 组，也不能认定该偏移对其他工况更好。

## 复现与证据

从[已配置的仓库根目录](GETTING_STARTED.md)运行。先保留 [Phase 2.9](BILATERAL_CONTINUOUS_V1_zh.md) 完整主批次的原始目录，包含 `nominal/support.npz` 和 `new_a_minus/support.npz`。将其路径放入当前 PowerShell 的 `$archive` 变量。先导复核需要原正常对照，剪切复核需要原第四剪停机轨迹。仓库摘要只保存结果和哈希。新采集不得覆盖原目录。完整批次绑定仓库内已冻结的先导摘要。

```powershell
$py = '.\.venv\Scripts\python.exe'
$root = Join-Path $env:TEMP ('initial-' + [guid]::NewGuid().ToString('N'))
& $py -B scripts/project.py sim-python -- scripts/task/run_bilateral_initial_v1.py --workers 4 --out "$root\pilot"
if ($LASTEXITCODE) { throw 'Pilot collection failed' }
& $py -B scripts/analysis/verify_bilateral_initial_v1.py "$root\pilot" --reference "$archive\nominal\support.npz" --out "$root\pilot.json"
if ($LASTEXITCODE) { throw 'Inspect pilot evidence' }
& $py -B scripts/project.py sim-python -- scripts/task/run_bilateral_initial_reverse_v1.py --workers 4 --out "$root\reverse"
if ($LASTEXITCODE) { throw 'Reverse collection failed' }
& $py -B scripts/analysis/verify_bilateral_initial_v1.py "$root\reverse" --reverse --reference "$archive\nominal\support.npz" --out "$root\reverse.json"
if ($LASTEXITCODE) { throw 'Inspect reverse evidence' }
& $py -B scripts/project.py sim-python -- scripts/task/run_bilateral_initial_cut_v1.py --workers 4 --out "$root\screen"
if ($LASTEXITCODE) { throw 'Inspect screen output' }
& $py -B scripts/analysis/verify_bilateral_initial_cut_v1.py "$root\screen" --archive $archive --out "$root\summary.json" --csv "$root\summary.csv"
if ($LASTEXITCODE) { throw 'Inspect comparison evidence' }
Write-Output $root
```

- [首批先导](../validation/task/bilateral_initial_v1/pilot.json)和[反向试验](../validation/task/bilateral_initial_v1/reverse.json)记录所有候选、拒绝条件和两把钳的逐段最差值。[先导复核](../scripts/analysis/verify_bilateral_initial_v1.py)重建闭钳、试牵拉、预载和释放。
- [完整采集](../scripts/task/run_bilateral_initial_cut_v1.py)和[独立复核](../scripts/analysis/verify_bilateral_initial_cut_v1.py)分别实施与核查落点、时序、接触、剪切及报警。[离线测试](../scripts/tests/test_bilateral_initial_v1.py)覆盖单帧失守、选参、深度重算、误差边界和计分。
- [逐组表格](../validation/task/bilateral_initial_v1/summary.csv)的 `pre_pass` 为初始区间，`continuous_pass` 为重抓后持续达标并完成释放，`both_pass` 要求两者同时成立。`completed` 沿用原主报警规则。[详细摘要](../validation/task/bilateral_initial_v1/summary.json)保留全部工况的哈希、原始结果、材料跟随、区间内始终达到深度的节点编号及定位误差。

核查上述额外诊断时，先保留仓库中绑定的完整试验摘要，再执行以下两条命令。

```powershell
& $py -B scripts/project.py sim-python -- scripts/task/run_bilateral_initial_alternate_v1.py --workers 4 --out "$root\alternate"
if ($LASTEXITCODE) { throw 'Inspect diagnostic output' }
& $py -B scripts/analysis/verify_bilateral_initial_alternate_v1.py "$root\alternate" --out "$root\alternate.json"
if ($LASTEXITCODE) { throw 'Inspect diagnostic evidence' }
```

## 适用范围与下一步

48 个仿真实例均已退出。记录未见材料撕裂、碰撞拦截或运动失败。这里的 48 次包括重复对照与额外诊断，不能作为独立样本估计现实成功率。夹持验证依赖仿真真值、离散网格和合成接触参数，不能排除节点之间的局部穿插，也不能证明真实器械的夹持性能。

下一步优先把初始双深点检查放到试牵拉之前。针对 D 组从闭钳就缺少第二个深点的问题，先依据实际钳面覆盖和片边位置拒绝浅咬，在空钳时重新定位，保留原动作预算。另行检查第四剪推进期间材料加速造成的预测误差。已观察过的 C、D 组只用于开发复查，再预留独立输入。
