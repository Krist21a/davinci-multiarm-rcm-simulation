# Phase 3 · 首刀视觉确认与遮挡停机

2026 年 12 月 13 日。**无遮挡时，5/5 次仿真首刀由控制器确认切通三行。尖端遮住第三行约 33.5% 至 42.4% 时，5/5 次因证据不足拒绝确认。** 每一对都有相同的实际断边、运动和双钳抓持轨迹。

本轮验证独立的首刀控制入口。试片为有印记的非解剖仿真材料。任务从双钳夹持开始，经过图像引导进刀和一次 PSM2 闭合，在剪刀闭合返回入口后结束。确认成功和证据不足都不允许继续进刀。

## 控制流程

[上轮旁路试验](PHASE3_SHADOW_CUT_zh.md)中，旧判据给出未知，侧壁程序只记录结果。[入口对照](PHASE3_ENTRANCE_WALL_zh.md)随后检查了预设半切、第四行误切和不同遮挡。此次将侧壁判读接入[独立的首刀控制入口](../scripts/task/run_phase3_first_confirmation.py)，原脚本和默认控制器保持不变。

1. 原控制器按既定轨迹预拉。切前第二帧仍须通过原有的完整试片检查。新的主判据只用于切后的第一次复核。
2. 保留[已核验的无闭合预演](../validation/task/phase3_shadow_preview_v1/summary.json)。实际闭合前，必须逐一匹配对应的 128 步预拉、前五帧和前三条运动指令。张开后重新确认刀刃方向、保护余量与工具标记。
3. PSM2 最多闭合一次，随后沿原路退到光学入口。复核要求剪刀闭合、保持静止、相机位姿正确、没有备用视角，且六帧取像与五次运动记录完整。
4. [主判据](../scripts/task/phase3_first_receipt.py)只从当前帧的 RGB、深度和远裁面距离读取前五行。前三行须连通，第四、五行须完整。满足条件时返回 `BELOW, 3`，表示在九行目标之前只确认前三行。其余读数返回 `UNKNOWN`，不确认进度。
5. 原有的单刀停止逻辑在复核入口截断状态机。确认后还须通过机械和结构检查，才能将本次单刀任务记为完成。判读未知时记录拒绝并保持停机。连接表用于机械监护与独立核查，不参与视觉判断。

## 先验收存档画面

[登记条件](../config/task/phase3_first_receipt_v1.json)要求 85 张画面全部走到预期的停止分支。每张图使用同一个合成的闭合返回状态，调用实际主判据和停机处理函数。完整试片帧在这里作为“切后仍未切开”的负例。该检查复用了既有开发数据，未启动新的仿真实例。

| 存档来源 | 确认 | 拒绝 |
|---|---:|---:|
| 仿真首刀切前与切后 | 5 | 5 |
| 三类预设缺口，无遮挡及遮挡物移到试片外 | 10 | 20 |
| 钳口横跨和尖端居中 | 0 | 30 |
| 尖端局部遮挡 | 0 | 15 |
| **合计** | **15** | **70** |

[全部 85 次重放](../validation/task/phase3_first_receipt_v1/summary.json)均符合预期。重放结果、判据版本、图像哈希与登记顺序共同绑定本次仿真。

## 实际仿真剪切

[配对试验](../config/task/phase3_first_confirmation_v1.json)沿用相同的五种双钳准备条件。每对使用两个新实例，两边都由 PSM2 实际闭合，试片不预设断边。两侧固定牵拉各 0.20 mm。遮挡组只在剪刀返回后的第六帧取像时，临时插入上一轮的等尺寸单片钳口网格副本。副本固定且没有碰撞响应，在同一仿真时刻移除。

独立复核重算图像引导的运动、双面接触、应变和 Lua 刀刃扫掠。每对的运动、试片与双钳轨迹、最终连接表、复核相机位姿、剪刀关节值和时间都须一致。遮挡率以第三行判读区域为分母，要求 10% 至 90% 被挡，且有连续 4 × 4 的近景遮挡区和 4 × 4 的原值可见区。测量遮挡率才使用配对图像，现场控制器每次只能读取本实例的当前帧。

## 结果与边界

[逐对复核记录](../validation/task/phase3_first_confirmation_v1/summary.json)中，无遮挡组完成首刀验收 5 次，遮挡组完成首刀验收 0 次。后者的 5 次拒绝均符合遮挡试验预期。不能把两个分母加起来报告为 10 次确认成功。

| 准备条件 | 试片厚度 | 无遮挡主判据 | 尖端遮挡第三行 | 遮挡主判据 |
|---|---:|---|---:|---|
| trial_e_minus | 0.575 mm | 确认三行 | 33.5% | 未知，停机 |
| near_f_plus | 0.685 mm | 确认三行 | 42.4% | 未知，停机 |
| fresh_i_minus | 0.655 mm | 确认三行 | 34.4% | 未知，停机 |
| near_e_minus | 0.565 mm | 确认三行 | 38.0% | 未知，停机 |
| trial_f_plus | 0.675 mm | 确认三行 | 41.8% | 未知，停机 |

无遮挡的第六帧与上轮实际仿真首刀的对应图像存档哈希逐一相同。旧判据重放这五帧时仍全部返回未知。新判据在无遮挡图上确认前三行切通、后两行完整。局部遮挡后，仍能看出前两行切通，第三至第五行均返回未知。两种分支都停在入口，没有执行第二刀、撤回至就绪位或释放试片。

10 次仿真各有一次 PSM2 闭合，只断开六条预定的中心连接。原生 Lua 扫掠重放与终态相同，未发生撕裂。张开后最小保护余量为 0.142 mm，最大刀刃方向误差为 4.364°。全部实例已退出并释放端口。

每次监测 294 步，共 2,940 步。按每步最深双面受压点计算，PSM1、PSM3 最小抓持深度分别为 2.714 和 3.632 mm。每一步分别至少有 2 和 4 个深达 2.50 mm 的双面受压点。没有触发牵拉调节。

这五种准备条件已用于开发。实际仿真首刀全都形成目标缺口，半切和误切的拒绝证据来自存档的预设对照。遮挡物为仿真钳口副本，尚未验证运动中的遮挡、其他缺口形状或连续剪切。下一步先做第二刀的进刀预演，核对切后视觉定位、保护余量和双钳稳定性，禁止第二次闭合。

## 离线复核记录

首版核查脚本在读取第六帧时使用了 `root[arm]`，普通目录路径不支持这种索引，程序在写出配对结果之前中止。[配对重放入口](../scripts/analysis/verify_phase3_confirmation_replay.py)让 `clear` 和 `tip` 两个组名的索引与路径拼接得到同一目录。重放前核对批次和原核查脚本的哈希。此次只修正目录访问方式，原始记录、阈值和评分逻辑保持不变，未重新执行仿真。

## 复核与复现

单元测试只用仓库中的代码和摘要。重放与原图浏览需要[项目环境](GETTING_STARTED.md)、以前的原始数据包和本机批次。新结果必须选择未使用的输出位置。

```powershell
$py = '.\.venv\Scripts\python.exe'
$old = '..\..\work\phase3-shadow-v1\cut01'
$control = '..\..\work\phase3-entrance-v1'
$run = '..\..\work\phase3-first-receipt-v1'
& $py -B -m unittest discover -s scripts/tests -p test_phase3_first_confirmation.py -v
& $py -B scripts/analysis/replay_phase3_first_receipt.py $old "$control\native01" "$control\partial01" --workers 4 --out "$run\replay_check"
& $py -B scripts/analysis/verify_phase3_confirmation_replay.py "$run\live01" --workers 3 --out "$run\check"
& $py -B scripts/analysis/view_phase3_first_confirmation.py "$run\live01" --out "$run\review.html"
```

独立复现时，下面的命令将分两批启动十个新的本机仿真实例，最多四个同时运行。程序检查已经封存的预演和重放记录。复跑数据用自己的核查输出并保留所有拒绝。

```powershell
& $py -B scripts/project.py sim-python -- scripts/task/run_phase3_first_confirmation.py --workers 4 --out "$run\repeat"
& $py -B scripts/analysis/verify_phase3_confirmation_replay.py "$run\repeat" --workers 3 --out "$run\repeat_check"
& $py -B scripts/analysis/view_phase3_first_confirmation.py "$run\repeat" --summary "$run\repeat_check\summary.json" --out "$run\repeat.html"
```
