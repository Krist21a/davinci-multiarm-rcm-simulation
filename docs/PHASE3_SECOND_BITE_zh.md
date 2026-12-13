# Phase 3 · 双钳牵拉下的第二刀

本轮沿用[首刀视觉确认](PHASE3_FIRST_CONFIRMATION_zh.md)中的两种准备条件。试片为带印记的非解剖仿真材料。PSM1 和 PSM3 保持双面受压并各向外牵拉 0.20 mm，PSM2 根据相机图像移动。首刀、第二刀分别要求从入口连续切通三行和五行。每一行对应一条横向连接和一条斜向连接，任一条残留都算未完成。

## 从进刀到确认

1. [第二刀预演](../validation/task/phase3_second_preview_v1/summary.json)在第三行确认后张开剪刀，禁止闭合。用原生 Lua 在存档上重放，保留首刀已断开的连接。两组默认进刀都会损失 25 条连接，其中 15 条偏离中心。该结果是离线预测。
2. [第一轮姿态筛选](../validation/task/phase3_series_alignment_v1/summary.json)用进刀前的闭合画面、工具标记和正运动学生成 12 种进刀姿态。随后才读取张开时的几何快照，重放每种姿态。两组共有两种通过。先试 4.5° 和 0.30 的组合。
3. [第一次实切](../validation/task/phase3_five_rows_v1/summary.json)中，薄片实际切通五行，第四行的侧壁不满足原深度证据，判为未知。厚片因浮点换算在第二刀前停机。新版直接使用原始限幅量，另检验它和位移模长的差小于 10⁻¹² m，进刀上限仍为 2 mm。
4. [三种深度估算](../validation/task/phase3_depth_bridge_v1/summary.json)均未解决第四行的判读。[横向侧壁检查](../validation/task/phase3_transverse_wall_v1/summary.json)通过了薄片实测图与缺损反例。[第二次实切](../validation/task/phase3_five_rows_v2/summary.json)确认了薄片，但厚片第五行只切开一半。真实连接 107–132 仍完好，视觉给出半切并拒绝继续。按标定正运动学重放时，这条连接被预测为断开。
5. [扰动筛选](../validation/task/phase3_reserve_second_v1/summary.json)沿工具三个局部轴分别施加正负 0.0125 mm 平移，每个姿态另测原位。21 种候选只有角度 4.75°、比例 0.25 这一组在两张存档上全部通过。比例用于确定刀刃在目标切口长度上的横向对中位置。有限扰动检查不能证明所有误差下的鲁棒性。
6. [第三次实切](../validation/task/phase3_series_five_v1/summary.json)中两种厚度都精确断开十条目标连接。厚片第四行内没有直接可见的远背景，视觉仍拒绝确认。[跨行侧壁验证](../validation/task/phase3_wall_path_v1/summary.json)加入上一行的背景证据，三张实测五行图均通过，四张三行图、一张半切图以及八项缺色、无效深度、压平或遮挡测试均被拒绝。

## 视觉判断的边界

新的横向侧壁判据只处理目标末行的前一行，且只在该行已经通过两岸拟合、无外物、无印记面和无浅桥检查，仅缺少凹陷核心时使用。末行依旧必须满足原判据，两行后继材料必须完整。所有已开行必须共享同一四连通分量。

- 本行必须存在相对于两岸拟合面均深于 0.80 mm 的 4×4 侧壁区域。沿相邻像素深度差不超过 0.10 mm 的同色侧壁，必须到达下一行按原规则解析的 4×4 侧壁核心。
- 要求该侧壁在本行邻接至少四个背景像素。若背景只在上一行可见，须沿同一侧壁连续追到上一行，接触至少四个属于同一个有 4×4 核心的背景分量的像素。背景须比该行两岸全部样本深 2 mm 以上。
- 控制时只使用当前图像。连接表、节点和仿真 TCP 仅用于原有机械监护和离线核查。静态图像的重复识别与新实例的切割结果分开计数。各次中止都保留在对应批次中。

## 第二刀验收和第三刀预演

[最终两次独立复核](../validation/task/phase3_series_five_v2/summary.json)均得到切前完整、首刀三行、第二刀五行的主视角读数。四次闭合在原生 Lua 中重放，所得连接表与各自的实际仿真一致。第二刀后正好断开十条中心连接，没有撕裂。两组各监测 478 步，始终保持双钳稳定。

| 试片 | 第二刀张开后保护余量 | 刀刃方向误差 | PSM1 / PSM3 每步至少深入 2.50 mm 的受压点 | 持续保留的原始接触点 |
|---|---:|---:|---:|---:|
| 0.575 mm | 0.129 mm | 3.797° | 2 / 4 | 9 / 10 |
| 0.685 mm | 0.364 mm | 3.839° | 2 / 5 | 9 / 16 |

第三刀只做了默认姿态的进刀预演。两组都按登记计划在闭合前停止，因此原始任务状态为拒绝。离线预测若按该姿态闭合，两组都会多损坏 23 条中心外连接。该批次不计入九行闭环通过次数。

在已配置好本机模拟器的环境中，分别使用新的输出目录运行和核查该批次。原始 RGB-D 帧与逐步记录保存在本机，仓库提交协议、程序和摘要。

```powershell
.\.venv\Scripts\python.exe -B scripts/project.py sim-python -- scripts/task/run_phase3_series_v2.py --workers 2 --protocol config/task/phase3_series_five_v2.json --out work/five-new
.\.venv\Scripts\python.exe -B scripts/analysis/verify_phase3_series_v2.py work/five-new --protocol config/task/phase3_series_five_v2.json --out work/five-new-summary.json
```
