# Phase 3 · 双钳抓持与有标记视觉的联合试验

> 本文记录首轮 14 次运行。后续 6 次运行独立登记，结果见[标记可见性与首刀复核](PHASE3_FIRST_CUT_zh.md)。两组已能准确切通前三行，主视角尚不能确认切通。

2026 年 12 月 13 日。**已完成首轮联合试验，完整九行任务仍未通过。** 本文只涉及 CoppeliaSim 的非解剖测试片。所有深度、接触和应变均来自仿真。应变不代表实测拉力。

## 第一刀发生了什么

PSM1 和 PSM3 夹住同一张测试片并预拉，ECM 观察试片和剪刀标记，PSM2 依据图像规划剪切。每次开合前后都保留独立的结构记录。相机能读出试片上的色标，仍可能看不清剪刀，也可能在切通目标行的同时误切旁边的连接。

新运行共 14 次，分为三个各含 4 次的完整任务开发批次和一个仅检验第一刀的 2 次试验。每批都单独登记和保存，所有停止均保留。不同批次复用两种初始条件，不能合并成 14 个独立样本。H 组只沿用 Phase 2.15 的 H+ 抓持准备条件，本轮没有注入滑移。

| 批次 | 本批结果 | 实际停止原因 |
|---|---|---|
| [首次接入](../validation/task/phase3_bilateral_vision_v1/summary.json) | 0/4 | 侧壁覆盖了第一行左侧色标的颜色槽，四次均无法从第一帧建立工作坐标 |
| [分离侧壁](../validation/task/phase3_bilateral_vision_v2/summary.json) | 0/4 | 相机位于负法线一侧，未印刷的表面挡住了色标 |
| [相机侧印刷](../validation/task/phase3_bilateral_vision_v3/summary.json) | 0/4 | 两组都能识别色标和刀尖，但第一刀损坏了中心线外的连接 |
| [首刀中点修正](../validation/task/phase3_first_closure_v1/summary.json) | 0/2 | 张开并前进后，剪刀近端标记不可见。两次均未闭合，试片连接表与初始状态相同 |

## 抓持和反馈

[联合方案](../config/task/phase3_bilateral_vision_v1.json)要求两钳各自持续保留至少 3 个初始双面受压点，每步至少有 2 个接触点进入材料边界 2.50 mm。两钳的 TCP 标记球隐藏。另行核对实际钳面网格、试拉位移、滑移、撕裂、RCM 和碰撞记录。切割器上的光学标记用于定位剪刀，功能与牵拉钳上的 TCP 显示球不同。

相机侧印刷批次的四条轨迹都复现了 Phase 2.15 的前 128 步节点、钳位姿和试片坐标轴。每组的固定与反馈轨迹从首次工作图像到第一次决策前的抓持状态相同。下表统计每次从预拉开始到停止的 294 个采样步，左右两列的数值顺序均为 PSM1、PSM3。

| 准备条件 | 持续保留的原始接触点 | 每步深达 2.50 mm 的最少点数 | 各步最深接触的最小值 | 首刀损伤 |
|---|---|---|---|---|
| 标准 | 9、7 | 2、4 | 2.716、3.628 mm | 完整 3 行，另有 7 条非中心断边 |
| H | 9、17 | 2、5 | 2.718、3.682 mm | 完整 3 行，另有 7 条非中心断边和第 4 行的一条断边 |

两组各在第一次复核的第 16、19、22、25、28 步计算牵拉请求。反馈组共 10 次要求增加牵拉，初始每臂已达 0.20 mm 上限，实际调节 **0 次**。按完整任务成功与否计为 0 胜、2 平、0 负，两个平局都是双方失败。没有共同完成的配对，不能比较四次复核的平均应变误差或推断协同收益。

每次由批次的 `registration.json` 登记固定或反馈模式。保留的旧版准备程序会在各自的 `protocol.json` 写入继承的初始化值 `feedback`。工作进程按批次选择本次模式，核查时同时对照批次、`result.json` 和每条实际指令。两种模式的视觉控制均开启。

## 为什么静态重放通过，仿真仍然停止

离线诊断先使用原始关节位置、最后一张张开帧的试片快照与原生 Lua 扫掠计算，逐条重现四次实际断边。候选指令只使用闭合工作图像、关节回读和标定几何，试片节点只在指令确定后用于评分。固定与反馈组有重复图像，以下各轮都只有两种不同输入。

| 诊断 | 观察 |
|---|---|
| [铰链偏置](../validation/task/phase3_first_sweep_v1/summary.json) | 刀杆轴与铰点到刀尖的方向相差约 8.50°。按刀刃方向补偿，入口横向偏差从 0.342、0.383 mm 降到 0.006、0.007 mm。H 仍多断一条连接 |
| [光学限位](../validation/task/phase3_optical_stop_v1/summary.json) | 用第三行末端两侧色标中更近的一侧限制前进量，4 份静态结果都恰好切断目标 6 条连接。完整偏角超过既有 5° 对齐要求 |
| [平分偏角](../validation/task/phase3_guarded_stop_v1/summary.json) | 刀杆和刀刃偏角都在 5° 内，但每次仍有 3 条非中心断边 |
| [中点修正](../validation/task/phase3_midpoint_v1/summary.json) | 让刀刃在前三行的中点对齐，横向修正约 0.111 mm。总行程分别为 2.9995、2.8063 mm。4 份静态重放均满足预测角度限制且恰好断开目标 6 条连接 |

[新实例首刀方案](../config/task/phase3_first_closure_v1.json)只允许一次闭合，要求张开后的全新图像通过原有对齐和扫掠检查，并补查刀刃方向和受保护行。两种初始条件都复现了规划帧。第 5 帧仍能识别试片，但近端标记均检出 0 像素。离线将标记球反投影到原图，标准组的 435/435 个像素、H 组的 431/431 个像素都测到了更近的表面，中位深度差分别为 3.81、3.39 mm。仅凭深度无法确认遮挡物的对象身份。

两次均在剪刀张开状态停机，未执行闭合、返回就绪或释放。下一轮应先用不闭合的预演检查 ECM 视角，在保持双钳接触的前提下确认三个工具标记和试片色标在前进前后同时可见。通过后再登记第一刀试验，要求准确的六条目标断边和主视角三行回执。完整任务仍需九行回执、闭合撤离、无新增损伤的释放，以及能够实际触发修正的独立配对检验。

## 复核入口

使用项目的[本机环境](GETTING_STARTED.md)。以下 PowerShell 示例从仓库根目录启动，给每次运行指定不存在的新目录。批次启动后会使用独立的 CoppeliaSim 实例。原始图像和接触轨迹保存在本机，Git 中保留方案、摘要、哈希和离线测试。首条单元测试命令只依赖仓库和项目运行环境。启动仿真与逐帧核查还会校验旧版 M5 原始帧，需要本机已准备好对应数据包。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m unittest discover -s scripts/tests -p test_phase3_bilateral_vision.py -v

# 两种准备条件下的固定和反馈牵拉比较
& $py -B scripts/project.py sim-python -- scripts/task/run_phase3_bilateral_vision_v3.py --workers 2 --out ..\..\work\joint_new
& $py -B scripts/analysis/verify_phase3_bilateral_vision.py ..\..\work\joint_new --out ..\..\work\joint_new_summary.json

# 单独登记的首刀试验，到第一次复核即止
& $py -B scripts/project.py sim-python -- scripts/task/run_phase3_first_closure.py --workers 2 --out ..\..\work\first_new
& $py -B scripts/analysis/verify_phase3_first_closure.py ..\..\work\first_new --out ..\..\work\first_new_summary.json
```

原始 v1、v2、v3 由同一核查程序按登记版本分别复核。静态诊断脚本位于 `scripts/analysis/phase3_*.py`，均接受 v3 批次目录和新的 `--out` 目录。中点诊断另需 `--previous validation/task/phase3_guarded_stop_v1/summary.json`。本轮遮挡对照页可由 `scripts/analysis/view_phase3_first_closure.py 原始首刀目录 --out 新页面.html` 重建。该页面只接受与已登记摘要一致的原始记录。

批次正常结束只表明记录齐全。判断任务成功需要查看摘要中的 `verified` 和各项判据。既有 M7、3.1、3.2 与无标记试验的协议和结论均未变化。
