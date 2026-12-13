# Phase 3 · 标记可见性与首刀复核

2026 年 12 月 13 日。**两次首刀均只断开指定的六条连接，完整首刀验收 0/2。** 两次复核的第三行都看不到切口后方的深背景，控制器均在首次复核停止。未执行第二刀、整段撤离或释放。

[首轮联合试验](PHASE3_BILATERAL_VISION_zh.md)的 14 次运行保留原结论。本轮另用 6 个独立 CoppeliaSim 实例，每批各用一次标准条件和一次 H+ 抓持准备条件。两组都采用固定牵拉，未注入滑移。三批各有不同目的，不能合成六次首刀试验。测试片为有厚度的非解剖仿真材料，接触深度和应变都是仿真量。

## 张开剪刀后还能看清标记吗

1. [相机筛查](../validation/task/phase3_ecm_screen_v1/summary.json)在原工作位姿和 27 个候选位姿上用被动相机取像。两组各拍摄闭合和张开状态，共 112 张辅助图。主相机图像和动作记录与上一轮一致。闭合时分别有 9、11 个视角能同时读出试片和剪刀标记。张开后，全部 56 张图的黄色近端标记都是 0 像素。两组的中心射线都先与 PSM2 主体视觉网格相交，但预计深度与实测深度相差约 0.103 mm，超过登记的 0.05 mm 容差，不能据此认定遮挡物。
2. [位置筛查](../validation/task/phase3_marker_layout_v1/summary.json)用两组共 8 张原工作帧比较 144 个仿真标记位置。50 个满足全部要求，按[预定顺序](../config/task/phase3_marker_layout_v1.json)选出编号 38。仅将 PSM2 偏航坐标系下的黄色近端标记从 `(0, -24, -5)` mm 移至约 `(-3.202, -24, 5.545)` mm，同步更新读图标定。保留 1.2 mm 半径、其余两个标记、原工作相机、工具网格及全部判据。两把牵拉钳的 TCP 显示球仍隐藏。
3. [禁止闭合的预演](../validation/task/phase3_marker_preview_v1/summary.json)使用两个新实例。张开后的两张图均重新读到三个标记和试片色标，检查通过后在闭合命令发出前拦截。原记录器将主动拦截记作 `rejected`，必须同时核对原因 `preview complete before closure`、零闭合及预演判据。两组预演均通过。

| 准备条件 | 张开后黄色像素 | 受保护行余量 | 刀刃方向误差 | 首刀结构 | 主视角复核 |
|---|---:|---:|---:|---|---|
| 标准 | 0 → 425 | 0.148 mm | 4.267° | 3 行，6 条指定断边 | UNKNOWN |
| H+ | 0 → 423 | 0.146 mm | 4.343° | 3 行，6 条指定断边 | UNKNOWN |

## 首刀的执行和验收

[首刀方案](../config/task/phase3_marker_first_cut_v1.json)另启两个实例。前五帧图像归档和前三条运动指令的哈希必须与相应预演一致，张开后还需用新图通过光学校验，随后只允许一次闭合。[独立核查](../validation/task/phase3_marker_first_cut_v1/summary.json)同时复查抓持、对齐、逆解、原生 Lua 扫掠重放及最终连接表。

两次均只断开前三行的六条中心连接，无偏切和第四行部分断边，原生重放一致。每次从预拉到停止均检查了 294 步。下表依次列出 PSM1、PSM3，在每一步两侧均至少有两个点深入试片边界 2.50 mm。

| 准备条件 | 持续保留的原始双面接触点 | 各步达到 2.50 mm 的最少点数 | 各步最深接触的最小值 |
|---|---|---|---|
| 标准 | 9、7 | 2、4 | 2.716、3.628 mm |
| H+ | 9、17 | 2、5 | 2.718、3.682 mm |

剪刀闭合后沿原路返回入口，主视角需独立读出 `BELOW(3)` 才能通过。两次均为 `UNKNOWN`。连接表只用于事后核验，不能替代光学结果。当前结果不能证明九行任务完成或反馈牵拉有效。

## 为什么第三行读不出来

[逐行诊断](../validation/task/phase3_first_review_v1/summary.json)沿用原读图程序，两个读图器的结论一致。前三行均无法判定，第四、五行均完整。两组前三行未解释的像素中，约 99% 与侧壁颜色匹配。颜色接近只能提示原因，不能证明切通。

| 准备条件 | 未解释像素 | 其中匹配侧壁色 | 第 1、2、3 行的深背景像素 | 满足横向贯通条件的像素 |
|---|---:|---:|---|---:|
| 标准 | 1,849 | 1,832 | 1,119、544、0 | 0 |
| H+ | 1,840 | 1,821 | 1,144、622、0 | 0 |

[离线视线检查](../validation/task/phase3_review_rays_v1/summary.json)固定首刀后的材料形状，在原复核位姿和 125 个网格位姿投影第三行切口，扣除被上下表面及侧壁遮挡的像素。两组都能完整收入印刷区域的 52 个位姿中，即使忽略其他工具，也都没有找到可穿过第三行的像素中心。另 74 个位姿因裁切印刷区域而排除。该结论限于这两份几何快照与离散位姿，不能推及所有相机位置。

下一步单独登记有厚度试片的视觉判别实验。在未切、部分切开和完全切通的对照中，检验可见侧壁的连续性和实测深度能否区分剩余连接。保留当前两帧的原始拒绝结果，避免用已知断边数调整判据。独立验证通过前不继续进刀。

## 复核方式

在仓库根目录使用[项目环境](GETTING_STARTED.md)。首条测试命令只需 Git 内的文件和依赖。后续仿真、逐帧复核和对照页还需本机原始数据及对应环境。每次运行都用未占用的输出路径。各阶段读取各自登记的上游摘要，切勿用复跑结果覆盖原记录。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m unittest discover -s scripts/tests -p test_phase3_ecm_screen.py -v

# 三个独立批次。前两批均禁止闭合，第三批只允许一次闭合。
& $py -B scripts/project.py sim-python -- scripts/task/run_phase3_ecm_screen.py --workers 2 --out ..\..\work\screen_new
& $py -B scripts/analysis/verify_phase3_ecm_screen.py ..\..\work\screen_new --out ..\..\work\screen_new.json
& $py -B scripts/project.py sim-python -- scripts/task/run_phase3_marker_preview.py --workers 2 --out ..\..\work\preview_new
& $py -B scripts/analysis/verify_phase3_marker_preview.py ..\..\work\preview_new --out ..\..\work\preview_new.json
& $py -B scripts/project.py sim-python -- scripts/task/run_phase3_marker_first_cut.py --workers 2 --out ..\..\work\cut_new
& $py -B scripts/analysis/verify_phase3_marker_first_cut.py ..\..\work\cut_new --out ..\..\work\cut_new.json

# 以下只读本轮已登记的原始批次，输出到新路径。
$prior = '..\..\work\phase3-first-closure-v1\pilot01'
$screen = '..\..\work\phase3-ecm-screen-v1\screen01'
$cut = '..\..\work\phase3-marker-first-cut-v1\first01'
& $py -B scripts/analysis/phase3_marker_layout.py $screen --out ..\..\work\layout_check
& $py -B scripts/analysis/phase3_first_review.py $cut --out ..\..\work\review_check
& $py -B scripts/analysis/phase3_review_rays.py $cut --out ..\..\work\rays_check
& $py -B scripts/analysis/view_phase3_marker_first_cut.py $prior $cut --out ..\..\work\compare_new.html
```

Git 保存方案、核查程序和结果摘要。相机原始帧、抓持轨迹及生成的 HTML 单独保存在本机。对照页的青圈在旧图标出预测位置，在新图标出实际检测位置，可关闭青圈或查看全图。
