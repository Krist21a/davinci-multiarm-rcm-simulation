# Phase 3 · 仿真首刀的旁路验证

2026 年 12 月 13 日。**新版侧壁判据在本轮 5 次实际仿真首刀中全部判断正确，原控制器的首刀验收为 0/5。** 这两项结果来自同一批画面。原控制器仍在第一次复核时因 `UNKNOWN` 停机。旁路程序只记录判断，未发出运动命令。没有执行第二刀、返回就绪位或释放试片。

## 试验设计

[上一轮原生对照](PHASE3_NATIVE_WALL_zh.md)中，剪刀停放，缺口由试片初始化程序预设。本轮沿用相同的五种准备条件，移除缺口初始化程序，由 PSM2 在图像引导下实际完成一次仿真闭合。试片是非解剖仿真材料。五种条件已用于上轮光学对照，不能视为又增加五种独立形状。

1. [预演](../config/task/phase3_shadow_preview_v1.json)使用 5 个新实例，禁止闭合。双钳就位后重现各自的 128 步预拉历史。全部预演都在张开后按计划停止，试片连接表保持完整。[预演复核](../validation/task/phase3_shadow_preview_v1/summary.json)中，最小保护余量为 0.142 mm，最大刀刃方向误差为 4.364°。
2. [首刀试验](../config/task/phase3_shadow_cut_v1.json)另用 5 个新实例。前五帧存档和前三条运动指令的哈希须与相应预演一致，重新检查张开后的工具标记、刀刃对齐和受保护行。每个实例最多闭合一次。
3. 原控制器先记录第 2 帧和第 6 帧的判读，旁路程序只读取同一帧的 RGB、深度与远裁面距离。原有拒绝或停止信号继续生效。连接表和节点只供抓持监测与事后核查，不参与旁路判读。
4. [独立核查](../validation/task/phase3_shadow_cut_v1/summary.json)重建图像引导的运动、逆运动学、接触状态与应变，使用原生 Lua 扫掠重放核对全部连接。剪刀闭合返回入口时和停机后的连接表必须一致。切前、切后都要逐行核对前五行，并检查切后证据缺失时是否拒绝。

## 结果

| 准备条件 | 厚度 | PSM1、PSM3 最小抓持深度 | 首刀断边 | 原判据 | 旁路判读 |
|---|---:|---:|---:|---|---|
| trial_e_minus | 0.575 mm | 2.720、3.632 mm | 6 | UNKNOWN | 前三行通，后两行完整 |
| near_f_plus | 0.685 mm | 2.714、3.674 mm | 6 | UNKNOWN | 前三行通，后两行完整 |
| fresh_i_minus | 0.655 mm | 2.716、3.672 mm | 6 | UNKNOWN | 前三行通，后两行完整 |
| near_e_minus | 0.565 mm | 2.720、3.641 mm | 6 | UNKNOWN | 前三行通，后两行完整 |
| trial_f_plus | 0.675 mm | 2.714、3.676 mm | 6 | UNKNOWN | 前三行通，后两行完整 |

每次从预拉到停机监测 294 步，五次共 1,470 步。抓持深度取每步最深接触点的最小值。两侧每一步均保留至少两个深达 2.50 mm 的双面受压点。牵拉固定为每臂 0.20 mm，实际调节次数为零。此次不比较反馈牵拉收益。

五次均发生一次 PSM2 闭合事件。每次只断开前三行指定的六条中心连接，无偏切或第四行部分损伤，原生重放一致。五张未切图均被正确判为完整，五张切后图均识别为恰好三行。10 张图的前五行共 50 个行状态全部正确。

切后第三行均没有深背景像素。新版观察到连续侧壁，五张图中满足 4 × 4 凹陷区域要求的中心点分别为 630、579、685、528、584。分别移除侧壁颜色、抹平侧壁深度、令第三行深度失效后，15 次检查均使第三行返回未知。每次只处理内存副本。

本轮实际剪切都得到目标结构，原生仿真画面中的负例仅包含切前完整图。第三行半切与第四行误切的证据来自上轮停放剪刀的预设对照。还需检查剪刀位于入口时能否拒绝这两类误切。原有[早期首刀](PHASE3_FIRST_CUT_zh.md)的 0/2 与本轮 0/5 分开保留。

## 重放格式记录

原核查脚本在第一组报告 `shadow replay drift`。原因是每行的 `inward` 字段在 Python 中为二元组，现场写入 JSON 后读取为列表。直接比较容器类型会失败。原始脚本和全部帧保持不变，另行登记了[格式修正](../config/task/phase3_shadow_replay_v1.json)。

[重放入口](../scripts/analysis/verify_phase3_shadow_replay.py)只将新计算的 `inward` 元组转成列表，再运行封存核查逻辑。转换前后的规范 JSON 必须相同，且完整判读及帧哈希须与现场记录完全一致。没有舍入、插值或调整容差。10 份记录全部一致，未重复执行仿真。

## 下一步

另行登记剪刀位于复核入口时的部分切开、第四行误切和遮挡对照。继续保留旧停止规则，先核对负例能否被拒绝。随后在独立版本里验证只确认首刀的闭环接入。第二刀与九行任务尚未验证。

## 复核入口

在仓库根目录使用[项目环境](GETTING_STARTED.md)。单元测试只依赖 Git 内的代码、摘要和项目依赖。逐帧重放和原始画面对照需本机的原始批次。每次复核使用新输出路径。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -B -m unittest discover -s scripts/tests -p test_phase3_shadow.py -v
$preview = '..\..\work\phase3-shadow-v1\preview01'
$cut = '..\..\work\phase3-shadow-v1\cut01'
$preset = '..\..\work\phase3-native-wall-v1\native01'
& $py -B scripts/analysis/verify_phase3_shadow_preview.py $preview --out ..\..\work\shadow_preview_check.json
& $py -B scripts/analysis/verify_phase3_shadow_replay.py $cut --out ..\..\work\shadow_cut_check.json
& $py -B scripts/analysis/view_phase3_shadow_cut.py $cut $preset --out ..\..\work\shadow_compare.html
```

对照页按准备条件切换，显示切前、张开进刀、切后返回入口及上轮预设缺口的原始图像。第四幅是独立对照。局部与全图切换只改变显示范围。

以下为独立复现入口。预演和首刀会分别启动 5 个新实例。首刀始终绑定本轮已核验的预演摘要，任何不匹配均应阻止闭合。复跑不能替换原记录。

```powershell
& $py -B scripts/project.py sim-python -- scripts/task/run_phase3_shadow_preview.py --workers 4 --out ..\..\work\shadow_preview_repeat
& $py -B scripts/project.py sim-python -- scripts/task/run_phase3_shadow_cut.py --workers 4 --out ..\..\work\shadow_cut_repeat
```
