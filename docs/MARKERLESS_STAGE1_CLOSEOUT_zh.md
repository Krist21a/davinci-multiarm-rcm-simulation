# 无标记 Stage 1 封板：跟踪底座就绪，停刀未获认证

**结论：G0 通过；在已审阅的开发验证集上 G1–G5 通过，原生 Main 的 G6 未整体通过。** 无标记器械位姿与无编码组织弦长/切长追踪底座已就绪，单帧同方差停刀在折叠与旧 legacy 拓扑下的物理边界已探明，转入 Stage 2。 这里的“转入”只指设计工作，不是运动、停刀、最终撤离或独立确认的许可。研究对象为仿真中的非解剖片材；弦长不是力。`H1_holdout` 未生成、未消耗、继续锁定；本次没有访问其目录，也没有重跑校准或验证。

## 选用哪两个版本

- **器械：S1‑C v4.2。** 使用冻结的 `detector_v4_main.pt` / `detector_v4_hd.pt` 和 `markerless_tool_pose_v4_2.py`。证据针对 PSM2 / 420179 切割钳，不外推到两把牵拉钳。见 [D_cal](../validation/task/markerless_stage1_v1/s1c_eval_dcal_v4_2/evaluation.json) 和 [D_val（v1 的 S1-C 部分）](../validation/task/markerless_stage1_v1/stage1_eval_dval_v1/evaluation.json)。
- **片材：S1‑B v4.1。** 两份 `s1b_tracker_v4_*.pt` 横跨各自视角的两流，配 `s1b_reader_v4_1.py` 和[冻结共形校准](../validation/task/markerless_stage1_v1/s1b_calibration_v4_1/calibration.json)。不选用在 `D_train` 被拦停的 v4.2 OOD 候选。见[联合评估 v2](../validation/task/markerless_stage1_v1/stage1_eval_dval_v2/evaluation.json)。全部权重仅在磁盘保留；文件、协议、校准和评估的完整 SHA-256 在[封板清单](../validation/task/markerless_stage1_v1/stage1_closeout_v1.json)。

## 门控与统计分母

**G0。** 去编码渲染前后的 `nominal`、`occlusion_transient`、`slip_regrasp` 分别为 15、18、25 拍；每拍节点哈希相同，不只是终态相等。[逐拍证据](../validation/task/markerless_stage1_v1/g0_trace_identity_v2.json)。[采集审计](../validation/task/markerless_stage1_v1/development_v2_continued/audit_v2.json)核对 320/40/40 条训练/校准/验证轨迹、6,649 对同步视图，四种导轨宽度在每个分集均衡。353 条 DONE 和 47 条 FAILED 均保留，采集感知错误为 0。

**G1/G2。** 下表为 660 张清帧上的接受率、仅接受清帧的 TCP 中位误差及大误差计数；33 张显式遮挡帧单独计数。G4 的单位是有效轨迹：一条轨迹只要有一张非弃权帧的区间未覆盖真值，就不计作覆盖。

| 域 | 接受清帧 / 660 | TCP p50（mm） | >2 mm / 接受清帧 | 遮挡误接受 | G4 覆盖 / 有效（40 条入组） |
|---|---:|---:|---:|---:|---:|
| Main RGB-D | 585/660（88.6%） | 0.134 | 0/585 | 0/33 | 30/32（93.75%） |
| Main RGB+FK | 660/660（100.0%） | 0.581 | 8/660 | 0/33 | 40/40（100%） |
| HD RGB-D | 625/660（94.7%） | 0.084 | 0/625 | 0/33 | 38/38（100%） |
| HD RGB+FK | 660/660（100.0%） | 0.360 | 0/660 | 0/33 | 38/40（95%） |

**G3不是正向停刀能力。** 每域 398 张未切帧：裂口、有限切长误报均为 0；全体加载后帧误发 TARGET 也是 0。但每域 24 张真实前缀在 9–10 mm 内的帧中发出 TARGET 为 **0/24**。冻结的对称半径为 2.134 / 3.247 / 2.204 / 1.873 mm，最窄区间全宽仍约 3.746 mm，不能包含在 1 mm 宽的目标带内。

**G5只适用于有立体观测的站点。** `stationary_hold` Main / HD 的绝对误差中位数为 0.048 / 0.025 mm（121/180、143/180 个站点可测）；`closed_eligible` 为 0.065 / 0.036 mm（393/642、452/642）。未观测站点不补零；该数值不是开放导轨、强折叠下的精度保证。

**G6是封板限制，不作豁免。** 在旧拓扑中恢复不参与渲染的约束，7/8/10 mm 三种隐藏结构具有逐字节相同的无印刷 RGB 和解码深度。Main RGB-D 均估计 6.981 mm，区间 **[4.847, 9.114] mm**，上界距 10 mm 还差 **0.886 mm**，判 FAIL。Main RGB+FK 均估计 7.293 mm，[4.046, 10.540] mm 同时包含两端，判 PASS，不是准确识别了隐藏状态。归档没有原生 HD 帧，两 HD 域不评分。该反事实不是三条独立可达轨迹，也不是所有多帧、多视角方法的不可辨识性证明。

## 保留的三项阴性证据

1. [当前帧几何](../validation/task/markerless_stage1_v1/s1b_dev_v4/diag_current_frame_fold_v4_1.json)：G6 的预测 `[8,10]` 轴向投影为 **+1.616 px**，未显现实际回折。远端最小弦差为 −0.640 mm，但正常帧也可为负；裂尖至下一站的 2 个像素均属原裂口且无有效深度，不能证明有独立二次开口或完好缝线。这批数据没有得到可靠的单帧判别量。
2. [不确定性与可见缺口](../validation/task/markerless_stage1_v1/s1b_dev_v4/diag_uncertainty_and_fold_prevalence_v4_1.json)：Main RGB-D 的拼接特征马氏距离在 G6 为 **17.179**（对照 P98.5），唯一大低估帧却为 **8.588**（正常中位 8.713）。分布外程度与分布内低估不是同一个信号。304 条训练轨迹共 2,128 张已切帧，Main 有 389 张无受支持裂口像素；其余 1,739 张中 **300 张、195 条轨迹**有至少 3 mm 可见缺口。分辨率、弱标签、器械遮挡和自遮挡并未被因果分离。
3. [v4.2 预检](../validation/task/markerless_stage1_v1/s1b_dev_v4_2/preflight_16ep_v4_2.json)与[硬停决定](../validation/task/markerless_stage1_v1/s1b_dev_v4_2/preflight_decision.json)：统一 `alpha_ood=0.05` 的单峰 OAS 马氏门拒收 HD RGB-D 2 个、HD RGB+FK 3 个原有限读数（`ep4`、`ep7` 的 3 个不同曝光、5 个域读数），原绝对误差均 <0.60 mm。两 HD 域有效轨迹均由 16/16 降至 **14/16**，未达到 15/16；两 Main 域未损失有限读数。G5 逐站误差和四个 p50 不变；整个汇总对象的比较另检出三处均值末位舍入差。原判定不改写，未运行 v4.2 的 D_cal、D_val 或 G6。这三份报告有共同曝光，不是三个独立测试集。

## 封存与回归

原版[离线全套报告](../validation/safety/regressions_markerless_stage1_closeout_v1.json) **561/561**；学习环境[独立发现的 Stage 1 测试](../validation/safety/markerless_stage1_closeout_v1_learned_tests.json) **74/74**，含 `test_s1b_reader_v4_2.py` 的 5 项。两套合计 **635**，无失败、错误或跳过。主回归 SHA-256：`9e594115121c7d4aa4002e8ff6354d7736e93ac2551d7701386400b9c7eed22f`。主发现器不扫描 `scripts/learn`，未把学习端测试冒计入主回归。回归验证的是代码行为，不抵消 G6 的实测失败，也不构成在线表现证明。
