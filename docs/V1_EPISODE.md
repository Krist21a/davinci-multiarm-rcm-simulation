# Step 3 离线闭环与证据边界

在仓库根目录使用当前虚拟环境。下面三个入口均不启动 CoppeliaSim。

```powershell
.\.venv\Scripts\python.exe -B -c "from davinci_rcm.episode import run_episode; print(run_episode('nominal'))"
.\.venv\Scripts\davinci.exe bench report
.\.venv\Scripts\davinci.exe doctor
```

## 哪些数据能进控制器

- `run_episode` 只构造 `OfflineBackend`。场景名只交给离线引擎。控制器、估计器都拿不到后端、评分句柄或断边表。
- `BasePerception.reset` 与 `estimate` 在 `control_context()` 中调用实现钩子。输入为只读 RGB、配准深度、编码器及正交相机标定。参考实现识别两枚导向标记、蓝色刀尖和连续的染色轨迹。标记齐全但前缘或深度缺失时返回 `UNKNOWN`，工具或试片不可见时返回 `OCCLUDED`。拒答不附数值，不沿用上帧位置。
- `CutTaskFSM.tick` 仅接收光学估计、按名字排列的编码器、支撑状态和上次安全决定。历史配置中的控制源选择不进入控制器。任务参数取自 `config/task/cut_task.json`。剪刀只在新鲜有效的光学估计下闭合，下一刀前须看见前缘推进。
- 控制器每次最多给出一条命令。`apply_action` 重新走完整护栏，`step` 逐帧检查。双臂动作依次提交，每条命令各自具备回退边界。没有跨时间步的整体回退。
- 安全监控仅发出枚举级信号。抓持降至硬下限时触发滑脱预警，在仍有支撑时先闭剪停放再主动松钳。受保护时间步跌破下限仍会锁止，必须重置。低应变触发定量牵拉，控制器只根据编码器行程补偿左右差异。单侧单轮上限 0.2 mm，共 4 轮。
- `SimBackend.scoring_channel()` 绑定当前回合。只能在控制上下文外创建，`reset` 或 `close` 后失效。`EpisodeScorer` 通过 `purpose("scorer")` 读取只读快照，控制上下文不能借用已创建的句柄。这是进程内调用边界，适用于受信任的 Python 代码。

## 合成夹具与预期路径

参考夹具使用 0.25 mm/像素的正交图像和单轴轨道。剪刀从 31 mm 插入位置停放，导向起点在 34 mm。每次闭剪留下染色轨迹，并单独计算刀刃覆盖范围内断开的网格边。图像由染色与工具位置绘制，估计器不访问网格。跳过的材料可使视觉到达终点而结构仍未切通。该夹具不求解真实接触、摩擦或组织动力学。

| 场景 | 需要观察到的行为 |
| --- | --- |
| nominal | 每刀闭合后让开视野，最终闭剪撤回 |
| occlusion_transient | 暂停并等候恢复，重新对准 |
| occlusion_persistent | 等候超过预算后由 ECM 调整视角，仍遮挡则有限次重试后失败 |
| slip_regrasp | 首刀后出现主钳支撑预警，停放剪刀，原侧重抓 |
| slip_handover | 原侧重抓失败，PSM3 接管主侧，PSM1 在另一侧重新建立支撑 |
| relax | 0.5 mm 松弛，3 轮牵拉后恢复 |
| relax_large | 1.5 mm 松弛，4 轮仍不足，停在 3 mm 并报告 retraction_exhausted |
| handover_tension | 双钳交换后出现松弛，重新调整后恢复 |

上述交接只验证合成夹具上的状态和护栏。真实端口布局下的近端碰撞限制仍在，不能据此判断跨侧可达。真实 CoppeliaSim 联调还需核对 `setGrip(i, opening_rad / 2)` 与 `getWristState(i)["jaw"]` 的单叶、双叶口径，以及验证场景中 `sim.getObject('/'..entry.hinge_slide)` 的对象路径。

## 核实完成与历史对照

独立评分先校验 24 × 14 均匀网格的整张约束表。中心单元每行的水平边和两条对角边必须同时断开，计数从近端到第一处未切通行停止。最远的局部损伤用于计算过切，轴外断边另计。材料切通只说明连续长度达到目标。核实完成还要求恰好 9 mm、零撕裂、零轴外断边、零安全否决、闭剪后的视觉确认、随后成功闭剪撤回及终态 DONE。动作护栏允许的 1 mm 离散余量不会自动计入核实成功。

`bench report` 只读 M7 已封存的交付清单、协议、判决与 52 份回执。验证 SHA-256、区组和策略绑定后，按回执的 `common_success` 汇总，并与封存判决交叉核对。扰动配对排除 nominal，both 对 fixed 为 0 胜、11 平、1 负。该入口没有复评分原始数组，合成夹具的结果不进入历史表。完整源码锁检查继续使用 `python -B scripts/project.py check-replay`。

研究边界沿用非解剖 PBD 试片。PBD 应变不是实测组织力。M3 解剖定位仍受阻。不作临床安全宣称。
