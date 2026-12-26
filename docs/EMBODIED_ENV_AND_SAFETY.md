# MultiArmCutEnv 与安全边界

## 可选的胆囊床场景

[CholeBackend](CHOLE.md) 直接实现 `SimBackend` 契约，使用独立的局部虚拟 RCM 和器械配置。下文的 `MultiArmCutEnv` 保留原试片接口。胆囊场景从 `davinci_rcm.sim.chole.backend` 导入 `CholeBackend`、`Settings` 和 `CholeScorer`。

M15 每次重置随机生成患者相对机架的位移与朝向、器官三轴尺度、分区附着强度、四臂初姿、光源及增益。机架的运动学标定不变。默认 `Settings()` 输出 960 × 540 快速 RGB-D。`Settings(seed=17)` 首局重放种子 17，其后按同一随机序列取新局。`Settings(randomize=False)` 反复运行参考布局，载荷、接触、损伤和评分规则相同。

策略可从 `backend.advisories` 读取上一个已提交步的枚举元组。可能的元素为 `high_tension`、`slip`、`near_wall`、`near_bed`、`contact_stop`。接触限位会提交可行的部分行程，实际位置以编码器为准。安全否决仍执行原子回退。预警无法代替护栏。控制域不得读入独立评分、随机因子、逐根张力或空间距离。网页中单独显示的评估统计不进入观测。

每次 `apply_action` 检查腕部、器械、夹持和碰撞等条件，写后否决恢复暂存的关节、夹持、脉冲及观测缓存。只有 `step()` 推进组织、膜片、热反应、附着物和液体。已经发生的撕裂或关键结构损伤会锁止并要求重置。电钩的 `JawAction("psm2", 0.0)` 仅请求一个仿真步的脉冲。

控制器只读传感器和安全结果。`CholeScorer.score()` 必须在 `control_context()` 之外读取。通过要求全部承载连接解除、相对初始状态的向外分离增量第 10 百分位超过 1.5 mm、安全切断比例至少 95%、无撕裂、出血、穿孔、关键损伤或安全否决，且器械闭合、断能并撤回。由于撕裂导致失败，当前通过案例需要安全切断全部连接。此判据仅评估本局部仿真。

两档沿相同仿真步更新组织和损伤。高画质档额外显示快门与镜片效果。镜头的曝光响应、悬浮烟雾及结露沿仿真步演化。重复读传感器或在两个仿真步之间暂停不会增加烟量，写后回退也保留原始观测。M8 的钳齿压入、黏弹性回弹和肝床呼吸位移会改变接触表面与深度。褪色、囊壁下层的光学视差、微泡和镜片折射仅影响 RGB。深度按原始中心射线取不透明表面，凝结水珠附近的颜色可来自相邻射线。断端回缩由断裂子步的初始方向和应变驱动，独立评分仍以承载连接的真实断开状态为准。

M9 的肝缘起伏与接触采用同一高度场。肝床的脂肪薄层和残端是附着在该表面上的可视几何，不单独承载。显露比例 `plate_exposure` 由锚点断开状态计算，包含撕裂，也不因相机遮挡而改变。它不会提高安全离断比例或抵消损伤。腕壳透射和变焦面产生的景深只改变 RGB。对焦距离 `focus_mm` 与显露比例仅供独立评估和工作台显示。重置时清空显露图并按初始视野重新对焦。

M10 用邻近齿面压入量估计囊壁向开窗和齿谷的局部隆起。表面位移参与后续扫掠和当前深度，四面体体积与夹持力判据仍由原求解器计算。液桥按材料锚点对刚释放的胆汁包施加有界拉力，断开后不自动重连。液膜波纹、裂口颜色和器械湿痕仅参与着色。`jaw_bulge_mm`、`bridge_length_mm`、`airborne_mm3` 属于独立评估，均不参与控制决策。

穿孔改变嵌入式囊壁表面。在已接受的仿真步中，局部三角形被裁剪，切缘和保留的外壁参与下一步器械扫掠，凹入的内衬仅参与遮挡和成像。夹持与体积求解仍使用连续的体网格。显示、录制与否决的动作都不会触发二次损伤。重置清空所有开口。穿孔计数和通过条件保持原有含义。

M13 的囊壁中段围出独立内腔，两端抓持区保留实心结构。每个子步在接触后执行内腔容积约束，随后按初始四面体体积检查防翻转。体积误差 `volume_error` 仅描述囊壁材料。穿孔后仍保留用于积分的闭合内壁。每个已提交步末尾按开口面积、相对压力和剩余可排量分配胆汁。下一步 XPBD 使用更新的内腔目标和局部无应力参考形状。重置恢复初始体积、可排量与接触历史。

M14 弯剪将总开度相对上个仿真步的变化限制为 0.08 rad，并分别检查腕部两轴中心、名义闭合工具尖端与两枚开刃尖端每步 1.25 mm 的位移上限。超过上限的写入由原护栏回退。器械间隙使用分段胶囊，剪刃与主纤维、斜丝的交会由弯刃截面、捕获坐标和仿真步之间的交点扫掠决定。绝缘护套仅参与成像，腕部以包络参与接触。以上离散近似不能排除任意构型下所有网格的局部相交。

内腔实测体积与目标、囊壁材料体积、钳齿切向位移、切缘深度、相对压力和流量都只经独立评估通道向工作台与录制器提供。观测与动作回退不推进接触历史、创面下陷或排液。阈值、通过条件和损伤锁止规则保持不变。

1,080 条斜向连接在相邻主纤维间传力。失去任一主锚支撑后，该连接立即停止传力。斜丝拉断只产生局部裂隙，不等同于肝床锚点撕裂。显露、通过和锁止仍依据 1,088 个主锚点以及原有的损伤和安全判据。控制器不能读取这些评估值。

快门效果取最近两个已推进的仿真步，重置时两者都使用初始状态。器械、肝脏和囊壁的屏幕位移用于 RGB 采样。暂停、重复观测与写后否决不推进曝光历史。深度仍对应当前时刻的不透明表面。

`SensorObservation` 只在缓冲区完整连续且直接由不可变 `bytes` 持有时复用存储。可变数据、切片和仅设置只读标记的数组仍会复制。所有观测独立保存形状，拒绝非有限深度、负深度或非有限编码器。

## 最小外部策略

在已安装 davinci-rcm 的 Python 环境中直接执行。不需要安装 Gymnasium。

```python
from davinci_rcm.env import Action, JawAction, MultiArmCutEnv
from davinci_rcm.safety import control_context

with MultiArmCutEnv(backend="offline", max_steps=4) as env:
    obs, info = env.reset(seed=42)
    with control_context():
        while True:
            q = dict(zip(env.encoder_names, obs.joint_positions, strict=True))
            if q["psm1_joint10"] > 0:
                action = JawAction("psm1", 0.)
            elif q["psm3_joint10"] > 0:
                action = JawAction("psm3", 0.)
            else:
                action = Action("ecm", (0., 0., .08))
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
    print(env.score_episode())
```

此例只建立双侧抓持并保持镜头，预算耗尽后的回执应为未切通。完整自主流程使用 `davinci demo`。

## 调用约定

- `reset(*, seed=None, options=None)` 重置时间、护栏、否决数和光学证据。离线夹具没有随机扰动，合法种子不改变轨迹，也不修改全局随机状态。可以用 `options={"scenario": "relax"}` 覆盖本次离线场景。下次不传选项时恢复构造参数。
- `observation_spec` 在 reset 后给出实际形状和 dtype。`SensorObservation` 只有 RGB、米制深度和编码器三个只读数组。位置向量顺序由 `encoder_names` 指定，当前为 48 维。结构断边、节点、切长与应变均不在观测里。
- `action_spec` 按臂提供只读名称、闭区间和开度范围。`action_names` 列出可用的物理字段。每次提交一条 `Action(arm, target)` 或 `JawAction(arm, opening_rad)`。目标都是绝对值。环境不做隐式裁剪、缩放或动作批处理。
- `Action` 的前三项是轴偏航角（度）、轴俯仰角（度）和插入量（米）。PSM 另外需要腕部 roll、pitch、yaw（弧度）。`JawAction` 的标量是双叶总开度（弧度），仅 PSM 可用。
- 每个请求都经过 `SimBackend.apply_action` 和 `SafetyShield`。提交成功后只推进一个受保护的物理步。非法请求、预检拒止与成功回退消耗一次策略预算，不推进物理时间。提交后发生不可逆异常时，掩码仍标记已提交的臂，护栏结果为拒绝。
- `reward` 只有 0.0（通过）和 -1.0（护栏否决）。`info` 的动态内容为步号、壁钟耗时、PSM1/PSM2/PSM3/ECM 顺序的提交掩码，以及安全决定的 allowed、code、rolled_back。另有固定说明 `reward_mode=safety_only` 与 `task_scoring=score_episode_after_end`。耗时是性能诊断，不作为策略特征。
- `terminated` 表示不可逆锁止、无法安全步进，或离线视觉确认后闭剪撤回。光学终止不保证材料已切通。`truncated` 表示仅用尽请求预算。两者同时满足时优先终止。结束后必须 reset 才能再次 step。
- `score_episode()` 只能在回合结束后、下一次 reset 或 close 之前，由独立调用方执行。在线阶段仅保存常数大小的传感证据。结构快照在结算时由 EpisodeScorer 读取。控制作用域中的任何结算请求都抛出 `TruthReadInControl`。这是受信任代码之间的进程内接口隔离，外部策略回调须在 `control_context()` 中执行。
- `close()` 可重复调用。离开 with 块时关闭后端。进入 with 不隐式启动或重置场景。

## 单动作事务与不可逆锁止

`check_command` 是预检，不能用来取得通行凭据。`SimBackend.apply_action` 在同一把锁下重新检查命令、读数与器械能力。限位、碰撞、RCM、抓持和损伤读数缺失或异常时默认拒绝。碰撞检测是离散采样。

| 发生阶段 | 后端行为 | 策略应如何处理 |
| --- | --- | --- |
| 请求不合法、超限或缺读数 | 不写入，`action_applied` 全假 | 检查 `safety_code` 和动作单位 |
| 暂写后碰撞或漂移，恢复成功 | 恢复关节、试片、切割使能和接触缓存，`rolled_back=True` | 物理时钟未推进，可重新规划 |
| 检查点恢复失败 | 锁止，要求重置 | 停止发命令，保留失败回执 |
| 提交并推进后发现撕裂、过切或支撑不足 | 停在首个故障帧，`terminated=True`，不撤销已发生的物理变化 | 保留提交掩码与否决码，结算后重置 |

[任务配置](../config/task/cut_task.json)规定目标为 9 mm。执行护栏的上限为 9 + 1 mm，采用十进制相加，避免边界因浮点求和提前触发。RCM 漂移上限 0.5 mm，模型应变上限 0.25。PSM2 的位姿和开合均需两侧各至少 3 个接触点。刚好 3 点可触发滑脱预警，受保护步内低于 3 点会锁止。主动开钳会使该侧旧接触失效。

**评分比执行包络更严格。** `EpisodeScore.material_complete` 仅说明材料连续切通至目标。`verified_done` 还要求没有过切、偏轴断边、撕裂和安全否决，取得切后视觉确认，并闭剪撤回至就绪位。即便在护栏容差内，超出目标的切口也不能核实成功。

## 怎样测试真值隔离

[反例测试](../tests/test_env.py) `test_hidden_damage_changes_only_independent_outcome` 用同一个动作序列跑两回合。对照回合仅在每次闭剪后清空隐藏断边集合，保留相同的染色、图像和编码器。测试逐步比较三个传感数组的字节、奖励、结束标志以及去掉 `timing_ms` 的全部 `info`。

| 回合 | 在线路径 | 结束后切通长度 | 核实完成 |
| --- | --- | ---: | --- |
| 正常断边 | 相同 | 9 mm | 是 |
| 仅有可见染色 | 相同 | 0 mm | 否 |

该反例排除这条轨迹上通过奖励、终止或附加字段偷传切长的情况。危险事件仍必须以否决码和锁止信号可见。壁钟耗时不作逐字节保证。

[GroundTruth](../davinci_rcm/safety/truth.py) 用 `ContextVar` 隔离用途。`safety_monitor` 只能取得布尔或枚举结果。`scorer` 必须在控制域外创建并读取独立通道，`reset` 或 `close` 后旧句柄失效。即使在控制域中借用已有句柄或嵌套请求提升权限，也会抛出 `TruthReadInControl`。该机制约束受信任模块之间的调用，无法隔离任意同进程恶意代码或外部 RPC 写入。

## 后端与演示


| 模式 | 范围 |
| --- | --- |
| offline | 默认的正交标记试片，可运行八种确定性情景。视觉和材料断边相互独立 |
| fake | 简化执行器与时钟图案，适合测试命令和生命周期，没有自主视觉完成信号 |
| coppeliasim | 环境 reset 时连接指定的独占、已停止 RPC 实例，加载暂存场景。使用 host、port、timeout 指定连接。外部策略使用原始传感输入，环境不为实景提供自动视觉完成信号 |

请勿将环境指向其他项目的 CoppeliaSim 实例。实景演示 `davinci demo --backend coppeliasim` 与遥操作共用专用启动器，可选 `--exe` 和 `--port`。默认端口 25670 及其加 20 必须空闲。只有 offline 模式支持注入故障场景。

实景演示的实验性透视估计器用归位标定和执行器历史把名义参考带投影到 RGB-D，检查工具附近深度、两侧表面与连续可见的中心深度间隙。缺少可见证据、远裁剪无返回或间隙断续时拒答。此估计器只通过合成投影测试。实景的抓持、投影、交接可达性及闭剪撤回尚未联调，即使实景 FSM 到达 DONE 也保留 `unverified_live_optics` 并拒绝核实成功。没有将该实验估计器用于遥操作或通用环境的成功判定。

## 数据衔接

`davinci demo --scenario nominal --record demos` 按[录制协议](TELEOP_AND_DATA.md)发布独立回合。来源标记为 `autonomous_simulation`，并写入场景名。遥操作来源仍为 `teleop_simulation`。导出器拒绝无提示混合两种来源。JSONL 优先使用相对路径，Windows 跨盘符时回退为运行时解析的绝对 POSIX 格式路径。

环境使用绝对目标。录制文件保留 24 维请求增量，不能把整行直接传给 step。自主轨迹按实际运动模型把目标转换为 TCP 世界坐标平移、逻辑腕部及总开度增量、ECM 角增量。FSM 直接指挥第三钳，键盘辅助选择器为 off。没有动作的观察步使用零向量与全假提交掩码。控制器最后一次判定终态时不再步进，因此 nominal 的 32 次决策对应 31 个录制转移。此处时间戳为单调壁钟时间，含记录开销。

`--all-scenarios` 运行全部八例。relax_large 的预期结果是 4 轮牵拉后 FAILED。命令退出码 0 表示符合场景预期，该回合的 verified_done 和 success 均保留 false。任何未预期失败均返回非零。合成成绩不计入历史 M7 对照表。

## 端到端模仿学习闭环（`davinci learn`）

[`davinci_rcm/learning/`](../davinci_rcm/learning/) 在零新增必需依赖下打通了采集、过滤切窗、策略训练、SHA-256 检查点校验与护栏闭环评测：

- `davinci learn collect --out DIR`：收集离线专家轨迹（加 `--include-teleop-smoke` 可混入遥操作样例）。
- `davinci learn train --data DIR --out CKPT`：通过 `load_training()` 与只读 `safety_vetoed` / `segment_start` 掩码构建动作块数据集（绝不打开 `eval_*`），压缩可见空闲过渡帧并携带暂停断点，过滤被拦截帧与跨段窗口；使用纯 NumPy 双层 GELU MLP（`4×12` 均值/最大 RGB 池化 + 12 帧可见性历史 + 48 维编码器，`chunk_size=4`，步 0 加权）完成训练并保存带 SHA-256 的检查点。
- `davinci learn eval --policy CKPT --compare-fsm --ood-noise 2.5`：通过 `ActionCodec` 把 24 维增量解码为 `Action` / `JawAction`（`clamp=False`，OOD 超限动作原样交给 `SafetyShield` 拦截），在 `control_context()` 内闭环运行，回合结束后由 `score_episode()` 独立结算。
- `davinci learn pipeline`：一键跑通采集、训练、校验重载、三类可观测视觉工况（`nominal`、`occlusion_transient`、`occlusion_persistent`）、`relax_large` 对照与 OOD 护栏压测。注意：`relax_large` 中的软性张力回松在简化离线传感接口中不可观测，且不是硬拒止项，因此策略完成切通不代表恢复了张力。

研究仅针对非解剖 PBD 试片。模型应变不是实测组织力。M3 解剖定位仍受阻，不作临床安全宣称。
