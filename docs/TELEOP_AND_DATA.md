# 遥操作台与演示数据

## 胆囊床场景的录制扩展

用 `davinci teleop --backend chole --record recordings` 启动[可选 GPU 场景](CHOLE.md)。F9 切换录制。新回合保留 `ep_NNNN/{meta.json,episode.npz}`，元数据为 `backend=chole`、`schema_version=davinci.chole.v1`、`scene_version=M15`。按元数据的 `action_names` 解析动作，其中增加一列 `psm2_hook_pulse`。固定电钩的双叶编码器恒为零。每行记录动作前的无字 RGB、可选轴向米制深度、48 路模拟编码器，以及步进后的评估。透明薄膜、腕壳、液滴和烟雾不写入不透明表面深度。

M15 在元数据中保存实际局种子 `episode_seed`、`randomize`、`quality` 和每轴采样数 `ss`。用同一版本、套件、视角、开钳状态和 `--seed N` 复现该初始局。固定布局用 `--fixed` 且种子为空。元数据不随策略样本返回。接触时录下指令请求，下一行编码器反映实际执行的行程。

新增独立评估流均以 `eval_` 开头。除 `proximity_mm` 为两列外，每项每步一个标量。旧记录可缺省，训练读取器的字段清单保持不变。

| 后缀 | 说明 |
| --- | --- |
| `lift_mm`、`lift_p10_mm` | 全部材料附着位置相对起始跨度的向外增量，分别取均值和第 10 百分位，单位 mm |
| `exposed_fraction` | 当前仍承载且已满足局部离断条件的连接占初始连接的比例。完整游离后回到 0 |
| `load_ratio`、`tension_warning` | 存活连接最大拉伸应变与各自强度之比及高张力预警 |
| `contact_limited`、`contact_stops`、`travel_reduction` | 本步是否限位、累计限位步数、本步最大行程削减比例 |
| `proximity_mm` | PSM2 与囊壁、肝床的有符号间隙，正值上限为 3 mm |
| `wall_residual_mm`、`bed_residual_mm` | 解算后 PSM2 与两处采样表面的残余重叠量，单位 mm。旧的 `wall_overlap_mm` 反映求解过程中的压缩量 |

M14 起弯剪默认总开度为 0.68 rad。按 H 后，工作台逐步生成绝对开度指令，录制的 PSM2 开合分量为每步相对观测开度的增量，单位为 rad。再次按 H 从当前开度反向。Tab 转腕时，腕部角增量仍占原来的三个通道，杆部的补偿由局部逆解计算，实际构型从编码器读取。暂停、失焦、拒绝动作及重置均清除后续自动动作。M13 的单步整幅闭剪指令超过新执行器的行程上限。旧回合仍可读取和导出，按旧指令重新仿真时应检出对应的版本。

M13 新增五项步进后的 `float64` 评估流。旧回合可以缺省，训练读取器不打开这些字段。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `eval_cavity_volume_mm3` | `(steps,)` | 当前内壁闭合曲面的有向体积，单位 mm³ |
| `eval_cavity_target_mm3` | `(steps,)` | 初始内腔体积减累计排液量，供下一步求解。检查容积误差时用上一步的目标 |
| `eval_wall_volume_mm3` | `(steps,)` | 当前囊壁及实心抓持端的四面体体积之和，单位 mm³ |
| `eval_rim_depth_mm` | `(steps,)` | 沿破口边界采样的平均切缘深度，单位 mm。未穿孔时为零 |
| `eval_tooth_shear_mm` | `(steps, 2)` | PSM1、PSM3 各自接触区的最大切向弹性位移，单位 mm。无接触时为零，不能据此换算夹持力 |

M12 增加以下步进后评估流，类型为 `float64`。旧回合可缺省，训练白名单保持不变。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `eval_pressure_ratio` | `(steps,)` | 排液后的相对压力，受压时可高于 1，无物理压力单位 |
| `eval_reservoir_mm3` | `(steps,)` | 预载支持的剩余可排量，单位 mm³，不代表整个胆囊容积 |
| `eval_discharge_mm3_s` | `(steps,)` | 本步从可排量扣除的体积除以步长，单位 mm³/s，包含仍在挂珠中的新增液体 |
| `eval_rest_loss_mm3` | `(steps,)` | 累计缩小的外包络参考体积，单位 mm³。M12 为实心体体积变化，M13 的内外壁同步扫过等体积，囊壁材料参考总体积保持不变 |
| `eval_bridge_count` | `(steps,)` | 当前仍与囊壁相连的液滴组数 |
| `eval_crosslink_failures` | `(steps, 3)` | 斜向纤维按首次失效原因累计，依次为拉断、失去主锚支撑、器械直接离断 |

每步的剩余可排量、待释放挂珠、囊壁液膜、空中胆汁和肝床胆汁之和应等于初始可排量。液桥只连接已计入空中体积的液滴。多处破口共用一份可排量。

M11 扩展了穿孔评估。两项均为步进后的 `float64` 标量，形状为 `(steps,)`。旧回合可缺省，训练读取器不加载这两项。

| 字段 | 含义 |
| --- | --- |
| `eval_aperture_mm2` | 当前变形表面上被移除的外壁面积，单位 mm²。按翻边前的裁剪三角形求和，相邻破口的重叠部分只计一次。M12 将该面积与剩余可排量和受压情况共同用于计算流量 |
| `eval_rim_faces` | 当前五层切缘的三角形总数，排除外壁残片和内衬。完整囊壁为零。该值受网格分辨率影响，独立于结缔膜的 `eval_removed_faces` |

深度图包含切缘和凹入的内衬。首次穿孔所在行的深度仍为动作前的观测，下一行才可看到新几何。

M10 增加三项步进后评估流，均为 `float64`，旧回合可缺省。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `eval_jaw_bulge_mm` | `(steps, 2)` | 近 PSM1、PSM3 两半囊壁受邻近挤压后向自由空间突出的最大位移，单位 mm |
| `eval_bridge_length_mm` | `(steps,)` | 最长胆汁液桥的两端直线距离，单位 mm，无连接时为零 |
| `eval_airborne_mm3` | `(steps, 2)` | 空中血液和胆汁的体积，含仍由液桥牵住的液滴，单位 mm³ |

核对体积时，对血液和胆汁分别累加肝床液膜和空中液滴，胆汁再加囊壁液膜。与已发射包数分别乘以 0.046 和 0.0595 mm³ 比较。待释放的挂珠尚未计入发射量。液桥绘制、光学波纹和器械沾染不另加体积。

M9 增加两项标量评估流，类型均为 `float64`，形状均为 `(steps,)`。`eval_focus_mm` 为沿光轴的合焦距离，单位毫米。`eval_plate_exposure` 为肝床附着区按局部覆盖密度加权的离断份额，范围为 0 到 1。撕裂也会显露肝床，统计安全离断请使用评分器的 `dissection_ratio`。两项都在步进后写入，和该行的动作前图像相差一个仿真步。旧记录无需补齐。

M8 增加三项独立评估流。每帧的 `eval_crown_mark` 和 `eval_pole_pallor` 依次记录囊壁近 PSM1、PSM3 两半的齿尖印迹与局部褪色峰值，范围均为 0 到 1。压痕深度另见 `eval_pole_depth_mm`。标量 `eval_respiration_mm` 是当前呼吸驱动的参考位移，各点实际高度还受位置、器械与牵拉影响。回放和训练读取器仍支持旧记录。

M7 增加三个无量纲评估量。`eval_scope_gain` 是镜头随时间调整的增益分量，`eval_haze` 表示烟雾的累积与消散，`eval_lens_film` 表示前镜片的结露强度。水膜折射只作用于 RGB。回放读取保存的画面，仍可加载不含上述字段的 M6 记录。

`eval_removed_faces` 统计移除的三角面，`eval_thermal_peak`、`eval_bed_conversion`、`eval_wall_conversion` 记录无量纲热反应，`eval_bubbles` 是当前微泡数。`eval_residue` 依次记录蛋白、血液、胆汁和焦化残留的最大值。训练端使用 `davinci_rcm.sim.chole.records.training` 逐帧读取白名单，禁止打开 `eval_*`。HDF5 全量导出包含评估流。回放先校验 NPZ 摘要。

```sh
davinci replay recordings/ep_0000 --mp4 replay.mp4 --export-hdf5 replay.h5
```

以下为原试片后端的录制说明。

## 启动和分集

按[快速开始](QUICKSTART.md)安装后，Windows 可用 `StartTeleop.cmd` 启动同一键盘控制台。首次练习推荐离线模式。下列回放命令假定首个回合已关闭并保存。

```powershell
davinci teleop --offline --record recordings
davinci teleop --record recordings --port 25670 --exe "$env:COPPELIASIM_ROOT\coppeliaSim.exe"
davinci replay recordings/ep_0000 --contact-sheet frames.png --export-jsonl index.jsonl
davinci replay recordings/ep_0000 --export-hdf5 demos.h5
```

第一、二行是两种独立启动方式，默认启动仅绑定 `127.0.0.1` 的浅色医疗极简本地 Web 工作台（零额外依赖、每会话 CSRF 令牌校验，可通过 `--ui-port PORT` 指定端口、`--no-browser` 禁止自动弹窗，也可用 `--ui tk` 切回 Tk 窗口）。离线模式使用正交投影的单轴合成轨道，适合测试输入、护栏、录制及回放。再加 `--smoke` 可无界面执行固定 29 帧键盘序列，首帧故意触发一次弱抓持拦截。

真实模式启动自己的无界面 CoppeliaSim 进程。可用 `--exe`、`COPPELIASIM_ROOT`、`COPPELIASIM_HOME` 或 PATH 指定程序。请使用空闲端口，另需该端口加 20 可用。启动器拒绝接管已监听的实例，只清理本次启动的进程。场景仅操作暂存副本。

| 按键 | 行为 |
| --- | --- |
| 空格 / Esc / 失焦 | 运行或暂停 / 暂停 / 自动暂停并清空按键 |
| WASD、QE / IJKL、UO | 左手与剪刀各自的画面平移、轴向进退 |
| Tab / Shift | 切换腕部转动 / 四分之一增量微调 |
| F / H | 左钳与剪刀开合，同手开合优先 |
| G / R / T | 左钳向标定参考点靠近或取消 / 补拉 / 放松 |
| 0 / 1 / 2 / 3 | 辅助钳停止 / 夹持 / 有限预算补拉 / 释放并撤回 |
| 方向键、4 / 5 / 6 | 调镜、跟随双手 / 跟随剪刀 / 回中。跟随依赖真实相机标定 |
| V / C / ?(F1) | 切换人工参考标注 / 仅缩放显示（传感器内参固定）/ 打开或关闭快捷键抽屉（Web 模式） |
| F9 | 开始或暂停录制。未指定目录时按 F9 会使用当前目录下的 recordings |
| 暂停后 F5 / 关闭窗口 | 完成当前非空回合并重置 / 等待最后一集落盘并退出 |

启动后默认暂停。建议先确认辅助钳和左钳已张开，再用 G 接近标定点、F 闭钳、2 启用辅助。双侧接触未达标时剪刀会被拒止。G 和辅助钳使用名义参考点，每次靠近最多 1 mm，最多 16 次。真实夹持和到达性有待实测。

## 数据边界

旧控制台曾使用模型节点与数值应变进行投影和补拉。新版只在创建试片之前取得机器人归位标定，运行时使用编码器、已接受的轴向命令历史、相机参数与枚举级护栏信号。辅助目标使用固定的台面参考位置，不能跟踪变形的组织边缘。动作仍由 SafetyShield 逐条批准。V 标注、C 缩放、应变曲线、四臂遥测、护栏事件流与状态文本只绘制在浏览器或 Tk 显示层，绝不写入录制帧或回流控制回路。

## 录制与完整性

`--record DIR` 使首个运行帧开始录制。`--no-depth` 省略深度。每集先在输出目录下的隐藏临时目录按列流式暂存，完成后逐列写入 NPY 头与数组流，生成 ZIP64 兼容的压缩 NPZ 和 UTF-8 元数据，最后同卷重命名为下一个空闲的 `ep_NNNN`。空集不发布。异常写入清理暂存，已有回合不会被覆盖。操作系统强制终止进程时可能残留隐藏暂存目录，回放只接受完整目录。SHA-256 用于一致性核验，不提供来源认证。

## 一行数据对应哪一刻

每个 `ep_NNNN/` 内只有 `meta.json` 与 `episode.npz`。`schema_version` 为 `davinci.teleop.v1`。`meta.json` 包含来源、真实或合成后端、验证方式、研究边界、相机投影与标定、编码器顺序、动作命名与单位、回合统计及 `episode_sha256`。真实相机记录较长图像边对应的视场角，正交相机记录米/像素并将 FOV 设为 null。每行对应一次运行更新，观测来自动作前，评测来自执行及步进后。

| 数组 | dtype 与形状 | 用途 |
| --- | --- | --- |
| obs_rgb | uint8 [T,H,W,3] | 未叠字的原始 RGB |
| obs_depth_m | float32 [T,H,W] | 配准深度，米，可省略 |
| obs_qpos | float64 [T,48] | 按 encoder_names 顺序，直线关节为米，旋转关节为弧度 |
| action | float64 [T,24] | 本帧请求量，含可能被拒绝的动作 |
| action_applied | bool [T,4] | PSM1、PSM2、PSM3、ECM 各自已提交的命令。无命令也为假 |
| timestamps_s / segment_start | float64 / bool [T] | 相对首帧的单调时间和片段起点。暂停前后不应组成连续训练窗口 |
| safety_vetoed / safety_codes | bool / Unicode [T] | 是否被拦截及原因。veto_count 按被拦截帧统计 |
| eval_cut_mm / eval_strain | float64 [T] | 连续切通长度和模型中位应变，仅供评测 |
| eval_torn / eval_verified_done | int64 / bool [T] | 撕裂数与独立核实结果，仅供评测 |

动作第 0–6、7–13、14–20 列依次属于 PSM1、PSM2、PSM3。每组是世界坐标 TCP 平移增量 xyz（米）、逻辑腕部 roll/pitch/yaw 增量（弧度）、双叶总开度增量（弧度）。第 21、22 列是 ECM 偏航、俯仰增量（度），第 23 列是辅助目标编号 0–3。ECM 插入量保持固定。若一条请求被拒，后续请求停止执行，此前各臂已提交的命令仍写入掩码。参考动作训练前建议排除被拒帧及跨暂停、跨回合窗口。

## 训练、过滤与导出

`source` 区分 `teleop_simulation` 与 `autonomous_simulation`。`backend` 区分 `synthetic` 与 `coppeliasim`。导出器拒绝混合来源、不同相机、编码器顺序或深度布局。自主录制时 PSM3 由 FSM 直接控制，辅助目标编号为 0。没有动作的观察步保留零向量和全假掩码。

先用 `davinci replay` 检查数据，再划分训练片段。需要 HDF5 时在当前仓库执行 `python -m pip install -e ".[export]"`。下面的 `audit` 仅用于离线筛选，策略输入取自 `inputs`。

```python
from davinci_rcm.teleop import load_training, read_episode, export_hdf5

inputs = load_training("recordings/ep_0000")
# inputs 仅含存在的 obs_* 数组及 action
meta, audit = read_episode("recordings/ep_0000")
accepted = ~audit["safety_vetoed"]
starts = audit["segment_start"].nonzero()[0]
export_hdf5(["recordings/ep_0000"], "demos.h5")
```

`load_training()` 校验整个 NPZ 的 SHA-256，以 `allow_pickle=False` 加载白名单列，不解压 `eval_*` 或安全数组。训练长度为 K 的动作块时，拒绝含被否决帧或在第 2 至 K 帧出现 `segment_start` 的窗口。先删帧再拼接会伪造跨断点的动作。完整回放另行核对所有字段的形状、数据类型、时间线和最终摘要。回放与导出按单集载入内存，建议控制高分辨率单集时长。JSONL 是 NPZ 转换索引，优先相对路径，Windows 跨盘符回退为 POSIX 格式绝对路径。它尚需转换才能用于原生 LeRobot 读取器。HDF5 需要 `pip install davinci-rcm[export]`，按 `data/demo_i/obs/{rgb,depth_m,qpos}`、`actions`、`eval/...` 分层，另存安全标记、片段边界和时间戳。对接具体 ACT、Diffusion Policy 或 VLA 训练器时仍需匹配其相机命名、归一化、序列切窗与任务指令。

## 科研与验收边界

合成轨道的标记感知可提供视觉证据，核实完成还需独立断边检查、闭剪撤回与零违规。真实场景没有注册适用的视觉确认器，元数据标为 `unverified_live_optics`，success 保守为 false，材料切通量仍单独报告。真实联调需核验夹钳开度口径、活动铰链路径、相机与工具标定及真实可达性。非解剖 PBD 试片的模型应变不是实测组织力。M3 解剖定位仍受阻，无临床安全宣称。
