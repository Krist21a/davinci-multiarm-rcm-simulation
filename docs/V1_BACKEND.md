# 四臂仿真接口与离线验证

## 离线使用

在已安装 `davinci-rcm` 的源码仓库中运行。资源根目录按显式 `root`、环境变量 `DAVINCI_RCM_ROOT`、可编辑安装所在仓库的顺序选取。独立安装 wheel 时须另行提供包含 `config/`、`models/`、`src/` 和 `scenes/` 的资源根目录。

```python
from davinci_rcm.safety import control_context
from davinci_rcm.sim import Action, FakeBackend

with FakeBackend() as sim:
    obs = sim.observe()
    with control_context():
        command = Action("ecm", (0.5, 0.0, 0.08))
    decision = sim.apply_action(command)
    if decision.allowed:
        decision = sim.step(1)
    if not decision.allowed:
        raise RuntimeError(decision.code)
    image = sim.observe().rgb
```

`FakeBackend` 的时钟图样、合成编码器和默认双侧各 4 点抓持用于接口测试。它不求解物理接触。可用 `FakeSignals` 指定初始或写入后的异常读数。不要把离线夹具的成功当成机械验证。

## 命令和观测

| 接口 | 约定 |
| --- | --- |
| `Action("psm2", (yaw, pitch, insertion, roll, wrist_pitch, wrist_yaw))` | PSM1、PSM2、PSM3 均使用绝对杆轴偏航和俯仰（度）、插入量（米）、三个逻辑腕角（弧度） |
| `Action("ecm", (yaw, pitch, insertion))` | ECM 只接收前三项 |
| `JawAction("psm1", opening_rad)` | 总开合角，适配器对每片钳口下发一半。ECM 无此命令 |
| `SensorObservation` | 只读 RGB（H×W×3、uint8）、配准深度（H×W、float32 米）、一维物理编码器（float64） |
| `sim.encoder_names` | 48 个原始通道按 PSM1、PSM2、PSM3、ECM 排列。每臂依次为配置中的近端关节、插入、适用的滚转、腕俯仰、腕偏航和两片钳口。直线关节用米，旋转关节用弧度 |

`shaft_pose` 对自由滚转使用最小旋转近似。`tool_pose_fk` 需要给定中性坐标系变换，`solve_tool_pose` 允许传入独立 FK。离线数值解仍须经过护栏和场景控制器的运动与碰撞检查。

## 安全边界和回退

- 策略只接收 `SensorObservation`，调用策略时使用 `control_context()`。未标记的结构读取、控制路径提升为评分器、监控器请求原始结构均抛出 `TruthReadInControl`。独立评分器自行持有 `GroundTruth` 数据源并在 `purpose("scorer")` 中读取只读快照。护栏以 `safety_monitor` 身份读取，仅返回否决枚举。不要把评分器、原生 RPC 客户端或引擎交给策略。这是进程内 API 隔离，不能抵御任意同进程代码篡改或外部 RPC 写入。
- `check_command` 仅预检。`apply_action` 总是在同一把锁下重新预检、保存检查点、暂写、复检、提交或回退。没有接收外部放行凭据的入口。若检查点恢复失败，后续动作与步进被锁定，直到 `reset()`。
- 采用旧任务的 0.5 mm RCM 漂移上限、两侧各至少 3 个接触点、9 mm 目标加 1 mm 容差和 0.25 模型应变上限。允许牵拉臂先行建立接触。PSM2 位姿或开合命令均需双侧支撑，随后逐帧监控，直至至少推进一个安全帧且牵拉钳主动开合。开合使旧接触失效，再次使用剪刀前须取得新的双侧支撑。
- 事务覆盖单条未推进时间的动作。多条命令依次提交，不提供整批原子性。`step(n)` 逐帧复查，发现危险立即停止并要求重置。已推进的物理时间不回滚。碰撞检测使用离散采样。
- 试片为非解剖 PBD 模型，应变不代表实测组织力。M3 解剖定位仍受阻，无临床安全宣称。双面受压点、最深压缩和滑移指标仅用于监控及评分。

## CoppeliaSim 与测试范围

`CoppeliaBackend` 延迟到 `reset()` 才连接专用、已停止的 CoppeliaSim 实例。实例须能读取同一 ASCII 暂存目录。适配器仅加载私有场景副本，在内存中组合 Lua，核查几何、角色与传感器后进入同步步进。关闭时停止本次仿真、释放场景、连接和暂存目录。请使用专用实例，加载场景会替换该实例当前的场景。

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B scripts/project.py check-replay
```

Lua 测试优先查找 `LUA_LIBRARY`、`COPPELIASIM_ROOT`、`COPPELIASIM_HOME` 和本机可发现的库。可选的 `lupa.lua54` 提供 5.4 备用运行时。缺少对应运行库时明确跳过。测试执行生产 Lua 代码，关节与网格由离线夹具提供。RPC 测试使用模拟传输，尚未完成真实场景联调。
