# 四臂系统架构

同一套关节与器械定义服务三种操作者。PSM1 和 PSM3 负责双侧牵拉，PSM2 持弯剪，ECM 提供 RGB-D。所有执行器写入都经过同一处事务检查。控制器可以请求“闭剪”，只有评分器能确认“材料已连续切通”。

```mermaid
flowchart BT
    E["物理与后端 · Offline / Fake / CoppeliaSim"]
    S["SimBackend · SafetyShield 事务与步进"]
    O["只读 SensorObservation"]
    P["感知与 CutTaskFSM"]
    T["键盘遥操作"]
    A["MultiArmCutEnv 与外部策略"]
    M["安全监控 · 仅枚举"]
    R["独立评分 · EpisodeScorer"]
    D["EpisodeScore / eval_*"]
    E -->|传感器与编码器| O
    E -->|受限读数| M
    M --> S
    O --> P & T & A
    P & T & A -->|动作请求| S
    S -->|提交或回退| E
    S -->|护栏回执| P & T & A
    E -->|独立只读结构快照| R
    O -->|视觉与撤回证据| R
    R --> D
```

## 从一帧到下一帧

1. [后端](../davinci_rcm/sim/backend.py)复制 RGB、米制深度和原始编码器，底层缓冲只读。控制路径没有节点、连接表、应变数值和评分句柄。
2. [感知器](../davinci_rcm/perception/base.py)在 `control_context()` 中估计前缘与刀尖。`VALID` 表示本帧有有效证据，`OCCLUDED` 表示遮挡，`UNKNOWN` 表示证据不足。后两者不能沿用旧坐标授权闭剪。
3. [14 状态控制器](../davinci_rcm/control/fsm.py)用标记、编码器、支撑预警和上次护栏回执决策。每次最多请求一条命令。遮挡先等待或让开，再调镜、重新定位。滑脱可重抓或交接。松弛时双钳每侧每轮最多补拉 0.2 mm，共 4 轮。
4. [护栏](../davinci_rcm/safety/shield.py)逐条检查写入，逐帧检查物理推进。遥操作可在一帧内请求多条命令，环境每次 `step` 只接受一条。各臂是否已提交由掩码记录。
5. [独立评分器](../davinci_rcm/benchmark/scorer.py)结合结构快照与光学证据签发回执。`DONE`、切通 9 mm 和 `verified_done` 是三个不同的判断。评分结果没有到策略的反馈通道。

## 48 维编码器

`obs.joint_positions` 和录制中的 `obs_qpos` 按 `encoder_names` 排列。下表使用 Python 半开区间。每个关节名带小写臂名前缀，直线位移用米，转角用弧度。

| 切片 | 臂 | 近端通道 | 末端通道 |
| --- | --- | --- | --- |
| `[0:14]` | PSM1 | setup1–4、mount、shoulder、elbow、carrier | joint7、8、9、wrist_yaw_joint、joint10、11 |
| `[14:27]` | PSM2 | setup1–3、mount、shoulder、elbow、carrier | 同 PSM1 |
| `[27:40]` | PSM3 | 同 PSM2 | 同 PSM1 |
| `[40:48]` | ECM | 同 PSM2 | insertion_joint |

PSM 末端依次为插入、滚转、腕俯仰、腕偏航与两片钳口。双叶总开度是逻辑指令，不能当成一个叶片的编码器值。软件 RCM 以穿刺点到杆轴直线的距离度量误差。六自由度工具逆解还要经限位、器械能力和碰撞检查。[运动学示例](../examples/01_rcm_kinematics.py)演示正逆解复核。

## 接入另一个引擎

以 Isaac Lab 为例，先实现 [`_Engine` 协议](../davinci_rcm/sim/backend.py)，再用 `SimBackend` 的构造器注入工厂。下面展示适配器的边界，仓库尚无 Isaac Lab 实现。

```python
from davinci_rcm.sim import SimBackend

class LabBackend(SimBackend):
    def __init__(self, make_engine, *, root=None):
        super().__init__(make_engine, root=root)
```

| 引擎端口 | 实现要求 |
| --- | --- |
| `make_engine(assets, rig)`、`open`、`close` | 每次重置新建独占实例。初始化失败也能释放资源。打开时验证坐标系、单位、器械几何与相机绑定 |
| `observe`、`readings` | 前者只生成传感观测，后者单独提供限位、RCM、碰撞和角色检查所需读数。缺测不能填零放行 |
| `begin`、`write`、`commit`、`rollback` | 暂写期间物理时钟静止。保存并恢复关节、钳口、接触缓存、试片与切割使能。只有明确成功才返回 `True` |
| `tick` | 同步推进一帧，禁止后台自动步进。时间推进后的异常触发锁止 |
| `structure`、`score_structure` | 分离安全监控和独立计分。前者经监控器转成枚举，后者只由本回合的只读评分通道访问 |

保留基类的 `reset/observe/apply_action/step/close`，不向策略暴露原生客户端。先以 [FakeBackend](../davinci_rcm/sim/fake.py) 和 [事务测试](../tests/test_safety.py) 对照测缺失读数、回退失败、步后撕裂与旧评分句柄失效，再向环境注册后端。

## 资源与场景

[资源加载器](../davinci_rcm/paths.py)依次采用显式 `root`、`DAVINCI_RCM_ROOT`、源码检出目录。配置冻结为只读映射和元组。几何识别比较腕与两片钳口的中性表面，检查匹配型号的实际能力。角色名不能授予剪切能力。

- [主场景](../scenes/davinci_si_articulated_verified.ttt)用于包内 RPC。适配器只加载暂存副本，校验内嵌配置头，再拼接内窥镜控制器、器械能力与腕部、PBD 试片、双面接触、切缘及包内 `transaction.lua`。
- [内窥镜任务](../scenes/davinci_endoscope_task.ttt)、[脚端对接](../scenes/davinci_foot_docking_rcm.ttt)、[三臂对照](../scenes/davinci_three_arm_rcm.ttt)保留各自内嵌控制器与面板。脚端版本对应 [rcm_guarded_embedded.lua](../src/rcm_guarded_embedded.lua)。这三份场景可独立查看，不能替换主场景的腕部接口。
- 第三方文件和许可随模型保留。测试以 [器械来源](../models/meshes/instrument/dvrk/SOURCE.json) 和 [套管来源](../models/meshes/cannula/dvrk/SOURCE.json) 逐文件核对 SHA-256。

[环境与安全](EMBODIED_ENV_AND_SAFETY.md) · [录制与导出](TELEOP_AND_DATA.md) · [研究证据与边界](RESEARCH_FINDINGS.md)
