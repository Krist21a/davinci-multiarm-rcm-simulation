# 五个入门示例

在已完成可编辑安装的虚拟环境中，从仓库根目录执行。五个示例默认离线运行，不启动 CoppeliaSim。

| 命令 | 可观察的结果 |
| --- | --- |
| `python -B examples/01_rcm_kinematics.py` | 四臂 RCM 误差、器械网格辨识、EndoWrist 逆解与正解复核 |
| `python -B examples/02_teleop_record.py --offline` | 固定键盘序列录制、SHA-256 校验、训练字段和维度。加 `--record DIR` 保留文件 |
| `python -B examples/03_fsm_autonomous_cut.py` | 14 状态控制器的转移路径及独立核实回执。加 `--scenario relax_large` 查看预算耗尽 |
| `python -B examples/04_embodied_env_policy.py` | 外部策略提交越界动作、护栏拒止、预算截断及控制上下文内禁止评分 |
| `python -B examples/05_imitation_policy.py` | 示范采集、零 `eval_*` 过滤切窗、NumPy 动作块策略训练、SHA-256 校验与 `SafetyShield` 闭环及 OOD 压测 |

## 命令行

```powershell
davinci doctor
davinci bench report
davinci demo --all-scenarios --record demos
davinci learn pipeline
davinci replay demos/ep_0000 --contact-sheet frames.png --export-jsonl index.jsonl
davinci teleop --offline --record recordings
```

`demo` 的输出为合成试片自主控制结果。`bench report` 只读封存的 M7 历史回执。两者不合并统计。交互式练习台按空格运行，F9 切换录制，暂停后 F5 分集。无图形界面时使用 `davinci teleop --offline --smoke --record recordings`。

[环境接口与动作边界](../docs/EMBODIED_ENV_AND_SAFETY.md) · [遥操作数据格式](../docs/TELEOP_AND_DATA.md) · [离线控制与评分](../docs/ARCHITECTURE.md)
