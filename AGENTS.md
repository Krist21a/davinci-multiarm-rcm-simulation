# v1.0 工程维护

面向非解剖 PBD 试片的四臂研究仿真。PSM1 与 PSM3 牵拉，PSM2 持剪，ECM 提供 RGB-D。PBD 应变不代表实测组织力，M3 解剖定位仍受阻，无临床安全宣称。

## 修改前

- 阅读 [快速开始](docs/QUICKSTART.md) 与 [架构](docs/ARCHITECTURE.md)。Python ≥3.11，依赖和命令入口在 `pyproject.toml`。使用 `python -m pip install -e ".[dev,export]"` 配置开发环境，实景依赖为 `sim`。
- `davinci_rcm/` 包含运动学、后端、试片、护栏、感知、控制、环境、遥操作和评分器。`examples/` 是四个可运行接口示例。`src/` 留存核心 Lua 和场景内嵌源码，`models/` 保留第三方出处与许可。
- 使用 UTF-8 和 LF。用 `Assets` 读取仓库资源，支持 `root` 或 `DAVINCI_RCM_ROOT`。不要修改 `sys.path`、导入归档脚本或写入机器绝对路径。

## 必须保持的边界

- 策略在 `control_context()` 内运行，只消费传感器、编码器、感知结果和枚举级安全信号。所有动作经 `SimBackend.apply_action` 与 `SafetyShield`。读数缺失默认拒绝，已推进的物理时间不得伪装回退。
- 结构仅供安全监控和独立评分。控制域内读真值必须抛 `TruthReadInControl`。训练加载器不打开 `eval_*`。修改接口时同步更新[环境契约](docs/EMBODIED_ENV_AND_SAFETY.md)、[录制协议](docs/TELEOP_AND_DATA.md)及测试。
- 实景仅用独占实例和暂存场景。不得覆盖原 `.ttt` 或接管他人端口。分开报告合成测试、实景验证和封存结果。

## 离线验收

```sh
python -B -m unittest discover -s tests -v
davinci doctor
davinci bench report
davinci demo --all-scenarios
git diff --check
git diff --cached --check
```

双平台 [CI](.github/workflows/ci.yml) 另跑四个示例、无窗口录制回放、HDF5 导出与 wheel 检查。`relax_large` 应以 `retraction_exhausted` 失败。报告测试中的跳过项。不要为了绿标改阈值或重签哈希。

## 归档

科研分支 `archive/research-2026` 与标签 `research-archive-2026` 固定于 `1f5da80f`。旧脚本、`check-replay` 和 Zenodo 恢复流程见[研究复盘](docs/RESEARCH_FINDINGS.md)。本树只读核验 M7 协议、交付清单、判定和 52 份回执。保留 `config/task/fascia_benchmark.json` 的用户签署门控。未经明确要求不推送、不移动归档引用、不重跑封存实验。
