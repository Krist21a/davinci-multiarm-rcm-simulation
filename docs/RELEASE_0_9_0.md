# v0.9.0 研究预览 · Research preview

2026-12-12 · [中文](../README.md) · [English](../README.en.md) · [复现步骤](GETTING_STARTED.md)

本版基于 `96f7dc6`，将离线分析、按组重放与环境检查整合到统一入口。复现时请检出 [v0.9.0](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/tree/v0.9.0)。本次没有重采集轨迹、修改实验阈值或签署研究验收。

Use the [v0.9.0 release](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/v0.9.0) for a fixed revision of the offline workflow. The full research data are distributed separately. For a short tour, start with the video below.

## 交付范围 · Included

- [统一入口](../scripts/project.py) 提供依赖安装及检查、M7 哈希预检、回执汇总、单区块文件恢复、原始帧重评分和离线测试。
- [本机设置](../project.example.toml) 由启动入口读取。模拟器配置目录只传给显式启动的 Python 子进程及其后代。项目本机路径和旧实验代码分离。
- [架构与重放数据流](GETTING_STARTED.md) 描述执行、观察及独立评分的边界。原实验脚本、相对路径和受哈希约束的文件保持原样。
- [离线 CI](../.github/workflows/offline-suite.yml) 在常规回归前核对 M7 源码与回执。手动运行时可以额外选择 `replay_block_11`，从 Zenodo 下载约 4.78 GB 并复核四条回执。普通推送与拉取请求不会下载这个 ZIP。

## 34 秒演示 · Footage provenance

[观看双语视频](media/marked-four-arm-replay.mp4)

| 时间 / Time | 素材与证据 / Source |
| --- | --- |
| 00:00–00:08 | 早期四臂 CAD 运动录像，展示机械臂分工。Early kinematics example, recorded separately from the benchmark. |
| 00:08–00:34.2 | [M6 v3 大幅松弛回合](../validation/task/m6_hinge_support_v3/relax_large/run.json)的 26 张 RGB 观测，按采集顺序播放。The display holds frames for readability. It shows the most recent review result, three bilateral corrections and the last 9 mm review. |

末尾的撤回结论来自[独立评分回执](../validation/task/m6_hinge_support_v3/relax_large/decision.json)。画面停在终点复核帧。该回合只代表 M6 v3 的一个已登记工况。M7 的三组大幅松弛比较均未完成。The final image is the target review. The return is documented by the archived scorer. This single M6 example cannot establish M7 policy superiority.

## 复核记录 · Verification scope

| 项目 | 本机核验 |
| --- | --- |
| 环境 | Windows，Python 3.13.5，在隔离副本中安装并核对 12 个锁定依赖 |
| 离线套件 | 965 项通过，失败、错误、跳过均为 0。含本机外部构建产物及回归数据 |
| M7 预检 | 195 项源码与配置绑定，52 份回执。12 个扰动配对为 0 胜、11 平、1 负 |
| 缺件检查 | 隔离副本不含原始帧时，第 11 组重评分因缺失文件退出 |
| 文件恢复 | 从此前匿名下载并留存的公开 ZIP 核对第 11 组 146 个文件。首次写入 146 个，再次运行写入 0 个 |
| 第 11 组重放 | 全固定与仅牵拉完成，仅调镜与联合未完成。四条评分均与封存记录一致 |

Verification used a fresh environment on the same workstation. The complete suite includes external artifacts absent from a standard clone. The earlier seven-frame study bundle, markerless weights, local settings, virtual environments, simulator installation and large replay archives are excluded. Download the [marked arrays](https://doi.org/10.5281/zenodo.25055325) and [offline fixtures](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/data-offline-regression-v1) separately.

## 复现范围 · Reproduction scope

本机隔离副本中有两项测试因缺少额外数据而跳过。独立 Windows 运行器若缺少外部构建产物，还会跳过依赖这些产物的测试。各次运行的实际数目和原因以 [Actions](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/actions/workflows/offline-suite.yml) 中的 `offline-suite-report` 为准。第 11 组四条回执一致，其中两条达到完成标准。

The registered studies retain their original conclusions. Anatomical placement remains blocked, markerless Q3 remains below its development criteria, and the marked 3.2 batch remains incomplete.
