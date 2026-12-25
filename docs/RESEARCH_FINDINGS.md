# 什么时候可以停刀

**材料切通、相机能确认、系统能安全撤回，是三个要分别检验的问题。** M7 中有切到 9 mm 却未获终点回执的回合。无标记实验又显示，即使离线能分辨断开与残连，现场也可能看不到下一刀所需的支撑区。以下数据来自封存实验，不含 `davinci demo` 的合成轨迹。

材料为非解剖 PBD 试片。PBD 应变是模型内部量，不能换算成实测组织力。[签署的解剖门控](../config/task/fascia_benchmark.json)仍为 `blocked`，M3 缺少经核验的解剖定位与配准。没有临床安全、组织保护或手术有效性结论。

## M5–M7 · 联合控制没有提高配对完成率

有标记铰链试片的工作视角负责定位和进刀。闭剪后的主复核视角必须新鲜读到 `TARGET(9)`。独立评分还要检查结构切口、闭剪撤回和撤回期间的新增损伤。

| 登记批次 | 通过 | 最能区分结论的现象 |
| --- | ---: | --- |
| M5-v4 | 5/5 | 标称、0.5 mm 深度噪声、短遮挡、松弛和重抓均获终点确认并撤回 |
| M6 v2 | 2/5 | 大幅松弛切到 9 mm，却没触发协议要求的反馈牵拉。移动和持续遮挡停在 5 mm |
| M6 v3 | 2/2 | 只重测标称与大幅松弛。后者反馈牵拉三次。没有重测两种遮挡，不能和 v2 拼成一张通过表 |

M7 在 13 个区块中各运行四种策略，同一区块共享初态与扰动。下表每格为核实完成数 / 已评分数。`davinci bench report` 核验[交付清单](../validation/task/m7_marked_hinge_v1/delivery_manifest.json)、[协议](../config/task/m7_marked_hinge_v1.json)、52 份回执和[配对判定](../validation/task/m7_marked_hinge_v1/decision.json)的哈希与绑定关系。

| 工况 | 全固定 fixed | 仅调镜 view | 仅牵拉 pull | 联合 both |
| --- | ---: | ---: | ---: | ---: |
| 标称 | 1/1 | 1/1 | 1/1 | 1/1 |
| 视角偏置 | 3/3 | 2/3 | 3/3 | 2/3 |
| 移动遮挡 | 0/3 | 0/3 | 0/3 | 0/3 |
| 大幅松弛 | 0/3 | 0/3 | 0/3 | 0/3 |
| 持续遮挡 | 0/3 | 0/3 | 0/3 | 0/3 |
| **合计** | **4/13** | **3/13** | **4/13** | **3/13** |

总计 **14/52**。剔除标称区块后，联合相对全固定为 **0 胜 / 11 平 / 1 负**。11 平中 9 对都失败，只有 2 对都完成。唯一负例是视角偏置第 11 区块，[全固定](../validation/task/m7_marked_hinge_v1/b11_fixed/receipt.json)完成，[联合](../validation/task/m7_marked_hinge_v1/b11_both/receipt.json)未完成。这个区块适合验证回放能否忠实保留失败。同一试件上三种扰动种子不足以估计新材料上的成功率。

## Phase 2 · 接触点够多，材料仍可能跟不上

双面接触机械开发组 8/8，换到保留工况只有 2/4。K 的正反两组完成四剪与释放。J 的 PSM3 在 0.050 mm 试拉时跟随了 0.04920 mm，到了 0.200 mm 预载，7 个持续接触节点的跟随中位数只有 **0.15576 mm**，低于 **0.160 mm** 门槛。两次都在扰动注入前停止，无法归因于扰动方向。

| 报警时片边仍在钳口内 | 重抓后材料贴合两侧齿面 |
| --- | --- |
| ![报警侧视](bilateral_adaptive_v3/psm3_alarm_side.png) | ![重抓侧视](bilateral_adaptive_v3/psm3_recovered_side.png) |

图为开发阶段接触对照。后续检查需沿加载过程同时追踪压缩、滑移与材料跟随。另一套有标记视觉保留组为 **3/4**，失败组第九行局部残连，复核返回未知，撤回未获授权。机械与视觉当时使用不同试片配置，分母不可合并。

## Phase 3 · 四刀在同一实例内闭环

两种已参与开发的准备条件各配固定牵拉与反馈牵拉，**4/4** 从双面抓持、预拉、四剪、闭剪撤回一直走到双钳释放。主视角依次确认完整、3、5、7、9 行，结构复核要求第十和十一行完整。每次监测 717 步，撤回和释放期间无新增断边。

第四刀是关键。预演若沿默认姿态推进，会多断 23–26 条中心外连接。按图像估计第九站位置并扣除刀刃半径与误差余量后，薄片的两次进刀缩到 1.897、1.902 mm，末刀张开后的保护余量只剩 0.067、0.070 mm。四组都通过，无法由此判定反馈优于固定。这些距离只适用于封存试片与模型。

## Phase 4 · 离线可辨，现场仍可能缺证据

| 试验 | 观察 | 限制 |
| --- | --- | --- |
| 4.5 第三轮离线资格 | 300 组机械条件共 1,600 条轨迹。半切拦截 1,200/1,200，全断识别 400/400 | 仅 395 条达到候选门槛，5 条保守判未知 |
| 4.6 v16 | 四刀、视觉判停、闭剪撤回和释放 4/4 | 复用开发初态，未进入独立批次 |
| 4.7 调镜后第三刀 v2 | 1/4 实际出第三刀，达到 14/18，切后双图仅离线复核 | 两个遮挡组缺跨镜支撑，偏镜组远边跨度 351 px 低于 360 px，均停在 10/18 |
| 4.7 对称大幅回松 | 2/4 完整撤回释放 | 两次成功共享同一机械初态 |
| 4.7 非对称回松 | 最大滑移降至 0.0952 mm，双次确认仍为 0/4 | 右钳抓持区在 212 帧中始终不可见 |

[局部残连](media/phase4_plain/partial.png)与[完全分离](media/phase4_plain/complete.png)展示了离线判读的区别。现场还必须同时看清抓持区与远边。继续减小滑移不会补回被遮挡的证据。`phase4_field_bite_v3` 已登记并锁定哈希，因外部数据盘未挂载而未运行。Q6、Q7 尚未开始。更早的无标记 Q3 未通过，不能用后来的开发工况替代。

## 如何复核

1. **工程检出**运行 `davinci bench report`。本地只读汇总 52 份封存回执，不读取原始 RGB-D，不重新运行历史控制器。
2. **完整科研历史**保存在 `archive/research-2026` 与轻量标签 `research-archive-2026`，均指向 `1f5da80f`。在拥有该引用的仓库中，可用 `git show research-archive-2026:docs/TECHNICAL_REPORT_V0_zh.md` 读原报告。Phase 2–4 的依据依次见归档 `docs/RELEASE_0_10_0.md`、`docs/PHASE3_CLOSED_LOOP_zh.md`、`docs/PHASE47_CLOSEOUT_AND_Q6_GATES_zh.md`。
3. **旧版本**从 [v0.9.0](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/v0.9.0) 查有标记评分与数据恢复，从 [v0.10.0](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/v0.10.0) 查双面接触、独立保留组与浏览器回放附件。
4. **从数组重算第 11 区块**需要单独的科研检出和 [Zenodo 数据 v1 · DOI 10.5281/zenodo.25055325](https://doi.org/10.5281/zenodo.25055325) 中的 `m7-marked-replay-public-v1.zip`。Krist Abra 以 CC BY 4.0 发布了有标记 M7 和 M5-v4/M6 回放数据。无标记模型与后续实验数据不在该包中。

以下 PowerShell 命令仅在独立的科研归档检出目录执行。先按归档 `docs/GETTING_STARTED.md` 配置对应 Python。首次检查核对 195 项锁定输入与 52 份回执，后两步再恢复第 11 区块的 146 个文件并重算四种策略。

```powershell
python -B scripts/project.py setup
$py = '.\.venv\Scripts\python.exe'
& $py -B scripts/project.py check-replay
if ($LASTEXITCODE) { throw 'Archive check failed' }
$zip = Read-Host 'Full path to m7-marked-replay-public-v1.zip'
& $py -B scripts/project.py restore --block 11 --archive $zip
if ($LASTEXITCODE) { throw 'Restore failed' }
& $py -B scripts/project.py score --block 11
```
