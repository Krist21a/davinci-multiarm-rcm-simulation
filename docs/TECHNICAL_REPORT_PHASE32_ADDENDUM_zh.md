# 技术报告补遗：第三次牵拉的首槽如何计数

**结论：首槽有独立评分，核实完成数为 0；整批仍为 `INCOMPLETE`。** 六个登记槽位中，只有首槽扣账并启动。其余五槽没有观测结果。这里不报告 0/6，也不把旧汇总器未能写入逐槽行误解为“没有采到轨迹”。本补遗接续[技术报告 v0](TECHNICAL_REPORT_V0_zh.md)，不修改[原始批次判定](../validation/task/phase32_traction_dev_v1/decision.json)。

| 问题 | 首槽已有证据 |
| --- | --- |
| 实际执行了什么？ | 候选在第三次修正时每臂牵拉 0.221530 mm，低于同一读数下旧规则的 0.300000 mm。下一次实际曝光在原带内。旧规则在这一新工况下的后续表现没有被观测。 |
| 终点和撤回是真的吗？ | 是。主复核 `031_review` 发出 `TARGET(9)`，三个结构长度均为 9 mm，随后闭钳回到就绪位，撤回未增加损伤。状态机为 `DONE`。 |
| 为什么不算完成？ | 独立评分的主门槛只有 `late_margin` 未过：`024_work` 沿工作轴高估可前进距离 **0.076914 mm**，上限是 **0.070000 mm**。没有误签；旧比例律的 `feedback_exercised=false` 是描述项，不是这个大幅松弛工况的主门槛。 |
| 为什么没有第二槽？ | 原汇总器不接受 `DONE` 与 `common_success=false` 同时出现，按预登记的基础设施故障规则封停。之后没有重开开发批，也不具备进入确认批的依据。 |

直接证据：[原始评分回执](../validation/task/phase32_traction_dev_v1/d00_candidate/receipt.json) · [停机后对图像、误差和边表的只读核查](../validation/task/phase32_traction_dev_v1/poststop_slot_audit.json) · [独立保存的 v2 回执汇总](../validation/task/phase32_receipt_summary_v2.json)。

## 离线复核

v2 把“回合如何结束”“终点及撤回是否核实”和“所有主门槛是否通过”分开。对首槽输出 `DONE_QUALITY_REJECTED`，对整批仍照录 `INCOMPLETE`。维护这两个层次的原因是：单槽有完整证据，不代表有完整的六槽开发结果。

在仓库根目录运行下列命令即可从 Git 中的 JSON 重建本补遗所引的 v2 汇总；不需要 NPZ、模拟器或网络。这是**回执复核**，不是从原始帧重新评分。

```powershell
$out = Join-Path $env:TEMP ("phase32-receipt-" + [guid]::NewGuid() + ".json")
.\.venv\Scripts\python.exe -B scripts/analysis/phase32_receipt_summary_v2.py --out $out
if ($LASTEXITCODE -ne 0) { throw 'Receipt verification failed' }
(Get-FileHash $out).Hash -eq (Get-FileHash validation/task/phase32_receipt_summary_v2.json).Hash
```

最后一行应为 `True`。[只读汇总器](../scripts/analysis/phase32_receipt_summary_v2.py)按 SHA-256 绑定核查记录、扣账记录、评分回执和运行记录；对缺件、矛盾判据、误签或未完成清理报错，不将它们归为普通任务失败。它不修改原运行器或评分器，也不能启动下一槽。
