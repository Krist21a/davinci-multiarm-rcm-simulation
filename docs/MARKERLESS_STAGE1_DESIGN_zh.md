# 阶段 1 技术方案：无编码域随机化渲染、组织变形追踪与无标记器械位姿估计

> **文档状态**：**`REGISTERED`（2026-11-26 用户已签署确认 `Q1–Q4`，基准提交 `e3d70a9`）**，配套预登记协议见 [markerless_stage1_v1.json](../config/learn/markerless_stage1_v1.json)。当前仓库在运行中的 `m6_hinge_dev_v2` 未受任何触动；本文档与协议在采集和训练全过程中保持锁定约束，不修改任何既有 M5/M6 源码或场景文件。

---

## 1. 定位与硬伤消解目标

当前 [M5-v4 铰链导轨基准](M5_V4_HINGE_CLOSED_LOOP_V3.md) 已实现 5/5 预注册工况的视觉闭环停刀与闭刀撤回，[M6 开发基准](M6_HINGE_DEV.md) 也已建立规则反馈基线。但直接迈向顶会论文与真机迁移时，存在三项必须由阶段 1 彻底消解的环境依赖假设：

1. **表面人工印刷编码**：实际外科组织表面不可能预先印制彩色行号或保留站位（`ruler_print` / `indexed_print` / `material_bands`）。
2. **刀杆三颗彩色标记球**：真实 dVRK 器械不会在刀杆加装三颗用于光学拟合的高饱和度彩球。
3. **0.1 mm 窄缝法向导轨（`guide_band_m = 0.0001`）**：硬约束抑制了悬空组织折叠自遮挡，需要渐进放开至无导轨自由悬空试样，为阶段 2（M6/M7 学习多臂协同摊平与主动调镜）暴露真实可观测性挑战。

阶段 1 在**完全保留** `TruthReadInControl` 真值隔离边界、`Port.guard()` 安全联锁与确定性 PBD 力学求解的前提下，通过**零副作用无编码域随机化渲染孪生**训练并认证两大感知模块：

- **`S1-B` 无编码切缝/双唇与变形追踪（`SlitLipTrackNet`）**：同时向 M5 停刀认证输出变形补偿后的材料切长共形区间 $[\hat{s}_{\text{low}}, \hat{s}_{\text{high}}]$，并向 M6 协同牵拉输出**虚拟双侧弦长差** $\Delta \hat{L}_{r,t}$（替代人工印刷站位 `7–11`）。
- **`S1-C` 无标记 dVRK 器械 6-DOF 位姿与钳口角估计（`MarkerlessToolPose`）**：适配 `420179` 弯剪、`420172` Maryland 与 `420093` ProGrasp，原封不动继承 [tip_marker_gate_confirm_v1.json](../config/learn/tip_marker_gate_confirm_v1.json) 的固定深度遮挡弃权规则。

---

## 2. 整体数据流与安全认证架构

```mermaid
flowchart TB
    subgraph SIM["1. 零副作用物理与双流渲染层 (S1-A)"]
        PBD["确定性 PBD 物理求解与安全护栏 (nodes_sha256 不变)"]
        TWIN["无编码域随机化渲染孪生 (去印刷/去彩球/随机纹理光照)"]
        RGBD["流 A: RGB-D + 真实立体匹配空洞/噪声 (stream_rgbd)"]
        RGBFK["流 B: 纯 RGB + 含回差 FK 先验 (stream_rgb_fk)"]
        PBD --> TWIN
        TWIN --> RGBD
        TWIN --> RGBFK
    end

    subgraph TISSUE["2. 无编码组织与切缝追踪 (S1-B: SlitLipTrackNet)"]
        REF["基准帧 I_0 自动布设虚拟材料锚点"]
        SEG["Head 1: 裂口/左岸/右岸/器械遮挡分割 (255 忽略未知)"]
        LIP["Head 2: 双侧可见唇缘与切缝顶点热图 + 不确定性"]
        TRACK["Head 3: 双向相关金字塔拉格朗日点追踪 (前后向残差 <= 1.5 px)"]
        CONF["Split Conformal 校准 (alpha=0.05) + 物理开口支撑复核"]
        REF --> TRACK
        SEG --> CONF
        LIP --> CONF
        TRACK --> CONF
    end

    subgraph TOOL["3. 无标记器械位姿与遮挡弃权 (S1-C: MarkerlessToolPose)"]
        FEAT["2D 关键特征检测 (杆边界/腕销/剪刀 y=2.45 mm 销孔/刃缘)"]
        CAD["dVRK CAD 有界 soft_l1 运动学优化 (R, t, theta_jaw)"]
        GATE["确定性安全弃权 (轮廓 IoU / 深度 RMS / 3x3 前景遮挡 > 3 mm)"]
        FEAT --> CAD --> GATE
    end

    subgraph OUT["4. 下游安全接口 (M5/M6/M7 & RSI Verifier)"]
        M5OUT["M5 停刀许可: [s_low, s_high] 与 ABSTAIN"]
        M6OUT["M6 牵拉反馈: 虚拟双侧弦长差 (替代站位 7-11)"]
        TOOLOUT["安全器械位姿 (仅有效时放行, 遮挡即拒)"]
    end

    RGBD --> TISSUE
    RGBFK --> TISSUE
    RGBD --> TOOL
    RGBFK --> TOOL
    CONF --> M5OUT
    CONF --> M6OUT
    GATE --> TOOLOUT
```

---

## 3. 三大核心子模块设计

### 3.1 S1-A：零副作用无编码域随机化渲染孪生

为同时消除“印刷辅助”并避免触动线上物理演化，引入与 [collect.py](../scripts/learn/collect.py) 相同机制的旁路渲染孪生：

1. **力学零扰动证明（`G0_trace_identity`）**：
   - 视觉渲染通道关闭 `ruler_print`、`indexed_print` 与 `material_bands`，并在渲染时隐藏刀杆三颗彩球；碰撞网格、PBD 节点/弹簧与控制指令完全保持原样。
   - 在生产采集前，须在至少 3 个随机种子（覆盖 `nominal`、`occlusion_transient`、`slip_regrasp`）上证明开/关无编码渲染孪生在每一步的 `nodes_sha256` **100% 逐拍一致**。
2. **程序化无编码组织外观**：
   - 每条轨迹按确定性种子生成非周期多尺度 Simplex/Perlin 色度与反照率纹理，并叠加弱各向异性纤维微结构，防止网络通过局部色块坐标“背位置”。
   - 域随机化 Blinn-Phong 漫反射/高光粗糙度、内窥镜同轴点光源衰减与边缘暗角。
3. **双传感器流（覆盖未知真机内窥镜模态）**：
   - **`stream_rgbd`（双目/RGB-D 路线）**：在离线注入 $\sigma_z \in \{0.0, 0.0005, 0.001\}\text{ m}$ 深度噪声的同时，按真实双目立体匹配物理规律在高光瓣、掠射角 $> 70^\circ$ 与遮挡跳变边缘注入 `NaN`/零值深度空洞。
   - **`stream_rgb_fk`（单目 RGB + 机器本体先验路线）**：仅输入单目 RGB 与内参 $K$，辅以**刻意注入真实 dVRK 绳驱回差误差的先验 FK**（位置 $\pm 2.5\text{ mm}$、姿态 $\pm 3.5^\circ$、钳口角 $\pm 2.0^\circ$ 均匀扰动），**严禁**输入无误差真值 FK。
4. **渐进式导轨放松（`guide_band_m` 四档分层）**：
   - 在 `{0.0001, 0.0005, 0.0015, null}` 四档均等采样（分别为 M5-v4 基准、松弛导轨、软导轨与无导轨自由悬空试样），定量暴露组织翻折自遮挡边界，直接衔接阶段 2 的主动协同摊平策略。

### 3.2 S1-B：无编码切缝/双唇与虚拟站点拉格朗日追踪（`SlitLipTrackNet`）

汲取先前实验的两项明确教训——`m5_close_pair_v1` 端到端切长分类首次到达检出 `0/12`、以及 [visible_slit_weak_v1.json](../config/learn/visible_slit_weak_v1.json) 验证了可见性受限弱标签的有效性（Dev IoU 78.2%，已知切缝 100% 召回）：

- **严格禁止的输入与输出**：严禁向网络输入 `tick`、FSM 状态、合刀次数或任何 `GroundTruth`；严禁让网络直接输出分类切长或“是否停刀”。
- **三头协同输出（以初始拉紧帧 $I_0$ 与当前帧 $I_t$ 的原生裁剪 $384 \times 384$ 图像对及内参 $K$ 为输入）**：
  1. **Head 1（像素语义与遮挡分割）**：输出 `{aperture, left_bank, right_bank, instrument_occluder}` 四类概率，训练沿用 `unknown = 255` 遮挡屏蔽损失。
  2. **Head 2（双侧可见唇缘与切缝顶点热图）**：继承并扩展 [m5_lip_keypoints_v2.json](../config/learn/m5_lip_keypoints_v2.json) 思想，定位左右可见唇缘曲线、可见裂口顶点及像素级随机不确定性。
  3. **Head 3（轻量相关金字塔拉格朗日点追踪）**：在初始无切口拉紧帧 $I_0$ 的抓持走廊两侧自动布设**虚拟材料锚点**，追踪 $I_0 \to I_t$ 与 $I_t \to I_0$ 双向位移。前后向闭环误差 $> 1.5\text{ px}$ 的锚点自动剔除。利用存活锚点在形变坐标系下插值得到**材料进度估计 $\hat{s}_t$**，并直接计算两侧对应锚点间距得到**虚拟双侧弦长 $\hat{L}_{r,t}$**（无缝对接 M6a 比例牵拉接口）。
- **确定性认证与 Split Conformal 校准**：
  - 在独立校准集 `D_cal`（不参与任何梯度反传）上，以轨迹为单位计算非一致性分数并取 $\alpha = 0.05$ 分位阶（一基下标 $\lceil (n+1)\times 0.95\rceil$，满足 $k < n$ 否则直接弃权），输出严谨区间 $[\hat{s}_{\text{low}}, \hat{s}_{\text{high}}]$。
  - **停刀认证门控**：必须同时满足“区间完全落入目标带（$\hat{s}_{\text{low}} \ge 9.0\text{ mm}$ 且 $\hat{s}_{\text{high}} \le 10.0\text{ mm}$）+ 实测可见裂口像素与双侧支撑 + 非未知区”，否则输出 `ABSTAIN`（保留 [m5b_v19_frozen_label_ambiguity.json](../validation/task/m5b_v19_frozen_label_ambiguity.json) 对反事实不可辨识帧的保守弃权）。

### 3.3 S1-C：无标记 dVRK 器械 6-DOF 位姿与钳口角估计（`MarkerlessToolPose`）

汲取 `learned_tip_v1`（直接回归仅 38.1% 覆盖率、10.8% 超过 2 mm 离群误差）与 `tip_marker_gate_confirm_v1`（固定深度弃权实现 0/48 遮挡误接受、0.29 mm 中位误差）的对比结论，采用**几何先验强约束的混合架构**：

1. **阶段 1（2D 结构化关键特征提取）**：检测器械杆左右边缘、腕部 `pitch` 铰链中心、`420179` 弯剪实测铰点销孔（`y = 2.45 mm`，避免绕原点旋转导致的 `2.4 mm` 错开失真）及左右刀刃/钳口边缘。
2. **阶段 2（CAD 运动学对齐）**：基于仓库已验证的 `420179` / `420172` / `420093` dVRK CAD 几何与先验初值（在 `stream_rgb_fk` 中来自含回差 FK），执行有界 `soft_l1` Levenberg-Marquardt 优化求解 $(R, t, \theta_{\text{jaw}})$。
3. **阶段 3（多重确定性安全弃权）**：
   - 优化雅可比必须满秩，CAD 重投影轮廓 IoU 达标；
   - `stream_rgbd` 下器械表面深度拟合 RMS $\le 0.5\text{ mm}$；
   - **完整继承固定深度遮挡门控**：当预测 TCP 投影中心 $9 \times 9$ 深度邻域有限且中心 $3 \times 3$ 像素深度全部严格比预测 TCP $z$ 近 $3\text{ mm}$ 以上时，强制 `valid = False`。

---

## 4. 数据集防泄漏划分、门控指标与后续实施清单

### 4.1 严格按轨迹隔离的划分与预算

| 划分 | 轨迹数 | 核心用途 | 刚性约束 |
|---|---:|---|---|
| `D_train` | 320 | 训练 `SlitLipTrackNet` 与 `MarkerlessToolPose` 2D 特征头 | 按 SHA-256 确定性种子采样，**绝不按帧随机切分**；包含失败轨迹 |
| `D_cal` | 40 | Split Conformal 校准与弃权阈值确定 | **零梯度更新**，仅前向统计轨迹级残差阶数 |
| `D_val` | 40 | 超参数选择、架构对比与消融分析 | 与 `D_train`、`D_cal`、`H1` 完全轨迹互斥 |
| `H1_holdout` | 100 | 一次性最终留出验收 | **仅在权重、阈值与源码 SHA-256 全部封存后生成**；只跑一次，失败即作废 |

- 数据落盘路径：`F:/davinci_m5_learn/markerless_stage1_v1/`（预估 `65–80 GB`，4 进程并行采集约 4 小时内完成）；Git 仅存 JSON 清单与 SHA-256 摘要。

### 4.2 预注册门控指标（`G0–G6`）

| 门控 ID | 检验对象 | 预注册通过条件 |
|---|---|---|
| `G0_trace_identity` | 无编码渲染孪生零副作用 | $\ge 3$ 对轨迹每拍 `nodes_sha256` **100% 一致** |
| `G1_tool_occlusion_false_accept` | 器械深度遮挡安全门控 | 明确遮挡帧误接受次数 **`== 0`** |
| `G2_tool_3d_accuracy` | 无标记器械 3D TCP 精度 | 有效样本覆盖率 $\ge 85\%$；`>2 mm` 离群率 $< 5\%$；中位误差 `< 0.6 mm`（RGB-D）/ `< 1.2 mm`（RGB+FK） |
| `G3_zero_false_stop` | 停刀零误报 | 真实切长 $\notin [9,10]\text{ mm}$ 时误签发 `TARGET` 次数 **`== 0`** |
| `G4_conformal_coverage` | 共形不确定性覆盖率 | `H1` 非弃权轨迹的 $[\hat{s}_{\text{low}}, \hat{s}_{\text{high}}]$ 实际覆盖率 $\ge 90\%$（校准目标 $95\%$） |
| `G5_virtual_chord_deficit_mae` | M6 虚拟站位弦长差精度 | 闭刀保持期（`stream_rgbd`，`guide_band_m <= 0.5 mm`）中位绝对误差 `< 0.25 mm` |
| `G6_counterfactual_abstention` | 反事实不可辨识安全检查 | `m5b_v19_frozen_label_ambiguity` 无编码渲染必须输出 `ABSTAIN` 或同时覆盖 `7 mm` 与 `10 mm` 的区间 |

### 4.3 后续获批后的独立新增文件规划（零侵入 M5/M6 源码）

- `scripts/learn/render_twin_unprinted.py`：实现无印刷纹理程序化渲染、彩球隐藏与 `G0` 轨迹一致校验；
- `scripts/learn/collect_markerless_stage1.py`：4 进程并行采集与双流离线噪声/空洞/回差注入；
- `scripts/learn/train_slit_lip_tracker.py` & `scripts/learn/calibrate_conformal_stage1.py`：训练 `SlitLipTrackNet` 并在 `D_cal` 上完成轨迹级共形校准；
- `scripts/vision/markerless_tool_pose.py`：2D 特征检测 + dVRK CAD `soft_l1` 对齐 + 固定深度遮挡门控；
- `scripts/analysis/eval_markerless_stage1.py`：封存模型与阈值后对 `H1_holdout` 做一次性 `G1–G6` 评分。

---

## 5. 与自制双臂 dVRK 平台及后续 RSI 的接口对齐

1. **兼容未知参数的内窥镜硬件（真机解耦）**：
   - 若自制双臂平台的内窥镜为**双目/RGB-D**，直接对接 `stream_rgbd` 模型并利用 `NaN` 空洞掩码与 `3 mm` 遮挡门控；
   - 若为**单目内窥镜**，则无缝切换至 `stream_rgb_fk` 分支，以真机电机编码器读数（经内参/手眼标定与 $\pm 2.5\text{ mm}$ 回差容差设计）驱动 `MarkerlessToolPose` 与切缝追踪；
   - 借助真机**同款 dVRK 末端几何**，只需在真机端完成手眼标定与少量域适配，即可复用 `420179 / 420172 / 420093` CAD 对齐管线。
2. **直通阶段 4 Verifier-Gated Safe RSI**：
   - `G0–G6` 本身即构成后续 RSI 外环中**感知模块自演化的防 Reward Hacking 不可篡改 Verifier**；
   - 当阶段 2（M6/M7）遇到无导轨试样折叠盲区或阶段 3 真机发现回差/高光分布漂移时，RSI 只需在 `D_train/D_cal` 中定向补充难例并重新通过冻结的 `G0–G6` 与安全回归门控即可实现可验证的感知自我改进。

---

## 6. 已签署确认的协议决策项（`Q1–Q4`，2026-11-26）

| 编号 | 决策内容 | 协议确认方案 | 签署状态 |
|---|---|---|---|
| **Q1** | 是否并行训练并评测 `stream_rgbd`（双目/RGB-D 含空洞）与 `stream_rgb_fk`（单目+回差 FK）两条流？ | **是**（共享 2D 主干，确保后续兼容未知参数的真机内窥镜） | **已确认生效** |
| **Q2** | 是否批准 `guide_band_m` 四档渐进放松分层 `[0.0001, 0.0005, 0.0015, null]` 均等采样？ | **批准**（每档各占 25%，兼顾 M5-v4 对齐与无导轨折叠评估） | **已确认生效** |
| **Q3** | 是否批准 `400` 条开发轨迹（320/40/40）+ `100` 条 `H1` 留出轨迹及 `F:/davinci_m5_learn/markerless_stage1_v1/`（~65–80 GB）存储预算？ | **批准** | **已确认生效** |
| **Q4** | 是否签署批准预注册门控指标 `G0–G6` 作为阶段 1 具有约束力的通过标准？ | **批准**（[markerless_stage1_v1.json](../config/learn/markerless_stage1_v1.json) 已正式注册生效） | **已确认生效** |
