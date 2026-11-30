# Markerless Stage 1：离线开发入口

本阶段只用已审计的 `development_v2_continued` 清单。不读取旧 Pilot 帧，
不生成 `H1_holdout`，不接入仿真控制，也不改注册协议或 `G0–G6`。

## S1-B 首轮训练

- 原生主相机、HD 各取 `384×384` 中心裁剪。网络只看到拉紧参考帧、当前帧和内参；
  RGB-D 使用注册噪声和空洞，纯 RGB 路径不读深度或 FK。
- `D_train` 的每条轨迹轮流进入两种分辨率和两种传感器流；保留失败轨迹。
  只在离线生成弱标签时用未扰动深度检查投影几何，不把状态、时间或结构标注送进网络。
- 首轮模型有语义、稀疏双唇/裂口顶点和双向追踪三头，没有直接预测切长或停刀的头。
  目前是弱监督开发版；稀疏双唇点不是完整唇缘曲线，器械像素正标签仅覆盖有深度支撑的弯剪刀刃。
- 轨迹级 `D_cal` 校准只前向推理：每条有可读切长的轨迹取最大绝对残差，
  每流、每分辨率独立计算一基 `ceil(0.95*(n+1))`；若 `k >= n`，报告 `ABSTAIN`，
  不补残差、不合并两条流。仅用于开发，不签发停刀许可。

PowerShell 复现入口（每次正式训练只允许一个新输出，不覆盖旧证据）：

```powershell
.\.venv\Scripts\python.exe scripts/learn/export_markerless_stage1_cad.py F:/davinci_m5_learn/markerless_stage1_v1/s1_stage1_cad_v1.npz
.\.venv-learn\Scripts\python.exe scripts/learn/train_slit_lip_tracker.py
.\.venv-learn\Scripts\python.exe scripts/learn/calibrate_conformal_stage1.py
```

## S1-C 监督范围

已采集帧只有切割臂 `PSM2 / 420179` 的 TCP、yaw frame 和钳口角标签。
`scripts/vision/markerless_tool_pose.py` 已实现给定图像特征对应关系的有界 `soft_l1`
6-DOF/钳口拟合、轮廓和秩检查、原 3 mm 深度遮挡门；这不是已训练的 2D 检测器。
现有数据不提供另外两把抓钳的
逐帧姿态，也不能从 yaw frame 标签单独确定实际腕部 pitch／杆身帧。
完整三器械训练和独立精度评估须补齐或单独验证这些监督；不得以干净 FK 替代传感器输入。
