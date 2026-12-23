# 达芬奇式多机械臂手术机器人仿真平台

[English](README.en.md) · [项目历程](#项目历程) · [场景与复现](#场景与复现) · [研究预览版](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/v0.10.0) · [开发分支](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/tree/phase4-markerless) · [开放数据](https://doi.org/10.5281/zenodo.25055325)

项目从一个几何问题开始。**三条机械臂共用狭小的操作空间时，怎样让每根器械杆始终通过各自的腹壁穿刺点？** 在 CoppeliaSim 里解决这个问题后，我们加入了第四条内窥镜臂、带腕器械和可变形试片，逐步让机器人学会看清目标、夹稳材料、协同剪切，并判断什么时候该停手。

![四臂平台全景，三条器械臂和一条内窥镜臂从手术台脚端对接](docs/overview_si_instruments.png)

**三段演示**　[三臂绕穿刺点运动](docs/three_arm_rcm_demo.mp4)　·　[脚端对接与人体场景](docs/foot_docking_rcm_demo.mp4)　·　[四臂协同剪切，有标记版，34 秒](docs/media/marked-four-arm-replay.mp4)

> 人体模型用于研究对接、穿刺点和器械可达性。切割实验在非解剖仿真试片上进行。以下记录描述仿真结果，尚未经过真机或临床验证。

## 项目历程

| 时间 | 当时要解决的问题 | 里程碑 |
| --- | --- | --- |
| 2026.11.16 | [三条臂如何在体表固定点附近运动？](#从三臂运动到脚端对接) | 软件 RCM、脚端对接、碰撞检查与回退 |
| 11.17–18 | [怎样用内窥镜引导器械？](#内窥镜与腕部器械) | 第四臂、30° 斜视镜、视觉拾放与独立腕部关节 |
| 11 月中下旬 | [怎样配合牵拉和剪切？](#让三把器械完成同一项任务) | 可变形试片、切割状态机、遮挡恢复与器械交接 |
| 11 月下旬至 12 月上旬 | [能否从画面判断切到了哪里？](#从读取模型到视觉判停) | 有标记视觉停刀、四策略对照与数据开放 |
| 12.12–13 | [如何验证抓持并复现实验？](#双钳接触与滑移恢复) | Phase 1 工程发布、Phase 2 双面接触和重抓 |
| 12.13 | [双钳与视觉能否在同一回合协作？](#双钳牵拉与视觉切割合流) | Phase 3 有标记四刀闭环，四条均完成 |
| 12.13 起 | [去除标记后能否继续自主操作？](#无标记切割与扰动恢复) | Phase 4 指定工况完成 4/4，大幅回松后完成 2/4 |

各行对应不同试件和实验协议。早期的 M 系列记录研究问题，后来的 Phase 编号记录工程阶段。各批次的完成数分别统计。

## 从三臂运动到脚端对接

腹腔镜器械可以前后插入，也可以改变方向，但器械杆经过腹壁的位置要保持稳定。控制器把这个位置设为**远心运动点（RCM）**，根据目标方向和插入量反求关节姿态。提交动作前，先检查关节限位、穿刺点偏移和网格相交。候选姿态发生碰撞时，机械臂退回上一姿态。

| [最初的三臂场景](scenes/davinci_three_arm_rcm.ttt) | [脚端对接场景](scenes/davinci_foot_docking_rcm.ttt) |
| :---: | :---: |
| <img src="docs/rcm_preview.png" width="500" alt="三条器械杆分别绕各自的固定穿刺点摆动"> | <img src="docs/foot_demo_240.png" width="710" alt="从脚端对接的全身场景和体内器械杆位置"> |
| 先单独观察杆轴和穿刺点的关系 | 加入手术台、分腿体位与 BodyParts3D 模型 |

脚端对接演示运行 **24 秒、481 个控制步**，求解失败和碰撞回退均为零。另一次障碍注入试验中，控制器拒绝了会碰撞的动作并回退。[演示范围与逐项验证](docs/DETAILS_zh.md#本次验证范围)

**穿刺点决定了三把器械能在哪里会合。** 为让两把牵拉钳够到试片两侧，项目固定剪刀和内窥镜的位置，重新搜索左右钳的入路，同时检查杆间夹角、器官遮挡、视线与臂间碰撞。场景随后加入 Si 套管和模拟气腹的腹壁模型。[穿刺点规划](scripts/build/plan_psm_ports.py) · [套管来源](models/meshes/cannula/dvrk/SOURCE.json)

<details>
<summary>为什么画面中有人体，切割实验却使用独立试片？</summary>

![不同器械入路与腕部弯折下的几何可达性对照](docs/feasibility_prostate_access_wrist.png)

保留膀胱时，即使考虑腕部弯折，也没有一个受测的前列腺侧方目标能让三把器械同时到达。模拟刚体牵开膀胱后，仍未找到通过完整几何检查的方案。因此项目保留这条解剖研究线，另用试片验证控制与视觉算法。

[8 个目标的可达性结果](validation/feasibility/prostate_access_wrist.json) · [牵开对照](validation/feasibility/bladder_retraction.json) · [M3 研究边界](docs/DEVELOPMENT_ROADMAP_zh.md)

</details>

## 内窥镜与腕部器械

第四条臂带来了第一个真正由图像驱动的任务。30° 斜视内窥镜拍摄彩色和深度图，控制器估计珠子、夹爪和目标环的相对位置，再把误差换算为器械杆的摆角和插入量。

在[早期拾放实验](validation/endoscope/visual_task_summary.json)中，6 次均把珠子放入目标环，终点中心误差为 **0.18–0.58 mm**。其中 5 次加入了相机位姿误差和深度噪声。这个阶段用程序将珠子挂到夹爪上，验证了视觉引导，夹持摩擦留到后面的双钳实验再研究。

| 腹壁上的器械入路 | 三种 Si 器械的闭合与张开 |
| :---: | :---: |
| <img src="docs/ports_si_instruments.png" width="720" alt="从体表观察器械杆与各自穿刺点的关系"> | <img src="docs/si_instrument_tips.png" width="371" alt="三种器械末端在闭合与张开状态下的对比"> |

| 机械臂 | 装配 | 在协同任务中的职责 |
| --- | --- | --- |
| PSM1 | Maryland 双极钳 · 420172 | 主抓持与牵拉 |
| PSM2 | 单极弯剪 · 420179 | 定位、进刀、闭剪和撤回 |
| PSM3 | ProGrasp 抓钳 · 420093 | 对侧牵拉，抓持丢失时可接手 |
| ECM | 30° 斜视内窥镜 | 观察、调整视野和切后复核 |

早期控制面板能让整根杆摆动，器械尖端仍缺少独立的腕部偏航。后续场景补上了这个关节，修正弯剪的销孔转轴，并让 ProGrasp 铰点随开度后移。控制器还会检查实际安装的器械几何和任务所需能力，防止把抓钳当作剪刀使用。

[视觉伺服程序](scripts/vision/visual_servo_task.py) · [腕部运动学](docs/SI_KINEMATICS_AND_SAFETY_zh.md) · [器械角色](config/instruments/roles.json) · [关节核验](validation/safety/articulation_verified.json)

## 让三把器械完成同一项任务

从拾放转向切割后，目标本身也在变形。两把钳子向外拉，试片边缘随之移动。剪刀合拢，切口张开，下一刀的目标位置也跟着变化。

| 试片怎样被剪开 | 三把器械怎样配合 |
| :---: | :---: |
| <img src="docs/tissue_cut_demo.png" width="445" alt="早期试片切割前后，分别从外部和内窥镜观察"> | <img src="docs/bilateral_adaptive_v3/08_before_9.png" width="500" alt="后续双钳实验中，两侧牵拉钳撑开试片，中间的弯剪准备进刀"> |
| 早期试片的切前与切后对照 | 后续双钳实验中的末刀准备位 |

[试片模型](src/tissue/tissue.lua)用位置动力学（PBD）模拟相连的材料节点。两片刀刃闭合时，模型断开扫过区域内的连接，并单独记录牵拉造成的撕裂。早期完整三臂仿真在正常工况下剪开 **10 mm**，没有撕裂。这个长度直接从模型连接计算。

[13 状态任务控制器](scripts/task/cut_fsm.py)负责决定何时可以合刀。视线被挡时先暂停，持续遮挡时调整内窥镜，抓持丢失时尝试重抓或交接。恢复后必须重新对准。下面的灰球模拟持续遮挡，内窥镜转动 3° 后重新取得视野，三臂随后完成切割。

![早期三臂任务遭遇灰球遮挡，暂停、调整内窥镜后恢复执行](docs/fsm_full_occlusion_persistent.png)

[任务状态与故障试验](docs/DETAILS_zh.md#切割任务状态机) · [仿真运行入口](scripts/task/run_cut_task.py)

## 从读取模型到视觉判停

早期程序可以直接数出断开的连接。要让机器人自己决定什么时候停刀，必须让它从内窥镜画面中识别切口前缘，还要分清“已经切到终点”和“最后一行只断了一半”。

最初的感知程序只随任务运行，记录刀尖、试片平面和切口位置，不发送运动指令。随后项目将视觉估计接入控制器，引入停靠复核视角，把**控制时看到的图像**与**事后评分使用的结构记录**分开。[视觉终点的演进](docs/M5_ENDPOINT.md) · [切缝分割实验](docs/VISIBLE_SLIT_TRAINING_zh.md)

![M5 有标记试片的正常剪切、遮挡恢复和九毫米视觉终点核验](docs/m5_v4_hinge_closed_loop_v3_overview.png)

| 实验 | 研究问题 | 结果 |
| --- | --- | --- |
| [M5-v4](docs/M5_V4_HINGE_CLOSED_LOOP_V3.md) | 能否看见 9 mm 终点并闭剪撤回？ | 标称、深度噪声、短时遮挡、松弛、滑脱重抓共 **5/5** 完成 |
| [M6](docs/M6_HINGE_DEV.md) | 更强扰动下，规则控制还能否完成？ | 两版分别通过部分工况，持续和移动遮挡均停在 5 mm |
| [M7](docs/M7_MARKED_HINGE_V1.md) | 同时调镜和牵拉能否提高完成率？ | 四种策略共 **14/52** 完成。12 组扰动配对中，联合策略对全固定为 0 胜、11 平、1 负 |

M7 给出一个重要反例。有一回合已经剪到 9 mm，但视觉没有确认终点，系统保留停机。此后项目把**材料切断、视觉确认、撤回释放**分开记录，避免只凭切口长度报告成功。

<details>
<summary>查看 M7 的四策略配对结果</summary>

| 工况 | 全固定 | 仅主动调镜 | 仅主动牵拉 | 两者都启用 |
| --- | ---: | ---: | ---: | ---: |
| 无扰动（基线核验） | 1/1 | 1/1 | 1/1 | 1/1 |
| 视角偏置 | 3/3 | 2/3 | 3/3 | 2/3 |
| 大幅松弛 | 0/3 | 0/3 | 0/3 | 0/3 |
| 持续遮挡 | 0/3 | 0/3 | 0/3 | 0/3 |
| 移动遮挡 | 0/3 | 0/3 | 0/3 | 0/3 |

同一行的四种策略共用初态与扰动。表内只统计同时取得视觉终点、结构确认 9 mm 并闭剪撤回的回合。[配对方案](config/task/m7_marked_hinge_v1.json) · [逐组判定](validation/task/m7_marked_hinge_v1/decision.json) · [独立核验](validation/task/m7_marked_hinge_v1/audit.json)

</details>

### Phase 1 · 让其他人能复查结果

2026 年 12 月，项目将场景、实验方案、评分脚本和验证记录整理成可复现的版本。[v0.9.0](docs/RELEASE_0_9_0.md) 提供统一命令入口，能从仓库里的 52 份封存记录重建上表。另从 [Zenodo 公开数据](https://doi.org/10.5281/zenodo.25055325) 恢复第 11 组的 146 个文件，在干净环境中重算四种策略，结果均与原记录一致。[公开回放核验](validation/task/marked_bench_zenodo_public_replay_v1.json)

## 双钳接触与滑移恢复

**Phase 2 从一个容易看错的现象开始。** 试片看起来夹在钳口里，牵拉时却未必跟着走。早期试验中，主钳按指令深入 2.50 mm，实际最深受压点却只有 1.853 mm。重新张开、调整到 3.20 mm 再夹紧，受压深度才达到 2.786 mm。

| 报警时，材料仍在两片钳口之间 | 重抓后，两侧钳面重新压住材料 |
| :---: | :---: |
| ![右钳张开，片边仍在钳口内](docs/bilateral_adaptive_v3/psm3_alarm_side.png) | ![右钳闭合，材料贴合两侧齿面](docs/bilateral_adaptive_v3/psm3_recovered_side.png) |
| PSM3 双面受压点 **0 个** | PSM3 持续受压点 **17 个**，最深 **3.681 mm** |

[双面接触模型](src/tissue/bilateral_contact_v1.lua)从两片钳口的三角网格计算材料受压情况，允许摩擦不足时发生滑移。控制器先小幅试拉，再核对同一批材料点是否持续受压、是否跟随钳口移动。抓持丢失时，一侧卸载退出，另一侧保持支撑，待重新夹稳后才继续。

- [自适应抓持对照](docs/BILATERAL_ADAPTIVE_V1_zh.md)在同一组 12 个开发工况中，从固定夹持的 9/12 提高到 12/12，11 次人为施加的脱落或滑移均被检出并恢复。
- [三臂剪切演示](docs/BILATERAL_DEMO_V2_zh.md)复现 8/8 个已知工况。[4 个新准备条件](docs/BILATERAL_HOLDOUT_V1_zh.md)中只完成 2 个，另两个因右钳牵拉时材料跟随不足而停止。
- [同期视觉实验](docs/PHASE2_VISUAL_zh.md)在另一套印刷试片上通过 6/6。[v0.10.0](docs/RELEASE_0_10_0.md) 将两套实验分别发布，保留了各自的失败工况。

## 双钳牵拉与视觉切割合流

**Phase 3 把双面接触、内窥镜取像和图像引导剪切放进同一个仿真实例。** 第一次联合试验中，两组配对都在第一刀偏切。修正刀位后，刀尖又挡住了切口入口。团队逐刀检查每次失败，把进刀前的可见性、闭合后的切通范围和双钳支撑放在同一条时间线上核验。

| 进度 | 发生过的问题 | 后续验证 |
| --- | --- | --- |
| [第一刀 · 3 行](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/ed5fbe8976839329e944c19ebe5532138c386633/docs/PHASE3_FIRST_CONFIRMATION_zh.md) | 刀尖遮住入口，无法确定切通范围 | 无遮挡 5/5 确认，受挡 5/5 拒绝继续 |
| [第二刀 · 5 行](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/ed5fbe8976839329e944c19ebe5532138c386633/docs/PHASE3_SECOND_BITE_zh.md) | 出现只切开一半的真实仿真样本 | 保留失败记录，后续两组均确认五行 |
| [第三刀 · 7 行](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/ed5fbe8976839329e944c19ebe5532138c386633/docs/PHASE3_THIRD_BITE_zh.md) | 回松时试片折面改变，剪到入口外侧 | 限制回松速度并修正深度拟合，四组均确认七行 |
| [第四刀 · 9 行](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/ed5fbe8976839329e944c19ebe5532138c386633/docs/PHASE3_CLOSED_LOOP_zh.md) | 既要切通九行，又要保留后两行 | 4/4 完成四刀、判停、闭剪撤回和释放 |

![双钳反馈控制期间的模型应变与左右牵拉量随时间变化](docs/bilateral_tension_v1.png)

*上图来自[早期牵拉反馈实验](docs/BILATERAL_TENSION_V1_zh.md)，展示控制器如何根据模型应变调节钳位。应变是仿真量，不能换算成实测组织受力。*

在 [Phase 3 四轨核验](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/ed5fbe8976839329e944c19ebe5532138c386633/validation/task/phase3_closed_loop_v1/summary.json)中，固定牵拉和反馈牵拉各完成 2/2。反馈组每条调节 15 次，模型应变与目标值的平均绝对偏差低约 6.8%。两组完成率持平。

## 无标记切割与扰动恢复

**Phase 4 去掉了试片上的印刷标记和剪刀上的可见定位球。** 工作视角用刀刃轮廓和材料表面确定相对位置，切后从广角与窄角分别测量切口。初始抓持和上料仍由预设程序完成。关节编码器与机械保护可以否决动作，视觉控制不读取仿真材料节点或断边表。

| 进刀前看刀刃与材料 | 切口底部仍有斜向连接 | 目标行完全分离 |
| :---: | :---: | :---: |
| ![素面试片与张开的剪刀](docs/media/phase4_plain/open.png) | ![半切窗口中可见暗红侧壁和残余连接](docs/media/phase4_plain/partial.png) | ![全断窗口中两侧完全分离](docs/media/phase4_plain/complete.png) |

上图来自[早期光学对照](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/ed5fbe8976839329e944c19ebe5532138c386633/docs/media/phase4_plain/windows.json)。半切和全断都能看见暗红色侧壁。早期 [Q3 评估](validation/task/markerless_stage2_v1/s2q3_development_read_v1/decision.json)中，0.5 mm 导轨档有 2/32 个半切被检测头判成全断，另一个检查拦住了误放行。后来改用素面试片和新的光学判据，单独开展识别评估。

### 识别能否支持连续切割

[Phase 4.5 第三轮](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/ed5fbe8976839329e944c19ebe5532138c386633/validation/task/phase4_projected_qualification_v3/summary.json)覆盖 300 组机械条件、1,600 条轨迹。1,200 个半切全部拦截，400 个全断均识别，其中 395 个满足终点候选条件。剩下 5 个的测量区间未覆盖目标，系统保留未知判断。这一轮只检验识别能力。

[Phase 4.6 第十六版](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/ed5fbe8976839329e944c19ebe5532138c386633/docs/PHASE4_MARKERLESS_zh.md#调镜续切第十六版)随后把读图、进刀、闭剪和撤回串起来。下图是同一条 0.1 mm 导轨轨迹的四次原始近景。第二刀后相机受到扰动，内窥镜自主调整三次，画面偏移从 **66.2 → 34.9 → 4.5 → 0.0 像素**。重新确认切口后，机器人继续第三刀。

| 第一刀 · 3 行 | 第二刀 · 5 行 | 第三刀 · 7 行 | 第四刀 · 9 行 |
| :---: | :---: | :---: | :---: |
| ![第一刀切开前三行](docs/media/phase4_v16/cut-1.png) | ![第二刀后切口达到第五行](docs/media/phase4_v16/cut-2.png) | ![相机恢复后第三刀达到第七行](docs/media/phase4_v16/cut-3.png) | ![第四刀后九行完整切通](docs/media/phase4_v16/cut-4.png) |
| 6 / 18 条连接 | 10 / 18 条连接 | 14 / 18 条连接 | 18 / 18 条连接 |

四条开发轨迹均完成视觉判停、闭剪撤回和双钳释放。**16/16 次闭剪准确，136/136 次支撑检查通过**。共两条偏镜轨迹，均自主调镜后续切。四种机械初态曾用于此前开发，尚未进入独立泛化验收。

[实验方案](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/ed5fbe8976839329e944c19ebe5532138c386633/config/task/phase4_visual_resume_v16.json) · [控制器](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/ed5fbe8976839329e944c19ebe5532138c386633/scripts/task/run_phase4_visual_resume_v16.py) · [逐轨评分](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/ed5fbe8976839329e944c19ebe5532138c386633/validation/task/phase4_visual_resume_v16/resume/scores.json) · [结果汇总](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/ed5fbe8976839329e944c19ebe5532138c386633/validation/task/phase4_visual_resume_v16/resume/summary.json)

<details>
<summary>逐刀原图、独立核验与 200 ms 性能对照</summary>

图片来自 [第十六版采集记录](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/ed5fbe8976839329e944c19ebe5532138c386633/validation/task/phase4_visual_resume_v16/lock.json)中的 `probe_1_0`，仿真时刻依次为 19.55、24.75、30.25、35.45 秒。可用[原图浏览器](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/ed5fbe8976839329e944c19ebe5532138c386633/scripts/analysis/phase4_resume_gallery.py)核对对应的四张窄角图。先封存原图和动作，再独立复读并封存视觉预测，最后用材料结构和动作记录评分。

双视角处理耗时 70–182 ms，20/20 在 200 ms 内。计入采集与相机往返后耗时 244–472 ms，0/20 达标。持钳复核 91/136 达标，工作视角 50/144 达标。

</details>

### 大幅回松后发生了什么

第二刀后放松试片，机器人必须先恢复支撑。最初有两条轨迹切断了全部 18 条中央连接，但广角无法确认终点，剪刀停在复核位。调整相机曝光响应并利用末刀前的切口外缘重新标定测距后，我们先重读存档图像，再从头运行四条仿真。

| 实验 | 结果 | 如何解读 |
| --- | --- | --- |
| [原控制器的四条轨迹](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/ed5fbe8976839329e944c19ebe5532138c386633/validation/task/phase4_passive_resume_v1/dual/summary.json) | 2/4 全断，**0/4** 完成 | 两条早停，两条在终点复核时停机 |
| [97 组存档图像对照](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/ed5fbe8976839329e944c19ebe5532138c386633/validation/task/phase4_rim_transfer_v1/summary.json) | 全断且区间覆盖目标从 45/47 提高到 47/47 | 5 个残留、45 个较早切口均未误放行。这是离线读图 |
| [新标尺的四条轨迹](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/ed5fbe8976839329e944c19ebe5532138c386633/validation/task/phase4_rim_return_v1/dual/summary.json) | 2/4 全断，**2/4** 完成 | 1.5 mm 导轨与无导轨两条完成撤回和释放，另外两条仍在第五行停机 |

[两轮逐步对照](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/ed5fbe8976839329e944c19ebe5532138c386633/docs/PHASE4_RESEARCH_COMPARISON_zh.md#大幅回松后首次完成闭剪撤回和双钳释放)确认，新旧控制器在原停机前的 2,331 步与 266 份图像一致。改进发生在末刀复核。两条成功轨迹共用同一种初始材料状态，因此不能把 2/4 当作未知工况的成功率。

**当前研究集中在第三刀前。** 左右钳回松量不同时，试片形状会改变。即使两钳间距恢复，原来的刀位也可能误剪旧切口入口。10 次存档进刀到位时，左侧入口都被器械挡住。正在研究能否在刀具前移前测量两侧入口，并将支撑变化纳入下一刀规划。[入口可见性](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/ed5fbe8976839329e944c19ebe5532138c386633/docs/PHASE4_RESEARCH_COMPARISON_zh.md#进刀时旧切缘的实际可见性) · [第三刀回放](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/ed5fbe8976839329e944c19ebe5532138c386633/docs/PHASE4_RESEARCH_COMPARISON_zh.md#为停靠后重新进刀留出完整时长) · [Phase 4 研究日志](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/blob/ed5fbe8976839329e944c19ebe5532138c386633/docs/PHASE4_MARKERLESS_zh.md)

## 场景与复现

### 第一次使用

| 想做什么 | 从哪里开始 |
| --- | --- |
| 不安装仿真器，查看抓持和重抓 | 从 [v0.10.0](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/v0.10.0) 下载 `three-arm-replay.html`，用浏览器打开，切换钳口侧面和片边视角 |
| 查看四臂与独立腕关节 | 用 CoppeliaSim Edu 4.10 打开[已核验主场景](scenes/davinci_si_articulated_verified.ttt)。播放场景可以看机构，任务由脚本启动 |
| 查看内窥镜拾放 | [拾放场景](scenes/davinci_endoscope_task.ttt) · [控制流程](docs/DETAILS_zh.md#视觉闭环) |
| 配置 Python、Lua 和仿真器 | [安装与架构](docs/GETTING_STARTED.md) · [本机配置模板](project.example.toml) |
| 查阅近期研究代码与结果 | [开发分支](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/tree/phase4-markerless) · [研究路线图](docs/DEVELOPMENT_ROADMAP_zh.md) · [技术报告](docs/TECHNICAL_REPORT_V0_zh.md) |

### 不启动仿真器，复核 M7 的结果

在仓库根目录使用 Python 3.13 运行以下两条命令。第一条核对评分器依赖和回执，第二条重建 52 条历史记录的对照表。它们不需要原始图像，也不会执行新的切割。

```powershell
python -B scripts/project.py check-replay
python -B scripts/project.py report
```

[公开数据集](https://doi.org/10.5281/zenodo.25055325)覆盖有标记 M7 和 M5-v4/M6 的重放。无标记实验在 Git 中提供协议、代码、评分记录和选取的示例图。完整重算还需要对应的原始 RGB-D、模型及评分文件。

<details>
<summary>早期技术报告、回放范围与失败记录</summary>

**技术报告 v0：** [冻结基线、逐项证据与最短复现路径](docs/TECHNICAL_REPORT_V0_zh.md)。报告分别给出有标记任务完成率、策略接口的轨迹一致性，以及无标记检测未过门的原因。

**3.2 技术报告补遗：** [为什么首槽到达 9 mm 并撤回，却不算核实完成](docs/TECHNICAL_REPORT_PHASE32_ADDENDUM_zh.md)。附从 Git 内回执复核结果的命令。另见[七帧误差分解：为什么只有 `024_work` 超限](docs/PHASE32_LATE_ERROR_AUDIT_zh.md)。

**3.2 原始帧重放：** [七帧最小包的使用说明](docs/PHASE32_LATE_ERROR_REPLAY_zh.md)与[14 个 NPZ 的 SHA-256 清单](config/data/phase32_late_error_replay_v1.json)。[干净检出核验](validation/task/phase32_late_error_replay_check_v1.json)从这 14 个文件逐字节重现了七帧分量表。这是本地包，尚无公开下载地址，不属于旧 Zenodo v1。

**3.1 主动调镜（仅有标记）：** [旧失败证据与研究草案](docs/PHASE31_MARKED_VIEW_DRAFT_zh.md)。V1 两步提议器的[离线预检](validation/task/phase31_v1_optical_screen/decision.json)为 `V1_NOT_QUALIFIED`：七个登记输入均未产生过门提议，未启动现场轨迹。 [为何不启动 V2/V3](docs/TECHNICAL_REPORT_V0_zh.md#phase31-offline-closeout)。

**3.2 大幅松弛：** [旧回合](docs/PHASE32_RELAX_EVIDENCE_zh.md)与[离线指令筛查](validation/task/phase32_third_pull_screen_v1/decision.json)均保留。[新开发批](docs/PHASE32_TRACTION_DEV_V1_zh.md)首槽实际执行了较小的第三次牵拉，读到 `TARGET(9)` 并闭钳撤回，但后段工作视角误差超过冻结上限，未获核实完成。汇总器报错后封停为 `INCOMPLETE`；余五槽未启动。

</details>

<details>
<summary>复现实验、原始数据与离线回归</summary>

**看场景。** 用 CoppeliaSim Edu 4.10 打开[已核验的主场景](scenes/davinci_si_articulated_verified.ttt)并播放，无需 Python。此操作预览机械臂与场景，不会重现上表的实验。

**查结论。** Git 内的协议、判定 JSON 和核验报告足以查阅注册工况、分母和失败原因。重新计算逐帧光学判定则需要对应版本的原始 RGB-D、评分侧文件及所需模型；哈希清单不是这些数据的副本。参见 [M7 回放文件清单](validation/task/m7_marked_hinge_v1/replay_files.json) 和 [Q1–Q3 归档索引](validation/task/markerless_stage2_v1/markerless_q1_q3_archive_v1.json)。不要在原有输出目录上重跑，也不要把噪声重采样计作新机械回合。

**第 2 阶段统一入口（离线）。** `.\.venv\Scripts\python.exe -B scripts/bench.py report` 从 Git 中 52 份经 SHA-256 绑定的封存回执重新汇总 M7 表，不读取原始图像。`score --block 11` 则用冻结评分器从该区块的原始帧和独立边表重算四种策略，保留失败。这两个命令都不启动仿真器。[命令、外部路径映射与 Zenodo 重放包说明](docs/MARKED_BENCH_V1.md)。

**全固定策略接口 v1（已封停）。** 13 个登记区块中只启动了标称区块。现场闭环完成 9 mm 后，比较器报错，批次按规则封停为 `INCOMPLETE`。事后核验确认标称轨迹和评分回执与冻结记录一致；其余 12 个扰动区块未运行，不据此判定全固定接口通过。[批次判定](validation/task/marked_fixed_identity_v1/decision.json) · [标称轨迹核验](validation/task/marked_fixed_identity_v1/nominal_offline_audit.json)

**全固定策略接口 v2（独立工程确认）。** 不改策略、评分器或停机门槛，按原顺序新运行 13 条全固定轨迹。13/13 的记录轨迹和独立评分回执均与冻结基线一致；这不是 13 次任务成功。标称及三条视角偏置在 9 mm 完成（4/13）；六条遮挡和三条大幅松弛在 5 mm 闭钳拒绝（9/13）。[v2 判定](validation/task/marked_fixed_identity_v2/decision.json) · [证据清单](validation/task/marked_fixed_identity_v2/evidence_manifest.json)。这不改变历史 M7 的四策略对照结果。

**跑离线回归。** 已配置的 Windows 环境使用 Python 3.13；精确依赖见 [requirements-lock.txt](requirements-lock.txt)。Lua 相关测试需要 Lua 5.4：本机可用 CoppeliaSim 的 `lua.dll`，否则用 `LUA_LIBRARY` 指向任一 Lua 5.4 动态库。以下 PowerShell 命令使用新文件名，避免覆盖封存报告；离线回归不等于重新运行 M7。缺少原始数据包或外部构建产物的测试会注明原因并跳过，不计为通过；加 `--require-data` 则缺少数据包文件即失败，加 `--require-external` 则缺少外部构建产物即失败。[GitHub Actions](.github/workflows/offline-suite.yml) 在每次推送时运行同一套件。

```powershell
$id = [guid]::NewGuid().ToString('N')
.\.venv\Scripts\python.exe -B scripts/tests/run_offline_suite.py --out "validation/safety/regressions_$id.json"
```

**取离线回归数据。** 从 [data-offline-regression-v1](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/data-offline-regression-v1) 下载 `offline-regression-v1.zip`（53 个文件，SHA-256 `5e2fa2ee…e055`），在仓库根目录解压，先校验再运行：

```powershell
.\.venv\Scripts\python.exe scripts/data/verify_raw_bundle.py --manifest config/data/raw_data_manifest_v1.json --bundle offline-regression --require-complete
.\.venv\Scripts\python.exe -B scripts/tests/run_offline_suite.py --require-data --out "validation/safety/regressions_$id.json"
```

早期数据清单所列的 9,609 个 Git 外原始文件的逐文件哈希见 [raw_data_manifest_v1.json](config/data/raw_data_manifest_v1.json)；有标记 M7 和 M5-v4/M6 的重放包已作为 [Zenodo 数据集 v1（DOI: 10.5281/zenodo.25055325）](https://doi.org/10.5281/zenodo.25055325) 公开发布，作者 Krist Abra，数据许可 CC BY 4.0；不含无标记模型或模拟器日志。另有 4 项测试读取冻结路径 `F:/davinci_m5_learn` 下的外部构建产物，不在数据包内，其他机器上仍会跳过。

**公开下载实测：** 匿名下载 M7 包后，整包 SHA-256 和 1,694 个成员的哈希全部匹配。在干净的 `ba90bf1` 检出中只恢复第 11 区块的 146 个文件，重评分得到全固定、仅牵拉完成，仅调镜、联合策略未完成，与四份封存回执一致。[公开重放核验记录](validation/task/marked_bench_zenodo_public_replay_v1.json)。这不是重新运行全部 52 条轨迹，也未测试 M5-v4/M6 包的公开下载。

[工程与场景搭建笔记](docs/DETAILS_zh.md) · [M5 光学终点演进](docs/M5_ENDPOINT.md) · [RGB-D 切缝分割实验](docs/VISIBLE_SLIT_TRAINING_zh.md)

</details>

## 数据来源与署名

- **解剖模型**：BodyParts3D, © The Database Center for Life Science, licensed under **CC Attribution 4.0 International**（[许可声明](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html) · [官方下载](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html)）。从官方 `isa_BP3D_4.0_obj_99.zip` 筛选器官与体表模型，完成单位换算、体位调整及分腿姿态处理。
- **器械网格**：[`jhu-dvrk/dvrk_model`](https://github.com/jhu-dvrk/dvrk_model)（MIT License，副本见 [`models/meshes/instrument/dvrk/LICENSE`](models/meshes/instrument/dvrk/LICENSE)）。
- **套管模型**：[`jhu-dvrk/dvrk-cannulas`](https://github.com/jhu-dvrk/dvrk-cannulas)（MIT License，副本见 [`models/meshes/cannula/dvrk/LICENSE`](models/meshes/cannula/dvrk/LICENSE)）。
- **器械关节限位数值**：[`jhu-dvrk/sawIntuitiveResearchKit`](https://github.com/jhu-dvrk/sawIntuitiveResearchKit)（cisst License，仅引用数值参数，未复制源码）。
- **机器人本体 CAD 与原始持针钳**：项目作者提供，与本仓库代码一起以 MIT License 发布（见 [LICENSE](LICENSE)）。
- **许可范围**：上述第三方资产保留各自原许可；仓库其余代码与资产以 MIT License 发布。
