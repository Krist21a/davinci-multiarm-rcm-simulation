# 上手与复现 · Setup and reproduction

[中文首页](../README.md) · [English overview](../README.en.md) · [Release checklist](RELEASE_0_10_0.md)

在含有 `scripts/project.py` 的源码根目录运行 PowerShell。以下示例使用 Windows x64、Python 3.13，参考版本为 3.13.5。若系统里有多个 Python，先用 `python --version` 检查，或将命令中的 `python` 换为解释器的完整路径。

Run PowerShell at the source root. Use Windows x64 and Python 3.13, preferably 3.13.5. Sections 1–5 cover offline work and configuration. The separate [three-arm demo](BILATERAL_DEMO_V2_zh.md) opens its own CoppeliaSim instances unless you pass `--verify-only`.

## 1. 只看记录 · Git-only checks

```powershell
python -B scripts/project.py check-replay
python -B scripts/project.py list
python -B scripts/project.py report
```

检查源码、协议和封存回执无需虚拟环境、模拟器、模型权重或原始图像。预期 195 项源码与配置哈希绑定、52 份回执。遇到 SHA-256 不匹配先核对版本和本机修改，别重写清单。

The preflight checks the source and configuration pins used by the M7 scorer and rebuilds the receipt report. `raw_arrays_checked: false` is expected. `list` identifies the 13 blocks. `report` recomputes the comparison from receipts. If a hash differs, check the revision and local edits before downloading data.

## 2. 安装与回归 · Setup and tests

```powershell
python -B scripts/project.py setup
if ($LASTEXITCODE) { throw 'Environment verification failed' }
$py = '.\.venv\Scripts\python.exe'
& $py -B scripts/project.py test
```

`setup` 在新目录中优先使用 uv，缺少 uv 时改用 Python 自带的 venv 和 pip。它只检查已有的 `.venv`，不会直接升级或重装。训练环境仍单独使用 [requirements-learn.txt](../requirements-learn.txt)。

Setup creates `.venv` with [the offline lock file](../requirements-lock.txt), preferring uv and falling back to venv and pip. An existing environment is verified without modification. If installation was interrupted, install the pinned file into the intended environment with `uv pip install --python .\.venv\Scripts\python.exe -r requirements-lock.txt` or use that environment's pip. Each test run writes a unique JSON report and coverage file under the system temporary directory unless you provide a fresh `--out` path.

Lua tests use the CoppeliaSim Lua 5.4 DLL or a compatible library selected by `LUA_LIBRARY`. The suite executes offline tests, including Lua with simulated API stubs. Missing optional data and external artifacts are reported as skips. Check `skipped`, `failures` and `errors` as well as `success`.

| 模式 / Mode | Command after `python -B scripts/project.py` | 依赖 / Needs |
| --- | --- | --- |
| 一般回归 / Default | `test` | Python packages and Lua 5.4 |
| 数据回归 / Data required | `test --require-data` | Also restore the [53-file regression bundle](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/releases/tag/data-offline-regression-v1) |
| 完整本机 / Strict | `test --require-data --require-external` | Also provide [frozen external artifacts](MARKED_BENCH_V1.md#external-artifacts-on-windows) |

完整回归依赖的外部模型与 DLL 不属于公开图像包。回归、M7 重评分和重新采集仿真轨迹是三个不同操作。

<a id="replay"></a>

## 3. 从图像重算 · Rescore a block

从 [Zenodo v1](https://zenodo.org/records/25055325) 下载 `m7-marked-replay-public-v1.zip`，保留 ZIP 文件。下面按第 11 组恢复相应的 146 个文件，约 420 MB。下载 ZIP 本身约 4.78 GB。已有同名文件若哈希一致会复用，内容不同则停止。

Download the M7 ZIP from Zenodo v1. Use a fresh checkout. The restore command verifies the complete archive SHA-256 and the selected files against the pinned manifest. It writes only missing files for the requested block and refuses to overwrite mismatched local evidence. The archive is read locally. No F drive or simulator is required.

```powershell
$py = '.\.venv\Scripts\python.exe'
$zip = Read-Host 'Full path to m7-marked-replay-public-v1.zip'
& $py -B scripts/project.py restore --block 11 --archive $zip
if ($LASTEXITCODE) { throw 'Restore failed' }
& $py -B scripts/project.py score --block 11
if ($LASTEXITCODE) { throw 'Score mismatch or missing input' }
```

Expected JSON includes `matched_all_four_receipts: true`. For block 11, `fixed` and `pull` complete while `view` and `both` fail. An exit code of zero means the results agree with the archive. It does not require every task to succeed. The frozen scorer prints diagnostics on stderr. Do not use optimized Python (`-O`).

## 4. 本机设置 · Workstation settings

复制 [配置模板](../project.example.toml) 到仓库根目录的 `project.local.toml`，仅填写需要的绝对路径。该文件已被 Git 忽略。已有本机配置请保留。

```powershell
if (-not (Test-Path -LiteralPath project.local.toml)) {
    Copy-Item -LiteralPath project.example.toml -Destination project.local.toml
}
```

| Local key | Environment override | Scope |
| --- | --- | --- |
| `simulator_appdata` | `DAVINCI_SIM_APPDATA` | Sets `APPDATA` for the `sim-python` or live `demo` child process tree only |
| `lua_library` | `LUA_LIBRARY` | Offline Lua tests |
| `external_root` | `DAVINCI_M5_LEARN` | `test` and `check-external` |

Environment overrides take priority over local values. For an alternate external copy use `check-external --external-root PATH` before testing. The existing Windows wrapper may temporarily map an unused F drive for frozen consumers. See the [mapping rules](MARKED_BENCH_V1.md#external-artifacts-on-windows). If you already use the original frozen mount, leave the optional key unset.

The following probe prints the effective profile without starting a simulator. `sim-python` uses the calling interpreter, so a separately approved learning script may use its own environment. Directly running an old script bypasses this profile. The wrapper changes the child environment only. It does not authorize a new experiment.

```powershell
& .\.venv\Scripts\python.exe -B scripts/project.py sim-python -- -c "import os; print(os.environ.get('APPDATA'))"
```

## 5. 代码分层 · Repository map

```mermaid
flowchart LR
  A["PSM1 / PSM3 · 牵拉"] --> S["非解剖 PBD 试件"]
  B["PSM2 · 切割"] --> S
  S --> C["ECM · RGB-D 观测"]
  C --> V["工作定位 / 闭钳复核"]
  V --> F["任务状态机与动作约束"]
  F --> A
  F --> B
  F --> C
  S -.-> D["独立结构记录"]
  V -.-> E["视觉判定记录"]
  D --> R["离线评分器"]
  E --> R
```

这张图只显示控制与评分的主要数据流。机械监视器还可以独立否决动作。结构边表用于核实终点，不能替代视觉判定。

```mermaid
flowchart TD
  P["scripts/project.py"] --> G["check-replay / report"]
  G --> T["协议与 52 份封存回执"]
  P --> X["restore · 恢复单个区块"]
  X --> Z["score · 从图像和边表重算"]
  Z --> M["逐条核对评分回执"]
  P --> U["test · 离线回归"]
  U --> J["新建 JSON 报告"]
```

| Layer | Paths and responsibilities |
| --- | --- |
| Public commands | [project.py](../scripts/project.py) for setup, configuration, recovery and tests. [bench.py](../scripts/bench.py) retains the original CLI. |
| Simulation | [scenes](../scenes), [Lua controllers](../src), [geometry](../models), [scene builders](../scripts/build) |
| Perception and tasks | [Optics](../scripts/vision), [learning studies](../scripts/learn), [controllers and experiments](../scripts/task) |
| Verification | [M7 reader](../scripts/analysis/marked_bench_replay.py), [data tools](../scripts/data), [tests](../scripts/tests) |
| Historical evidence | [Protocols](../config), [receipts and decisions](../validation), [research reports](../docs) |

Older study versions remain at their original paths because import locations and SHA-256 pins are part of their evidence. Add new experiments alongside the archives. Never rerun a collector in a sealed output directory.

## 独立仿真演示 · Bilateral grasp

完整演示请从 [Phase 2.15](BILATERAL_DEMO_V2_zh.md) 开始。以下命令在独立仿真器中运行正常牵拉和滑移重抓两组，生成带侧面近景的离线回放。最后一条命令从原始记录重新核验，不启动模拟器。

Run the nominal and recovery cases in separate instances. Open `replay.html` in the new folder to inspect both jaws. The final command checks the full evidence and viewer offline. Use `milestone` in both commands for the eight-case repeat.

```powershell
$dir = Join-Path $env:TEMP ('three-arm-' + [guid]::NewGuid().ToString('N'))
& .\.venv\Scripts\python.exe -B scripts/project.py demo --profile recovery --out $dir
if ($LASTEXITCODE) { throw 'Inspect the trial evidence' }
& .\.venv\Scripts\python.exe -B scripts/project.py demo --profile recovery --out $dir --verify-only
if ($LASTEXITCODE) { throw 'Inspect the replay and raw files' }
```

### 图像闭环与独立工况 · Vision and new settings

查看[有标记视觉批次](PHASE2_VISUAL_zh.md)的原图恢复、逐帧重算和实时运行命令。双钳另有[独立预载与滑移记录](BILATERAL_HOLDOUT_V1_zh.md)，其中 J 两组未通过。该机械试验保留了 0.160 mm 跟随门槛。

The [marked camera trials](PHASE2_VISUAL_zh.md) use the printed hinge benchmark. The [separate mechanical trials](BILATERAL_HOLDOUT_V1_zh.md) use the unmarked sheet and opposed jaw contacts. Both J trials stopped at preload. Check the two sets of results separately.

### 分项检查 · Component studies

[双钳抓持与牵拉](BILATERAL_GRIP_V1_zh.md)展示两把钳如何夹紧测试片、带动片边并松开。该入口单独启动 CoppeliaSim，输出钳口侧视图和逐步接触记录。

The [bilateral grasp demo](BILATERAL_GRIP_V1_zh.md) runs in a separate CoppeliaSim instance. It uses opposing jaw meshes and a compressible contact layer on the uncut sheet. Archived tasks retain their original grasp model.

继续运行 [Phase 2.2 三臂剪切](BILATERAL_CUT_V1_zh.md)可查看双钳牵拉、四次剪切、剪刀退回和双钳释放。该页附有独立的离线复核命令。

The [three-arm cutting demo](BILATERAL_CUT_V1_zh.md) uses simulation coordinates to plan four strokes under bilateral traction. It includes an offline check of contact, seam damage and release.

[Phase 2.3 双臂应变反馈](BILATERAL_TENSION_V1_zh.md)对比固定牵拉和剪刀退回后的动态牵拉，提供两组运行命令、逐步数据和离线复核方法。

The [strain feedback comparison](BILATERAL_TENSION_V1_zh.md) contrasts fixed retraction with paired adjustments between cutting strokes. The report includes a reproducible two-run protocol and a per-step CSV.

[Phase 2.4 滑移、脱落与重抓](BILATERAL_REGRASP_V1_zh.md)演示如何识别仍有接触的滑移、重新夹紧测试片并验证牵拉。另有一组在剪刀张开时触发脱落，检查系统能否停止。

The [regrasp trials](BILATERAL_REGRASP_V1_zh.md) cover a nominal run, two single-arm disturbances at the entrance and a separate stop check with open blades.

[Phase 2.5 抓持鲁棒性](BILATERAL_ROBUSTNESS_V1_zh.md)比较 12 组夹持与扰动工况，区分初次抓持失败、实际重抓表现和全程剪切结果。

The [robustness screen](BILATERAL_ROBUSTNESS_V1_zh.md) varies entry depth, contact thickness, friction, slip direction and loss timing. The report distinguishes initial grip, recovery after each applied disturbance and completion across all twelve cases.

[Phase 2.6 自适应抓持](BILATERAL_ADAPTIVE_V1_zh.md)用实测咬入深度和小幅试牵拉校正夹持，并分别复核重抓、剪切目标偏移和全程释放。

The [adaptive grip study](BILATERAL_ADAPTIVE_V1_zh.md) checks measured bite depth and material motion before cutting. It reports regrasp, target drift and completion separately.

[Phase 2.7 组合扰动](BILATERAL_COMBINED_V1_zh.md)固定上一版策略，交叉验证厚度、摩擦、进钳深度和滑移方向，并区分报警类别、重抓恢复与全程释放。

The [combined disturbance study](BILATERAL_COMBINED_V1_zh.md) tests the fixed adaptive policy on 16 new combinations. It reports the four historical controls separately.

[Phase 2.8 多点重抓](BILATERAL_MULTIPOINT_V1_zh.md)在相同组合上复核重抓落点、复合报警和剪切前定位，并逐帧统计两把钳的深处受压点。

The [multipoint regrasp study](BILATERAL_MULTIPOINT_V1_zh.md) repeats the same combinations with geometry-guided re-entry and a pre-advance target check. It tracks deep contacts on both jaws through the final hold.

[Phase 2.9 双钳持续抓持](BILATERAL_CONTINUOUS_V1_zh.md)分别核查扰动前与重抓后的深处受压点，记录两次第四剪停机，并单列未参与选参的工况。

The [continuous grasp study](BILATERAL_CONTINUOUS_V1_zh.md) separates initial support from sustained contact after regrasp. It includes the two fourth-cut stops, held-out trials and a matched unloading experiment.

[Phase 2.10 初始落点与双钳抓持](BILATERAL_INITIAL_V1_zh.md)从闭钳开始复核双面受压、预载跟随和滑移后的重新抓持，并分别报告第四剪定位、停机和释放。

The [initial grasp study](BILATERAL_INITIAL_V1_zh.md) checks opposed contacts from closure through preload and again after regrasp. It separates fourth-cut targeting, stops and release from support quality.

[Phase 2.11 牵拉前主动纠偏](BILATERAL_RESEAT_V1_zh.md)检查双钳闭合时的深处受压点，在原有预算内松钳重定位，并复核第四剪的目标回移和实测尖端误差。

The [preload correction study](BILATERAL_RESEAT_V1_zh.md) checks both graspers before traction, tests one open-jaw reposition within the original budget and audits fourth-cut target motion and measured tip error.

[Phase 2.12 双钳夹持余量与第四剪定位](BILATERAL_RESERVE_V1_zh.md)分别验证提前重抓、放慢减载及两者合用的效果。提前重抓增加了双面压缩余量，三种候选策略均未通过全部四组定位和释放检查。

The [compression and fourth-cut study](BILATERAL_RESERVE_V1_zh.md) tests early repositioning and slower unloading separately and together. Repositioning increased compression at two deep contacts. No candidate met all four development cases.

[Phase 2.13 试拉与支撑位置](BILATERAL_TRANSFER_V1_zh.md)对 8 种不同准备条件分别检查初始闭合、128 步预载和释放。[Phase 2.14 动态牵拉](BILATERAL_MOTION_V1_zh.md)保留第一轮的第四剪停机，第二轮复核推进方向和尖端误差。

The [transfer study](BILATERAL_TRANSFER_V1_zh.md) checks eight preload conditions. The [motion study](BILATERAL_MOTION_V1_zh.md) retains the fourth-cut refusal and reports the subsequent paired trials.
