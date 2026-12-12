# 上手与复现 · Setup and reproduction

[中文首页](../README.md) · [English overview](../README.en.md) · [Release checklist](RELEASE_0_9_0.md)

在含有 `scripts/project.py` 的源码根目录运行 PowerShell。以下示例使用 Windows x64、Python 3.13，参考版本为 3.13.5。若系统里有多个 Python，先用 `python --version` 检查，或将命令中的 `python` 换为解释器的完整路径。

Run PowerShell at the source root. Use Windows x64 and Python 3.13, preferably 3.13.5. The commands below do not start CoppeliaSim. Only an explicit `sim-python` command can run a simulator script through this launcher.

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
| `simulator_appdata` | `DAVINCI_SIM_APPDATA` | Sets `APPDATA` for the `sim-python` child process tree only |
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
