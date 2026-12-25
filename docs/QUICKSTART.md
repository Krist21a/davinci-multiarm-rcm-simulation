# 三分钟离线体验

需要 Python 3.11 或更高版本、带资源的完整源码目录和一个新虚拟环境。首次安装需要从包索引取得依赖。装好后演示、录制、评分和测试都能在本机离线运行，无需模拟器、GPU 或科研数据盘。

## 1 · 在仓库根目录安装

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

Windows 中文路径建议使用 Python 3.13。若 Python 3.12 在启动时报告 `.pth` 文件的 GBK 解码错误，请在纯 ASCII 路径重新检出并创建新的虚拟环境，或用 Python 3.13 新建环境。普通 wheel 安装也可配合下文的 `DAVINCI_RCM_ROOT` 使用。

**Linux / macOS**

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
```

核心运行可只装 `python -m pip install -e .`。`dev` 包含 Lupa，供 Lua 5.4 离线测试使用。如果无法激活 PowerShell 环境，把下文的 `python` 和 `davinci` 分别换成 `.\.venv\Scripts\python.exe` 和 `.\.venv\Scripts\davinci.exe`。

## 2 · 跑一遍自主切割

```sh
davinci doctor
davinci demo
davinci demo --all-scenarios
davinci bench report
```

| 在输出中找 | 如何解读 |
| --- | --- |
| `4 arms, 48 encoders` | 核心依赖和主要资源可读。未连接 CoppeliaSim |
| `nominal: DONE`、`9.0/9.0 mm` | 合成标记试片的控制与独立核实闭环通过 |
| `relax_large: FAILED` | 大幅松弛耗尽 4 轮牵拉预算，在 3 mm 停止。全场景命令预期保留这次失败 |
| `52 sealed receipts` | 从冻结回执重算 M7 汇总。离线演示不进入此表 |

## 3 · 不开窗口录一集

```sh
davinci teleop --offline --smoke --record recordings
davinci replay recordings/ep_0000 --contact-sheet recordings/frames.png
```

首次使用空目录会得到 `ep_0000`。再次录制请用命令打印的新目录，拼图也请使用新文件名。看到 29 帧和 1 次否决是预期结果，固定按键序列故意在建立双侧支撑前操作剪刀。这是采集链路自检，任务没有成功。

接下来可跑 [五个独立示例](../examples/README.md)（含端到端模仿学习 `davinci learn pipeline`），或执行 `python -B -m unittest discover -s tests -v`。缺少独立原生 Lua 库时，对应测试明确跳过。`lupa.lua54` 仍可执行实际试片和双面接触 Lua。

## 4 · 可选的交互式工作台

打开离线浅色医疗极简本地 Web 工作台可用 `davinci teleop --offline --record recordings` 或 `.\StartTeleop.cmd --offline --record recordings`。工作台默认仅绑定 `127.0.0.1` 并自动打开浏览器（无需 Tk；可用 `--no-browser` 关闭弹窗、`--ui-port` 指定端口，或加 `--ui tk` 使用 Tk 窗口）。启动后默认暂停，空格运行，F9 开关录制，暂停后 F5 结束本集并重置，`?` / `F1` 查看快捷键抽屉。[完整键位与数据格式](TELEOP_AND_DATA.md)

**接入独占 CoppeliaSim** 需要另行安装模拟器。历史场景基于 CoppeliaSim Edu 4.10。将 `COPPELIASIM_ROOT` 设为包含 `coppeliaSim.exe` 的目录，或直接用 `--exe` 指定程序。

```powershell
python -m pip install -e ".[sim]"
davinci teleop --exe "$env:COPPELIASIM_ROOT\coppeliaSim.exe" --port 25670 --record recordings
```

- 也可使用 `.\StartTeleop.cmd --port 25670 --record recordings`。启动器切到仓库根目录，转交全部参数和退出码。程序查找顺序为 `--exe`、`COPPELIASIM_ROOT`、`COPPELIASIM_HOME`、`PATH`。
- 默认 RPC 端口 25670 和 WebSocket 端口 25690 都应空闲。换端口时后一端口随之前移或后移 20。检测到端口占用就停止，勿关闭其他项目的实例。
- [会话管理器](../davinci_rcm/teleop/session.py)为子进程单独设置 `APPDATA`、设置目录后缀和临时场景。请确保临时目录路径只含 ASCII 字符。退出只回收本次启动的实例。直接使用 `MultiArmCutEnv(backend="coppeliasim")` 时需另备独占、已停止的 RPC 实例，默认连接 `localhost:23000`。
- 命令 `davinci demo --backend coppeliasim` 也启用独占启动器。其透视估计器仍属实验功能，未核实的视觉完成保留 `unverified_live_optics`。离线验收未验证真实 RPC、夹钳单叶与总开度、活动铰链路径或交接可达性。

## 资源找不到时

先确认 `python -c "import davinci_rcm as d; print(d.__file__)"` 指向预期检出。wheel 只分发包代码和事务 Lua。单独安装 wheel 后，将 `DAVINCI_RCM_ROOT` 指向同版本仓库根目录，包含 `config/`、`models/`、`scenes/`、`src/` 和 `validation/`。不要把它指向包目录或另一版归档。

任务对象为非解剖 PBD 试片。模型应变不代表实测组织力。M3 解剖定位仍受阻，无临床安全宣称。
