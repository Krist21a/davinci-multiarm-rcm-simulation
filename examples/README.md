# davinci-rcm 命令预览

完成可编辑安装后，可在已激活的虚拟环境中查看命令说明。

```powershell
davinci --version
davinci --help
davinci teleop --help
davinci demo --help
davinci bench report
davinci replay --help
davinci doctor
```

运行 `davinci bench report` 可只读核验 M7 历史回执。`davinci doctor` 检查本地环境与资源。两者都不会启动或连接仿真器。`demo` 仍为占位命令，直接执行返回 1。

在仓库根目录运行合成标记试片的离线闭环，示例使用交接后松弛场景。

```powershell
python -B -c "from davinci_rcm.episode import run_episode; print(run_episode('handover_tension'))"
```

[离线闭环与证据边界](../docs/V1_EPISODE.md) · [项目上手指南](../docs/GETTING_STARTED.md)

## 遥操作与回放

在全新的输出目录运行以下命令可生成可复查的合成数据。第一步使用固定键盘序列，无需打开图形窗口。

```powershell
davinci teleop --offline --smoke --record recordings
davinci replay recordings/ep_0000 --contact-sheet frames.png --export-jsonl index.jsonl
```

去掉 `--smoke` 可进入 Tk 练习台。真实场景启动、训练加载器、动作单位与可选 HDF5 导出见[遥操作数据说明](../docs/V1_TELEOP.md)。
