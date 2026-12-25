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

运行 `davinci bench report` 可只读核验 M7 历史回执。`davinci doctor` 检查本地环境与资源。两者都不会启动或连接仿真器。`teleop`、`demo`、`replay` 仍为占位命令，直接执行返回 1。

在仓库根目录运行合成标记试片的离线闭环，示例使用交接后松弛场景。

```powershell
python -B -c "from davinci_rcm.episode import run_episode; print(run_episode('handover_tension'))"
```

[离线闭环与证据边界](../docs/V1_EPISODE.md) · [项目上手指南](../docs/GETTING_STARTED.md)
