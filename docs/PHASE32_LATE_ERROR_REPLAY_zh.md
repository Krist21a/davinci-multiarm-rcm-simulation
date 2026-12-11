# 3.2 七帧最小重放包（v1）

这个独立数据包只回答一个复现问题：能否从首个开发槽的原始图像和独立评分文件，重建已封存的七帧误差分解？数据来自非解剖仿真试片，作者 **Krist Abra**。不是新实验，不含完整轨迹，不能重评分整槽或估计策略完成率。它**不在**原 Zenodo v1 记录中；不要把该记录的 DOI 用作本包的下载地址。

ZIP 中恰有 14 个 NPZ，均保留仓库相对路径。`021`、`022`、`023`、`024`、`027`、`028`、`029` 各有一个工作曝光和一个同名的 `scoring/` 文件。前者用于重建光学估计，后者提供冻结评分器所需的独立几何，不能用作控制输入。运行 JSON、光学代码、阈值和参考结果已在 Git 中，不在 ZIP 中重复分发。目录中的其他三个交付文件是 ZIP 校验值、逐文件清单和本说明。

本次归档为 **26,928,896 字节**，SHA-256 为 `3d7313641f62a9c07186de9089fdaf6a9f65236246dc10b8d6b6ccccd9651f14`。现阶段为本地待发布材料，未申请 DOI；如后续单独发布，建议沿用数据署名 Krist Abra 与 CC BY 4.0，代码和第三方资产不在包内。

## 从干净检出重放

需要 [研究代码 `cca1af1`](https://github.com/Krist21a/davinci-multiarm-rcm-simulation/tree/cca1af1703b007d9bef0adf2bd145a017c1053d8)、Python 3.13.5 和该提交 `requirements-lock.txt` 指定的依赖。不需要 CoppeliaSim、Lua、外部模型或旧 Zenodo 包。下例在 Windows PowerShell 中运行；先把 `$data` 设为存放这四个交付文件的目录。

```powershell
git clone --branch system-p0-baseline https://github.com/Krist21a/davinci-multiarm-rcm-simulation.git phase32-clean
if ($LASTEXITCODE -ne 0) { throw 'A fresh clone is required' }
Set-Location phase32-clean
git checkout --detach cca1af1703b007d9bef0adf2bd145a017c1053d8
if ($LASTEXITCODE -ne 0) { throw 'Checkout failed' }
```

使用已安装这些依赖的解释器，或用 Python 3.13.5 创建 `.venv` 并运行 `.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt`。只在**未恢复过数据**的检出中解包，不要覆盖研究工作区。校验值代表此次封装的确切字节；重新压缩的 ZIP 可能不同，即使每个 NPZ 都相同。

```powershell
$py = '.\.venv\Scripts\python.exe'  # or the absolute path of the prepared interpreter
$zip = Join-Path $data 'phase32-late-error-replay-v1.zip'
$manifest = Join-Path $data 'phase32_late_error_replay_v1.json'
if ((Get-FileHash $manifest).Hash -ne '59ae553d454efe0fbecd049dce532597d1ff0d096663c772719b4d048c2f54a0') {
    throw 'Wrong member manifest'
}
$checksum = ((Get-Content -Raw "$zip.sha256").Trim() -split '\s+')[0]
if ($checksum -ne '3d7313641f62a9c07186de9089fdaf6a9f65236246dc10b8d6b6ccccd9651f14' -or
    (Get-FileHash $zip).Hash -ne $checksum) { throw 'Wrong ZIP checksum' }
$entries = (Get-Content -Raw $manifest | ConvertFrom-Json).files.PSObject.Properties.Name
Add-Type -AssemblyName System.IO.Compression.FileSystem
$z = [System.IO.Compression.ZipFile]::OpenRead($zip)
try {
    $names = @($z.Entries | ForEach-Object { $_.FullName })
    if ($names.Count -ne 14 -or (Compare-Object $entries $names -CaseSensitive)) { throw 'Wrong ZIP members' }
} finally { $z.Dispose() }
if (@($entries | Where-Object { Test-Path -LiteralPath $_ }).Count) { throw 'Destination already populated' }
Expand-Archive -LiteralPath $zip -DestinationPath . -ErrorAction Stop
& $py -B scripts/data/verify_raw_bundle.py --manifest $manifest --bundle phase32-late-error-replay --require-complete
if ($LASTEXITCODE -ne 0) { throw 'Member verification failed' }

$out = Join-Path $env:TEMP ("phase32-late-replay-" + [guid]::NewGuid() + ".json")
& $py -B -I scripts/analysis/phase32_late_error_audit.py --out $out
if ($LASTEXITCODE -ne 0) { throw 'Replay failed' }
$ref = 'validation/task/phase32_late_error_audit_v1.json'
(Get-FileHash $out).Hash -eq (Get-FileHash $ref).Hash
```

在核验使用的环境中，最后一行应为 `True`，参考 JSON 的 SHA-256 是 `5fa20f73e85071abd10e8e19aefa35c3d5436ed3b86e074cfb3beb46164e6e08`。比较的是**完整输出**，不是只看 `024_work` 是否超过 0.070 mm。原分析器还会校验帧和评分文件的 SHA-256、时刻、关节读数、光学估计，以及每帧分量和与冻结评分的一致性。
