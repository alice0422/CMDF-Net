# 打包权重供网盘 / GitHub Release 上传（不写入 git）
# 用法（PowerShell）：
#   cd E:\CMDF-Net
#   .\scripts\pack_release_assets.ps1

$ErrorActionPreference = "Stop"

$CheckpointRoot = "D:\CMDF-Net_release\CMDF-Net\checkpoints"
$OutRoot = "E:\CMDF-Net_release_assets"

if (-not (Test-Path $CheckpointRoot)) {
    Write-Error "找不到权重目录: $CheckpointRoot"
}

New-Item -ItemType Directory -Force -Path $OutRoot | Out-Null

# A) 仅主方法
$finalSrc = Join-Path $CheckpointRoot "cmdf\cmdf_final\best_model.pth"
if (-not (Test-Path $finalSrc)) {
    Write-Error "找不到主权重: $finalSrc"
}
$packFinal = Join-Path $OutRoot "pack_final\checkpoints\cmdf\cmdf_final"
New-Item -ItemType Directory -Force -Path $packFinal | Out-Null
Copy-Item $finalSrc (Join-Path $packFinal "best_model.pth") -Force
$finalZip = Join-Path $OutRoot "cmdf_final_only.zip"
if (Test-Path $finalZip) { Remove-Item $finalZip -Force }
Compress-Archive -Path (Join-Path $OutRoot "pack_final\checkpoints") -DestinationPath $finalZip -Force
Write-Host "已生成: $finalZip"

# B) 完整权重包
$packFull = Join-Path $OutRoot "pack_full\checkpoints"
New-Item -ItemType Directory -Force -Path $packFull | Out-Null
robocopy $CheckpointRoot $packFull /E /NFL /NDL /NJH /NJS /nc /ns /np | Out-Null
$fullZip = Join-Path $OutRoot "cmdf_checkpoints_full.zip"
if (Test-Path $fullZip) { Remove-Item $fullZip -Force }
Write-Host "正在压缩完整权重（可能较慢）..."
Compress-Archive -Path $packFull -DestinationPath $fullZip -Force
Write-Host "已生成: $fullZip"

Get-ChildItem $OutRoot -File | Select-Object Name, @{N='MB';E={[math]::Round($_.Length/1MB,1)}}
Write-Host "下一步：把 zip 上传到 GitHub Release（主权重）或网盘（完整包），并把链接填进 docs/DOWNLOAD.md"
