# 数据与权重说明

本仓库**只含代码**。数据集与权重体积大，需单独下载后放到指定目录，**不要** `git add` 进 GitHub。

---

## 一、使用者：需要准备的资源

| 资源 | 约大小 | 放置路径 | 用途 |
|------|--------|----------|------|
| I3D 预训练（Kinetics-RGB） | ~371 MB | `pretrained/pytorch-i3d/models/rgb_imagenet.pt` | 训练 / 评估 |
| MIHAB 数据集 | 视是否含预提帧，约数十 GB 级 | `MIHAB_dataset/datasets_all/` | 训练 / 评估 |
| CMDF 训练权重（可选） | 精简包约 150 MB；完整包约 2–3 GB | `checkpoints/` | 仅评估 / 演示 |

下载链接请在仓库 Release / README「资源链接」处查看（作者发布后填入）：

- I3D 预训练：`（待填：网盘或官方链接）`
- 主方法权重 `cmdf_final`：`（待填：GitHub Release 或网盘）`
- 完整基线权重包：`（待填：网盘）`
- MIHAB：`（待填：作者授权获取方式；本仓库不直接托管原始数据集）`

---

## 二、放置后的目录约定

### 1. I3D 预训练

```text
pretrained/pytorch-i3d/models/rgb_imagenet.pt
```

### 2. MIHAB

```text
MIHAB_dataset/
└── datasets_all/
    ├── Indoor/
    ├── Outdoor/
    └── Park/
```

每个视频子目录通常包含：

- `resized_thermal.avi`
- `registered_visible.avi`
- `anomaly_info.txt`
- `annotations/`（`tracker_*.txt` 等）

可选缓存（加速训练，不强制）：`frames_*`、`flow_*`。

### 3. 训练权重

最小可复现评估（推荐先下这个）：

```text
checkpoints/cmdf/cmdf_final/best_model.pth    # Top-1 87.41%
```

完整对比实验权重解压后示例：

```text
checkpoints/
├── cmdf/
│   ├── cmdf_final/best_model.pth
│   ├── fig3_abl_*/best_model.pth
│   └── ...
├── baseline_v2/
│   ├── visible/best_model.pth
│   ├── thermal/best_model.pth
│   └── ...
└── sota/
    ├── cmx/best_model.pth
    └── cainet/best_model.pth
```

Linux / macOS：

```bash
tar -xzf cmdf_final_only.tar.gz -C .
# 或
tar -xzf cmdf_checkpoints_full.tar.gz -C .
```

Windows（PowerShell，若为 zip）：

```powershell
Expand-Archive cmdf_final_only.zip -DestinationPath .
```

---

## 三、快速自检

```bash
# 数据集能否读到测试集
python -c "from data.mihab_dataset import MIHABDataset; d=MIHABDataset('./MIHAB_dataset/datasets_all', split='test'); print(len(d))"
# 期望：961

# 主权重评估
python test.py --config configs/cmdf/cmdf_final.yaml --checkpoint checkpoints/cmdf/cmdf_final/best_model.pth --gpu 0
```

---

## 四、维护者发布指南（作者如何上传）

> 面向仓库维护者：杨雨萱。下面说明**权重**和**数据集**分别怎么打包、传到哪里。  
> **切记：不要把大数据推到 git 历史里。**

### 4.1 总体策略

| 内容 | 是否进 GitHub 代码仓 | 推荐托管方式 |
|------|----------------------|--------------|
| 代码 / 配置 / 文本结果 | ✅ | GitHub 仓库 |
| 单个主权重 `cmdf_final`（~146 MB） | ❌ 代码仓；可用 Release | **GitHub Release** 附件，或百度网盘 / Google Drive |
| 全部 checkpoints（~2.7 GB） | ❌ | **百度网盘 / 阿里云盘 / Google Drive** |
| I3D `rgb_imagenet.pt`（~371 MB） | ❌ | 给官方来源链接，或网盘镜像 |
| MIHAB 原始数据（数十 GB） | ❌ | **仅网盘 / 课题组共享**；注明需学术用途与引用；勿公开盗传无授权数据 |

GitHub 单文件建议控制在 **&lt; 2 GB**（Release 限制）；普通 git 推送单文件最好 **&lt; 50–100 MB**。

### 4.2 打包训练权重（本机已有 `D:\CMDF-Net_release\CMDF-Net\checkpoints`）

在 PowerShell 中（路径按你机器调整）：

**方案 A：只发主方法（推荐公开）**

```powershell
$src = "D:\CMDF-Net_release\CMDF-Net\checkpoints\cmdf\cmdf_final"
$out = "E:\CMDF-Net_release_assets"
New-Item -ItemType Directory -Force -Path $out | Out-Null
New-Item -ItemType Directory -Force -Path "$out\pack_final\checkpoints\cmdf\cmdf_final" | Out-Null
Copy-Item "$src\best_model.pth" "$out\pack_final\checkpoints\cmdf\cmdf_final\"
Compress-Archive -Path "$out\pack_final\checkpoints" -DestinationPath "$out\cmdf_final_only.zip" -Force
```

得到：`E:\CMDF-Net_release_assets\cmdf_final_only.zip`（约 140–150 MB 量级）

**方案 B：完整基线+消融+SOTA 权重**

```powershell
$src = "D:\CMDF-Net_release\CMDF-Net\checkpoints"
$out = "E:\CMDF-Net_release_assets"
New-Item -ItemType Directory -Force -Path "$out\pack_full" | Out-Null
robocopy $src "$out\pack_full\checkpoints" /E
Compress-Archive -Path "$out\pack_full\checkpoints" -DestinationPath "$out\cmdf_checkpoints_full.zip" -Force
```

若 zip 过大不好传，可改用 7-Zip 分卷：

```powershell
# 需已安装 7z
& "C:\Program Files\7-Zip\7z.exe" a -tzip -v1g "$out\cmdf_checkpoints_full.zip" "$out\pack_full\checkpoints"
```

### 4.3 权重上传到哪里

1. **GitHub Release（适合 `cmdf_final_only.zip`）**
   - 代码 push 到 GitHub 后：仓库页 → Releases → Draft a new release  
   - Tag 例如 `v1.0.0`，标题 `CMDF-Net weights`  
   - 把 `cmdf_final_only.zip` 拖到附件  
   - 发布后把下载链接填回本文档「待填」处与 README  

   或命令行：

   ```powershell
   cd E:\CMDF-Net
   gh release create v1.0.0 E:\CMDF-Net_release_assets\cmdf_final_only.zip -t "v1.0.0" -n "主方法权重 cmdf_final (87.41%)"
   ```

2. **网盘（适合完整权重包 ~2.7GB）**
   - 上传 `cmdf_checkpoints_full.zip` 到百度网盘 / 阿里云盘 / Google Drive  
   - 设为「获得链接的人可下载」  
   - 把分享链接 + 提取码写进本文档  

### 4.4 数据集怎么「上传 / 发布」

MIHAB 通常来自原论文作者，**默认不要把原始数据公开挂成永久外链**，除非你有明确授权。推荐：

1. **课题组内部**：把 `MIHAB_dataset` 放在实验室服务器 / 内网盘，组内按路径使用。  
2. **对外论文读者**：在 `DOWNLOAD.md` 写：  
   - 数据集名称与出处论文（MIHAB / MFF 相关文献）  
   - 「请联系原作者或按论文说明申请」  
   - 若你已获授权可分享：使用**网盘私享链接**，并注明仅限学术复现。  
3. **切勿**：把完整 `datasets_all` 推进 GitHub（体积与版权都不合适）。

可选：只公开「目录结构说明 + 1～2 个脱敏短样例片段」供 demo，仍用网盘，不进 git。

### 4.5 I3D 预训练

优先写官方获取方式；若官方不稳定，可自行上传网盘镜像，并在文档注明来源与校验方式。

### 4.6 发布检查清单

- [ ] `E:\CMDF-Net` 代码已 push，且 `git status` 无 `.pth` / 数据集  
- [ ] 已打包 `cmdf_final_only.zip` 并上传 Release 或网盘  
- [ ] （可选）完整 `cmdf_checkpoints_full.zip` 已上传网盘  
- [ ] 本文档「待填」链接已替换为真实 URL  
- [ ] README 中仓库地址为 `https://github.com/alice0422/CMDF-Net`（已按账号填写）  
- [ ] 用一台干净环境：只下代码 + 权重，能跑通 `test.py`

---

## 五、验证安装（使用者）

放好数据与权重后：

```bash
python -c "
from data.mihab_dataset import MIHABDataset
d = MIHABDataset('./MIHAB_dataset/datasets_all', split='test')
print(f'测试集：{len(d)} 个样本')
"
# 期望：测试集：961 个样本
```
