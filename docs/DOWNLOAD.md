> **GitHub release note:** this repository ships code only. Put dataset/weights on your machine locally; do not commit them.
# 数据与预训练权重下载

本项目代码仓库仅包含**代码、配置文件和实验日志**，以下资源需单独准备。

## 所需资源清单

| 资源 | 大小 | 目标路径 | 用途 |
|------|------|----------|------|
| I3D 预训练权重（Kinetics-RGB） | 371 MB | `pretrained/pytorch-i3d/models/rgb_imagenet.pt` | 训练、评估 |
| MIHAB 数据集 | ~130 GB | `MIHAB_dataset/datasets_all/` | 训练、评估 |
| CMDF-Net 训练权重 | 2.1 GB | `checkpoints/` | 仅评估 |

---

## 1. I3D 预训练权重

pytorch-i3d 官方提供的 Kinetics 预训练权重，文件名 `rgb_imagenet.pt`：

```bash
mkdir -p pretrained/pytorch-i3d/models
# 将 rgb_imagenet.pt 放到该目录下
# 路径：pretrained/pytorch-i3d/models/rgb_imagenet.pt
```

验证（SHA-256 校验）：
```bash
sha256sum pretrained/pytorch-i3d/models/rgb_imagenet.pt
```

---

## 2. MIHAB 数据集

数据集由 MIHAB 论文作者提供。解压后目录结构：

```
MIHAB_dataset/
└── datasets_all/
    ├── Indoor/
    │   ├── Breaching/
    │   ├── Fighting/
    │   ├── Running/
    │   ├── Sneaking/
    │   └── Suspicious_Objects/
    ├── Outdoor/
    └── Park/
```

每个视频子目录需包含：
- `resized_thermal.avi` — 热成像视频
- `registered_visible.avi` — 可见光视频（已对齐）
- `annotations.xml` — CVAT 格式标注
- `anomaly_info.txt` — 行为编码映射
- `annotations/tracker_N.txt` — 逐帧边界框

（可选，加速训练）：
- `frames_thermal/*.jpg` — 预提取热成像帧
- `frames_visible/*.jpg` — 预提取可见光帧
- `flow_thermal_crop/*.npy` — 缓存光流
- `flow_visible_crop/*.npy` — 缓存光流

---

## 3. 训练好的权重

将权重 tarball 解压到项目根目录：

```bash
tar -xzf cmdf_checkpoints.tar.gz -C .
```

解压后结构：
```
checkpoints/
├── cmdf/
│   ├── cmdf_final/best_model.pth           # 主方法 87.41%（Focal γ=2, full CMFI）
│   ├── cmdf_ce_weighted/best_model.pth     # Cross-entropy + class weights（对比）
│   ├── cmdf_final_ce/best_model.pth        # Cross-entropy vanilla（对比）
│   ├── cmdf_focal_g5/best_model.pth        # Focal γ=5（对比）
│   ├── compare_concat/best_model.pth       # 双流拼接而非 CMFI（消融）
│   ├── fig3_abl_none/best_model.pth        # 无 CMFI（消融基线）
│   ├── fig3_abl_channel/best_model.pth     # CMFI 仅 CCM（消融）
│   ├── fig3_abl_spatial/best_model.pth     # CMFI 仅 CSA（消融）
│   └── fig3_abl_gate/best_model.pth        # CMFI 仅 AGF（消融）
├── baseline_v2/
│   ├── visible/best_model.pth
│   ├── thermal/best_model.pth
│   ├── early_avg/best_model.pth
│   ├── early_stack/best_model.pth
│   ├── flow_visible/best_model.pth
│   ├── flow_thermal/best_model.pth
│   └── mam_v2/best_model.pth
└── sota/
    ├── cmx/best_model.pth                  # CMX（T-ITS 2023）
    └── cainet/best_model.pth               # CAINet（TMM 2024）
```

---

## 验证安装

放好数据集和权重后运行：

```bash
# 验证数据集加载
python -c "
from data.mihab_dataset import MIHABDataset
d = MIHABDataset('./MIHAB_dataset/datasets_all', split='test')
print(f'测试集：{len(d)} 个样本')
"
# 期望输出：测试集：961 个样本

# 验证权重可用
python tools/eval/compile_results.py
# 期望打印所有方法的准确率表
```

