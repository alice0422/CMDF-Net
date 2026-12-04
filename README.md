# CMDF-Net

面向红外-可见光双模态视频异常行为识别的**跨模态动态融合网络**（Cross-Modal Dynamic Fusion Network）。

共享 I3D 骨干 + **CMFI**（CCM / CSA / AGF）。在 MIHAB 测试集（961 个片段）上 Top-1 准确率 **87.41%**。

> 本仓库只包含**代码、配置与结果摘要**。  
> **数据集与训练权重不入库**，请按 [docs/DOWNLOAD.md](docs/DOWNLOAD.md) 单独准备。  
> 作者侧如何打包上传权重/数据，见同文档「维护者发布指南」。

---

## 方法简介

- 任务：红外 + 可见光同步视频 → 6 类异常/正常行为识别  
- 核心：跨模态特征交互模块 CMFI  
  - **CCM**：跨模态通道调制  
  - **CSA**：跨模态空间注意力  
  - **AGF**：自适应门控融合  
- 对比：单流、Early/Late、Concat、MAM、CMX、CAINet 等统一 I3D 协议

---

## 目录结构

```text
.
├── train.py / test.py / demo.py   # 训练、测试、演示
├── configs/                       # 主方法、基线、消融配置
├── models/                        # CMDF-Net 与对比模型
├── data/                          # MIHAB 数据加载
├── losses/
├── tools/                         # 评估 / 可视化脚本
├── results/                       # 结果表与分类报告（文本）
├── docs/DOWNLOAD.md               # 数据与权重下载、发布说明
├── cmdf_net_demo/                 # 轻量 Gradio 演示包
├── checkpoints/                   # 放置下载的训练权重
├── pretrained/pytorch-i3d/        # 放置 I3D 预训练权重
└── MIHAB_dataset/                 # 放置 datasets_all/
```

---

## 环境安装

```bash
git clone https://github.com/alice0422/CMDF-Net.git
cd CMDF-Net
pip install -r requirements.txt
```

然后按 [docs/DOWNLOAD.md](docs/DOWNLOAD.md) 放入：

| 资源 | 放置路径 |
|------|----------|
| I3D Kinetics-RGB 预训练 | `pretrained/pytorch-i3d/models/rgb_imagenet.pt` |
| MIHAB 数据集 | `MIHAB_dataset/datasets_all/` |
| 训练权重 | `checkpoints/`（如 `checkpoints/cmdf/cmdf_final/best_model.pth`） |

---

## 训练

```bash
python train.py --config configs/cmdf/cmdf_final.yaml --gpu 0 --log_name cmdf_final.log

# 基线示例
python train.py --config configs/baseline_v2/baseline_visible.yaml --gpu 0 --log_name visible.log
```

Windows 若 DataLoader prefetch 报错，将 YAML 中 `prefetch_factor` 设为 `0`。

---

## 测试

```bash
python test.py \
  --config configs/cmdf/cmdf_final.yaml \
  --checkpoint checkpoints/cmdf/cmdf_final/best_model.pth \
  --output_dir results/cmdf_final \
  --gpu 0
```

---

## 主要结果（MIHAB）

完整分析见 [results/RESULTS.md](results/RESULTS.md)。

| 方法 | Top-1 | 参数量 | FLOPs | 延迟 |
|------|-------|--------|-------|------|
| 可见光单流 | 76.38% | 12.31M | 34.2G | 12.1ms |
| 热成像单流 | 74.51% | 12.31M | 34.2G | 12.1ms |
| 晚期融合 | 80.12% | 24.62M | 68.4G | 22.8ms |
| MAM | 80.23% | 12.46M | 35.1G | 13.9ms |
| CAINet | 81.80% | 18.07M | 56.1G | 21.2ms |
| **CMDF-Net** | **87.41%** | **12.75M** | **37.4G** | **15.3ms** |

---

## 演示

```bash
cd cmdf_net_demo
# 将 best_model.pth 放到 checkpoints/cmdf/cmdf_final/
python demo.py --gpu 0
```

---

## 引用与作者

作者：杨雨萱，北京理工大学集成电路与电子学院，高美静课题组。  

若使用本代码，请规范引用相关 MIHAB / 多模态监控文献，并注明本仓库。

---

## 许可证

见 [LICENSE](LICENSE)。
