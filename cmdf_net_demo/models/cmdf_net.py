"""
CMDF-Net: Cross-Modal Dynamic Fusion Network

红外-可见光双模态视频行为识别的特征级融合网络。

设计思路：
  红外图像在低光照下鲁棒但缺乏纹理，可见光纹理丰富但受光照影响。
  本模块通过跨模态特征交互 (CMFI) 实现两种模态的互补融合：
    1. 跨模态通道调制 (Cross-Channel Modulation, CCM):
       红外全局特征生成 (γ, β) 来调制可见光通道响应（FiLM 风格），反之亦然。
    2. 跨模态空间注意力 (Cross-Spatial Attention, CSA):
       一种模态的空间显著性引导另一模态关注对应区域。
    3. 自适应门控融合 (Adaptive Gating Fusion, AGF):
       可学习的门控机制动态决定每个时空位置对两种模态的依赖程度。

  整体架构：
    Visible (3ch) ──→ ┐
                      ├─→ Shared I3D Backbone → F_vis (832ch) ──→ ┐
    Thermal (3ch) ──→ ┘                      → F_thr (832ch) ──→ ├─→ CMFI → F_fused
                                                                  ┘
    F_fused → I3D Classifier → logits (6 classes)

  消融变体 (cmfi_mode):
    - 'none':    无交互，直接平均融合
    - 'channel': 仅跨模态通道调制
    - 'spatial': 仅跨模态空间注意力
    - 'gate':    仅自适应门控（无调制）
    - 'full':    完整 CMFI（通道 + 空间 + 门控）

参数量：~13M（共享骨干 12M + CMFI ~600K + 分类头 1M）
"""
import os
import sys
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pretrained', 'pytorch-i3d'))
from pytorch_i3d import InceptionI3d


# ---------- CMFI 子模块 ----------

class CrossChannelModulation(nn.Module):
    """跨模态通道调制 (FiLM-style)

    用引导模态的全局通道统计量生成仿射变换参数 (γ, β)，
    对目标模态进行逐通道缩放和偏移：
        F_target' = (1 + γ) * F_target + β
    """

    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = channels // reduction
        self.gamma_net = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
        )
        self.beta_net = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
        )

    def forward(self, x_target, x_guide):
        gamma = self.gamma_net(x_guide).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        beta = self.beta_net(x_guide).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        return x_target * (1.0 + gamma) + beta


class CrossSpatialAttention(nn.Module):
    """跨模态空间注意力

    引导模态的空间统计（通道均值 + 最大值）经卷积生成空间注意力图，
    对目标模态的时空特征进行加权。
    """

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(2, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 1, kernel_size=kernel_size,
                      padding=kernel_size // 2, bias=False),
        )

    def forward(self, x_target, x_guide):
        avg_guide = torch.mean(x_guide, dim=1, keepdim=True)
        max_guide, _ = torch.max(x_guide, dim=1, keepdim=True)
        spatial_desc = torch.cat([avg_guide, max_guide], dim=1)
        attn = torch.sigmoid(self.conv(spatial_desc))
        return x_target * attn


class AdaptiveFusionGate(nn.Module):
    """自适应门控融合

    通过可学习的门控网络动态决定每个时空位置更依赖哪种模态：
        F_fused = α * F_vis + (1 - α) * F_thr
    其中 α = sigmoid(g(concat(F_vis, F_thr)))
    """

    def __init__(self, channels, reduction=8):
        super().__init__()
        mid = channels // reduction
        self.gate = nn.Sequential(
            nn.Conv3d(channels * 2, mid, kernel_size=1, bias=False),
            nn.BatchNorm3d(mid),
            nn.ReLU(inplace=True),
            nn.Conv3d(mid, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, f_vis, f_thr):
        alpha = self.gate(torch.cat([f_vis, f_thr], dim=1))
        return alpha * f_vis + (1.0 - alpha) * f_thr


class CrossModalFeatureInteraction(nn.Module):
    """跨模态特征交互 (CMFI) — CMDF-Net 的核心融合模块

    组合三个子模块：
      1. CrossChannelModulation: 跨模态通道调制
      2. CrossSpatialAttention: 跨模态空间注意力
      3. AdaptiveFusionGate: 自适应门控融合

    通过 mode 参数控制消融变体。
    """

    def __init__(self, channels, reduction=16, spatial_kernel=7, mode='full'):
        super().__init__()
        self.mode = mode

        if mode in ('full', 'channel'):
            # 双向通道调制：IR→VIS 和 VIS→IR
            self.ccm_v2t = CrossChannelModulation(channels, reduction)
            self.ccm_t2v = CrossChannelModulation(channels, reduction)

        if mode in ('full', 'spatial'):
            # 双向空间注意力
            self.csa_v2t = CrossSpatialAttention(spatial_kernel)
            self.csa_t2v = CrossSpatialAttention(spatial_kernel)

        if mode in ('full', 'gate'):
            self.fusion_gate = AdaptiveFusionGate(channels, reduction)

    def forward(self, f_vis, f_thr):
        if hasattr(self, 'ccm_v2t'):
            # 红外引导可见光通道调制
            f_vis_mod = self.ccm_v2t(f_vis, f_thr)
            # 可见光引导红外通道调制
            f_thr_mod = self.ccm_t2v(f_thr, f_vis)
            f_vis, f_thr = f_vis_mod, f_thr_mod

        if hasattr(self, 'csa_v2t'):
            # 红外空间注意力引导可见光
            f_vis_att = self.csa_v2t(f_vis, f_thr)
            # 可见光空间注意力引导红外
            f_thr_att = self.csa_t2v(f_thr, f_vis)
            f_vis, f_thr = f_vis_att, f_thr_att

        if hasattr(self, 'fusion_gate'):
            return self.fusion_gate(f_vis, f_thr)
        else:
            return (f_vis + f_thr) / 2.0


# ---------- I3D 层名 ----------

FE_LAYERS = [
    'Conv3d_1a_7x7', 'MaxPool3d_2a_3x3', 'Conv3d_2b_1x1', 'Conv3d_2c_3x3',
    'MaxPool3d_3a_3x3', 'Mixed_3b', 'Mixed_3c', 'MaxPool3d_4a_3x3',
    'Mixed_4b', 'Mixed_4c', 'Mixed_4d', 'Mixed_4e', 'Mixed_4f',
]
CLS_LAYERS = ['MaxPool3d_5a_2x2', 'Mixed_5b', 'Mixed_5c']


# ---------- 主模型 ----------

class CMDFNet(nn.Module):
    """Cross-Modal Dynamic Fusion Network

    双流共享 I3D 骨干 + 跨模态特征交互 (CMFI) + 分类头。
    两种模态分别提取特征后，通过 CMFI 模块融合，最终分类。
    """

    def __init__(self, cfg):
        super().__init__()
        num_classes = cfg['data']['num_classes']
        dropout = cfg['model'].get('dropout', 0.5)
        pretrained_rgb = cfg['model'].get('pretrained_rgb',
                                          './pretrained/pytorch-i3d/models/rgb_imagenet.pt')
        cmfi_mode = cfg.get('fusion', {}).get('cmfi_mode', 'full')
        reduction = cfg.get('fusion', {}).get('channel_reduction', 16)
        spatial_kernel = cfg.get('fusion', {}).get('spatial_kernel', 7)

        # 共享 I3D 骨干（3 通道输入，vis 和 thr 分别过同一个骨干）
        i3d = InceptionI3d(num_classes=400, in_channels=3)
        if pretrained_rgb and os.path.exists(pretrained_rgb):
            state = torch.load(pretrained_rgb, map_location='cpu')
            i3d.load_state_dict(state, strict=False)

        self.backbone = nn.ModuleDict()
        for name in FE_LAYERS:
            if name in i3d.end_points:
                self.backbone[name] = i3d.end_points[name]

        # CMFI 融合模块
        self.cmfi = CrossModalFeatureInteraction(
            channels=832, reduction=reduction,
            spatial_kernel=spatial_kernel, mode=cmfi_mode,
        )

        # 分类头（加载预训练权重）
        cls_i3d = InceptionI3d(num_classes=400, in_channels=3)
        if pretrained_rgb and os.path.exists(pretrained_rgb):
            cls_i3d.load_state_dict(
                torch.load(pretrained_rgb, map_location='cpu'), strict=False)
        self.classifier = nn.ModuleDict()
        for name in CLS_LAYERS:
            if name in cls_i3d.end_points:
                self.classifier[name] = cls_i3d.end_points[name]
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, vis, thr):
        """
        Args:
            vis: (B, 3, T, H, W) — 可见光 RGB
            thr: (B, 3, T, H, W) — 红外 RGB
        Returns:
            logits: (B, num_classes)
        """
        B = vis.shape[0]
        # 共享骨干：拼接 batch 维度一次前向传播（节省显存）
        x = torch.cat([vis, thr], dim=0)  # (2B, 3, T, H, W)
        for name in FE_LAYERS:
            x = self.backbone[name](x)
        f_vis, f_thr = x[:B], x[B:]  # 各 (B, 832, T', H', W')

        # 跨模态特征交互
        f_fused = self.cmfi(f_vis, f_thr)  # (B, 832, T', H', W')

        # 分类
        for name in CLS_LAYERS:
            f_fused = self.classifier[name](f_fused)
        f_fused = self.avg_pool(f_fused).flatten(1)  # (B, 1024)
        f_fused = self.dropout(f_fused)
        return self.fc(f_fused)  # (B, num_classes)
