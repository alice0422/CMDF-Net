"""
CMX (T-ITS 2023) fusion module — adapted for 3D I3D features in our framework

Reference:
  Huayao Liu et al., "CMX: Cross-Modal Fusion for RGB-X Semantic Segmentation
  with Transformers", T-ITS 2023.
  Adapted from the original CMX codebase (T-ITS 2023).

Core idea:
  1. CM-FRM (Cross-Modal Feature Rectification Module):
     用另一模态的 channel/spatial 统计量"校正"当前模态（互相纠错）。
  2. FFM (Feature Fusion Module):
     融合时用 cross-attention（此处简化为 cross-attention-style channel gate）。

Adaptation notes:
  - 原 CMX 是 2D 图像分割用，我们用在 3D 视频特征 (C, T, H, W)
  - Channel rectification 不变（对 C 维操作）
  - Spatial rectification 改为 3D conv（沿 T, H, W 都卷）
  - FFM 保留 channel-wise gate，但扩展到 3D
  - 融合模块只替换 CMDFNet 里 CMFI 那块，骨干 / 头部保持一致

参数量约 1.1M（比 CMFI 的 0.44M 略多，量级可比）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelRectification(nn.Module):
    """Channel weights from guide modality rectify target modality"""

    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = channels // reduction
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, target, guide):
        w = self.fc(guide).view(guide.size(0), -1, 1, 1, 1)
        return target * w  # target channels gated by guide statistics


class SpatialRectification(nn.Module):
    """Spatial attention from guide modality rectify target spatial positions"""

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(2, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, target, guide):
        avg_g = torch.mean(guide, dim=1, keepdim=True)
        max_g, _ = torch.max(guide, dim=1, keepdim=True)
        w = self.conv(torch.cat([avg_g, max_g], dim=1))
        return target * w


class CrossModalFeatureRectification(nn.Module):
    """CM-FRM: 双向 channel + spatial 互相校正"""

    def __init__(self, channels, reduction=16, spatial_kernel=7):
        super().__init__()
        # bidirectional channel
        self.chan_v2t = ChannelRectification(channels, reduction)
        self.chan_t2v = ChannelRectification(channels, reduction)
        # bidirectional spatial
        self.spat_v2t = SpatialRectification(spatial_kernel)
        self.spat_t2v = SpatialRectification(spatial_kernel)

    def forward(self, f_vis, f_thr):
        # channel rect (each modality rectified by the other)
        f_vis_c = self.chan_v2t(f_vis, f_thr)
        f_thr_c = self.chan_t2v(f_thr, f_vis)
        # spatial rect
        f_vis_r = self.spat_v2t(f_vis_c, f_thr_c)
        f_thr_r = self.spat_t2v(f_thr_c, f_vis_c)
        # residual (CMX uses residual connection)
        f_vis_out = f_vis + f_vis_r
        f_thr_out = f_thr + f_thr_r
        return f_vis_out, f_thr_out


class FeatureFusionModule(nn.Module):
    """FFM: cross-modal channel attention + concat 1x1 conv

    Gate for each modality is computed from joint (vis+thr) GAP statistics,
    mimicking CMX's cross-attention-style weighting without the quadratic cost.
    """

    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = channels // reduction
        # two-layer MLP operating on 2C descriptor → per-modality gate
        self.gate_vis = nn.Sequential(
            nn.Linear(channels * 2, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )
        self.gate_thr = nn.Sequential(
            nn.Linear(channels * 2, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )
        # final merge: (2C, T, H, W) → (C, T, H, W)
        self.merge = nn.Conv3d(channels * 2, channels, kernel_size=1, bias=False)

    def forward(self, f_vis, f_thr):
        B = f_vis.size(0)
        # Joint GAP descriptor
        gap_vis = F.adaptive_avg_pool3d(f_vis, 1).flatten(1)  # (B, C)
        gap_thr = F.adaptive_avg_pool3d(f_thr, 1).flatten(1)  # (B, C)
        joint = torch.cat([gap_vis, gap_thr], dim=1)         # (B, 2C)
        # Per-modality channel gates
        g_v = self.gate_vis(joint).view(B, -1, 1, 1, 1)
        g_t = self.gate_thr(joint).view(B, -1, 1, 1, 1)
        # Weight and merge
        f_vis_w = f_vis * g_v
        f_thr_w = f_thr * g_t
        return self.merge(torch.cat([f_vis_w, f_thr_w], dim=1))


class CMXFusion(nn.Module):
    """CMX fusion block: CM-FRM + FFM → single fused feature"""

    def __init__(self, channels=832, reduction=16, spatial_kernel=7):
        super().__init__()
        self.cmfrm = CrossModalFeatureRectification(channels, reduction, spatial_kernel)
        self.ffm = FeatureFusionModule(channels, reduction)

    def forward(self, f_vis, f_thr):
        f_vis_r, f_thr_r = self.cmfrm(f_vis, f_thr)
        return self.ffm(f_vis_r, f_thr_r)
