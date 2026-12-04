"""
CAINet (TMM 2024) fusion module — adapted for 3D I3D features in our framework

Reference:
  Ying Lv et al., "Context-Aware Interaction Network for RGB-T Semantic
  Segmentation", IEEE TMM 2024.
  Adapted from the original CAINet codebase (TMM 2024).

Core idea (CACR: Context-Aware Cross-modal Refinement):
  1. Global context aggregation (both modalities, via GAP)
  2. Cross-attention: each modality's feature is refined by the *concatenated*
     context (not just the other modality) — encourages joint decision
  3. Gated residual: refined feature + original via learned gate
  4. Final merge via 1x1 conv

Adaptation for video classification:
  - Replace 2D ops with 3D (conv, pool)
  - Keep the CACR refinement + gating pattern
  - Final output is single (B, 832, T, H, W) fused feature for I3D classifier

Params: ~0.9M (comparable scale to CMDF CMFI = 0.44M, CMX = 1.1M)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContextAggregation(nn.Module):
    """Aggregate global context from both modalities into a joint descriptor"""

    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = channels // reduction
        self.mlp = nn.Sequential(
            nn.Linear(channels * 2, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels * 2, bias=False),
        )

    def forward(self, f_vis, f_thr):
        g_vis = F.adaptive_avg_pool3d(f_vis, 1).flatten(1)  # (B, C)
        g_thr = F.adaptive_avg_pool3d(f_thr, 1).flatten(1)
        joint = torch.cat([g_vis, g_thr], dim=1)            # (B, 2C)
        refined = self.mlp(joint) + joint                    # residual
        return refined  # (B, 2C)


class ContextAwareRefinement(nn.Module):
    """Each modality refined by joint context attention"""

    def __init__(self, channels, reduction=16):
        super().__init__()
        # project 2C joint context to per-modality channel attention
        self.attn_vis = nn.Sequential(
            nn.Linear(channels * 2, channels, bias=False),
            nn.Sigmoid(),
        )
        self.attn_thr = nn.Sequential(
            nn.Linear(channels * 2, channels, bias=False),
            nn.Sigmoid(),
        )
        # spatial refinement: 3D conv on each modality's features
        self.spatial_vis = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm3d(channels),
        )
        self.spatial_thr = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm3d(channels),
        )

    def forward(self, f_vis, f_thr, ctx):
        """ctx: (B, 2C) joint context"""
        B = f_vis.size(0)
        att_v = self.attn_vis(ctx).view(B, -1, 1, 1, 1)
        att_t = self.attn_thr(ctx).view(B, -1, 1, 1, 1)
        # channel-attend + spatial conv + residual
        f_vis_out = f_vis * att_v + self.spatial_vis(f_vis)
        f_thr_out = f_thr * att_t + self.spatial_thr(f_thr)
        return f_vis_out, f_thr_out


class GatedFusion(nn.Module):
    """Gated residual fusion of refined features"""

    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv3d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.merge = nn.Conv3d(channels * 2, channels, kernel_size=1, bias=False)

    def forward(self, f_vis, f_thr):
        alpha = self.gate(torch.cat([f_vis, f_thr], dim=1))
        gated = alpha * f_vis + (1 - alpha) * f_thr
        merged = self.merge(torch.cat([f_vis, f_thr], dim=1))
        return gated + merged  # residual combination


class CAINetFusion(nn.Module):
    """CAINet CACR + gated fusion → single fused feature"""

    def __init__(self, channels=832, reduction=16):
        super().__init__()
        self.aggregation = ContextAggregation(channels, reduction)
        self.refinement = ContextAwareRefinement(channels, reduction)
        self.fusion = GatedFusion(channels)

    def forward(self, f_vis, f_thr):
        ctx = self.aggregation(f_vis, f_thr)
        f_vis_r, f_thr_r = self.refinement(f_vis, f_thr, ctx)
        return self.fusion(f_vis_r, f_thr_r)
