"""
CMXNet: CMDF-Net 骨干 + CMX 融合模块 (SOTA comparison baseline)

架构与 CMDFNet 完全一致，唯一区别：
  - CMDFNet.cmfi (CMFI with CCM+CSA+AGF)
  → CMXNet.fusion (CMX with CM-FRM + FFM)

保证同样的 shared I3D backbone、同样的 classifier head，
保证 "替换融合模块" 这一控制变量。
"""
import os
import sys
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'pretrained', 'pytorch-i3d'))
from pytorch_i3d import InceptionI3d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from models.cmdf_net import FE_LAYERS, CLS_LAYERS
from models.baselines_sota.cmx_fusion import CMXFusion


class CMXNet(nn.Module):
    """Shared I3D + CMX fusion + I3D classifier → 6-class logits"""

    def __init__(self, cfg):
        super().__init__()
        num_classes = cfg['data']['num_classes']
        dropout = cfg['model'].get('dropout', 0.5)
        pretrained_rgb = cfg['model'].get('pretrained_rgb',
                                          './pretrained/pytorch-i3d/models/rgb_imagenet.pt')
        reduction = cfg.get('fusion', {}).get('channel_reduction', 16)
        spatial_kernel = cfg.get('fusion', {}).get('spatial_kernel', 7)

        # Shared I3D backbone (same as CMDFNet)
        i3d = InceptionI3d(num_classes=400, in_channels=3)
        if pretrained_rgb and os.path.exists(pretrained_rgb):
            i3d.load_state_dict(torch.load(pretrained_rgb, map_location='cpu'), strict=False)
        self.backbone = nn.ModuleDict()
        for name in FE_LAYERS:
            if name in i3d.end_points:
                self.backbone[name] = i3d.end_points[name]

        # CMX fusion
        self.fusion = CMXFusion(channels=832, reduction=reduction, spatial_kernel=spatial_kernel)

        # I3D classifier head (same as CMDFNet)
        cls_i3d = InceptionI3d(num_classes=400, in_channels=3)
        if pretrained_rgb and os.path.exists(pretrained_rgb):
            cls_i3d.load_state_dict(torch.load(pretrained_rgb, map_location='cpu'), strict=False)
        self.classifier = nn.ModuleDict()
        for name in CLS_LAYERS:
            if name in cls_i3d.end_points:
                self.classifier[name] = cls_i3d.end_points[name]
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, vis, thr):
        B = vis.shape[0]
        x = torch.cat([vis, thr], dim=0)
        for name in FE_LAYERS:
            x = self.backbone[name](x)
        f_vis, f_thr = x[:B], x[B:]

        f_fused = self.fusion(f_vis, f_thr)

        for name in CLS_LAYERS:
            f_fused = self.classifier[name](f_fused)
        f_fused = self.avg_pool(f_fused).flatten(1)
        f_fused = self.dropout(f_fused)
        return self.fc(f_fused)
