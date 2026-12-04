"""
STFN-EnhancedStack: 在 Early Stack 基线上加轻量融合模块

设计思路：
  Early Stack 6ch → I3D backbone 是当前最优架构（64.31%）。
  在 backbone 输出（832ch）上加一个 Modality Attention Module (MAM)，
  学习"在哪些通道/时空位置更关注 thermal vs visible"。

  MAM 不改变特征维度，只做 reweighting，参数极少（~1K-10K），
  不会像独立双流那样过拟合。

  消融故事：
    - EnhancedStack (w/ MAM)  vs  EarlyStack (w/o MAM)  → 证明 MAM 有效
    - MAM 变体（channel-only / spatial-only / channel+spatial）→ 组件消融

输入与 SingleStreamI3D 相同：(B, 6, T, H, W)
"""
import os
import sys
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pretrained', 'pytorch-i3d'))
from pytorch_i3d import InceptionI3d


class ModalityChannelAttention(nn.Module):
    """通道注意力：学习 832 个通道各自的重要性"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
        )

    def forward(self, x):
        b, c = x.shape[:2]
        avg = self.mlp(self.avg_pool(x).view(b, c))
        mx = self.mlp(self.max_pool(x).view(b, c))
        att = torch.sigmoid(avg + mx).view(b, c, 1, 1, 1)
        return x * att


class ModalitySpatialAttention(nn.Module):
    """时空注意力：学习在哪些时空位置更关注（哪个模态的信号更重要）"""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv3d(2, 1, kernel_size=kernel_size,
                              padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        att = torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * att


class ModalityAttentionModule(nn.Module):
    """
    MAM = 通道注意力 + 空间注意力（类似 CBAM，但专为模态融合设计）

    消融变体通过 mode 参数控制：
      - 'both': 通道 + 空间（完整 MAM，默认）
      - 'channel': 仅通道注意力
      - 'spatial': 仅空间注意力
    """
    def __init__(self, channels, reduction=16, spatial_kernel=7, mode='both'):
        super().__init__()
        self.mode = mode
        if mode in ('both', 'channel'):
            self.channel_att = ModalityChannelAttention(channels, reduction)
        if mode in ('both', 'spatial'):
            self.spatial_att = ModalitySpatialAttention(spatial_kernel)

    def forward(self, x):
        if hasattr(self, 'channel_att'):
            x = self.channel_att(x)
        if hasattr(self, 'spatial_att'):
            x = self.spatial_att(x)
        return x


# I3D 层名
FE_LAYERS = [
    'Conv3d_1a_7x7', 'MaxPool3d_2a_3x3', 'Conv3d_2b_1x1', 'Conv3d_2c_3x3',
    'MaxPool3d_3a_3x3', 'Mixed_3b', 'Mixed_3c', 'MaxPool3d_4a_3x3',
    'Mixed_4b', 'Mixed_4c', 'Mixed_4d', 'Mixed_4e', 'Mixed_4f',
]
CLS_LAYERS = ['MaxPool3d_5a_2x2', 'Mixed_5b', 'Mixed_5c']


class STFNEnhancedStack(nn.Module):
    """
    Enhanced Stack = Early Stack (6ch I3D) + MAM

    与 SingleStreamI3D 的区别：在 backbone 和 classifier 之间插入 MAM。
    MAM 参数极少（~1K-10K），主体仍是 I3D 预训练权重。
    """

    def __init__(self, cfg):
        super().__init__()
        num_classes = cfg['data']['num_classes']
        dropout = cfg['model']['dropout']
        pretrained_rgb = cfg['model'].get('pretrained_rgb',
                                          './pretrained/pytorch-i3d/models/rgb_imagenet.pt')
        mam_mode = cfg.get('fusion', {}).get('mam_mode', 'both')
        reduction = cfg.get('fusion', {}).get('channel_reduction', 16)
        spatial_kernel = cfg.get('fusion', {}).get('spatial_kernel', 7)

        # 6ch I3D backbone（复用 SingleStreamI3D 的初始化逻辑）
        i3d = InceptionI3d(num_classes=400, in_channels=3)
        if pretrained_rgb and os.path.exists(pretrained_rgb):
            state = torch.load(pretrained_rgb, map_location='cpu')
            i3d.load_state_dict(state, strict=False)

        # 扩到 6 通道
        self.backbone = nn.ModuleDict()
        for name in FE_LAYERS:
            if name in i3d.end_points:
                self.backbone[name] = i3d.end_points[name]
        self._inflate_first_conv(6, pretrained_rgb)

        # MAM
        self.mam = ModalityAttentionModule(
            channels=832, reduction=reduction,
            spatial_kernel=spatial_kernel, mode=mam_mode,
        )

        # 分类头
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

    def _inflate_first_conv(self, target_channels, pretrained_path):
        """把 Conv3d_1a_7x7 从 3ch 扩到 6ch"""
        old_conv = self.backbone['Conv3d_1a_7x7'].conv3d
        old_w = old_conv.weight.data
        out_c = old_w.shape[0]

        new_conv = nn.Conv3d(
            target_channels, out_c,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=old_conv.bias is not None,
        )
        with torch.no_grad():
            new_conv.weight.data[:, :3] = old_w
            new_conv.weight.data[:, 3:] = old_w
            new_conv.weight.data /= 2.0
            if new_conv.bias is not None and old_conv.bias is not None:
                new_conv.bias.data = old_conv.bias.data.clone()
        self.backbone['Conv3d_1a_7x7'].conv3d = new_conv

    def forward(self, x):
        """
        Args:
            x: (B, 6, T, H, W) — concat([visible, thermal], dim=1)
        Returns:
            logits: (B, num_classes)
        """
        # Backbone
        for name in FE_LAYERS:
            x = self.backbone[name](x)

        # MAM
        x = self.mam(x)

        # Classifier
        for name in CLS_LAYERS:
            x = self.classifier[name](x)
        x = self.avg_pool(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)
