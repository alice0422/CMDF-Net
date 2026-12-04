"""
单流 I3D（用于基线实验）

支持的输入通道数：
  - 3:  Visible Only / Thermal Only / Early Fusion (Average)
  - 6:  Early Fusion (Stacking, visible 3ch + thermal 3ch)
  - 4:  Early Fusion (Stacking, visible 3ch + thermal 1ch)

预训练权重加载策略：
  - 3 通道：直接加载 rgb_imagenet.pt
  - 6 通道：复制 3 通道权重两次（分别给 visible 和 thermal）
  - 4 通道：3 通道权重 + 第 4 通道用 R/G/B 平均初始化
"""
import os
import sys
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pretrained', 'pytorch-i3d'))
from pytorch_i3d import InceptionI3d


class SingleStreamI3D(nn.Module):
    """完整 I3D（特征提取 + 分类）单流，支持任意输入通道数"""

    def __init__(self, num_classes=6, in_channels=3, dropout=0.5,
                 pretrained_path=None):
        super().__init__()
        self.in_channels = in_channels

        # 用 3 通道初始化标准 I3D（方便加载预训练权重）
        self.i3d = InceptionI3d(num_classes=400, in_channels=3, dropout_keep_prob=1.0 - dropout)

        # 加载 Kinetics 预训练权重
        if pretrained_path and os.path.exists(pretrained_path):
            state = torch.load(pretrained_path, map_location='cpu')
            self.i3d.load_state_dict(state, strict=False)

        # 如果输入通道数 != 3，重新构造第一层 Conv3d_1a_7x7
        if in_channels != 3:
            self._inflate_first_conv(in_channels)

        # 替换分类头为目标类数
        self.i3d.replace_logits(num_classes)

    def _inflate_first_conv(self, target_channels):
        """
        把 Conv3d_1a_7x7 的 in_channels 从 3 扩到 target_channels，
        权重按"复制 RGB 三通道"的方式初始化（保留预训练信号）。
        """
        old_conv = self.i3d.end_points['Conv3d_1a_7x7'].conv3d
        old_w = old_conv.weight.data  # (out, 3, t, h, w)
        out_c, _, kt, kh, kw = old_w.shape

        # 新 conv（同样的 stride/padding）
        new_conv = nn.Conv3d(
            in_channels=target_channels,
            out_channels=out_c,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=old_conv.bias is not None,
        )

        with torch.no_grad():
            if target_channels == 6:
                # 拷贝两份 RGB 权重（visible + thermal 都是 RGB-style）
                new_conv.weight.data[:, :3] = old_w
                new_conv.weight.data[:, 3:] = old_w
                # 缩放：避免输出量纲翻倍
                new_conv.weight.data /= 2.0
            elif target_channels == 4:
                # visible 3ch + thermal 1ch 拼接
                new_conv.weight.data[:, :3] = old_w
                new_conv.weight.data[:, 3:4] = old_w.mean(dim=1, keepdim=True)
                new_conv.weight.data /= 1.5
            else:
                # 通用：循环复制 + 缩放
                for i in range(target_channels):
                    new_conv.weight.data[:, i] = old_w[:, i % 3]
                new_conv.weight.data /= (target_channels / 3.0)

            if new_conv.bias is not None and old_conv.bias is not None:
                new_conv.bias.data = old_conv.bias.data.clone()

        self.i3d.end_points['Conv3d_1a_7x7'].conv3d = new_conv

    def forward(self, x):
        """
        Args:
            x: (B, C, T, H, W)
        Returns:
            logits: (B, num_classes)
        """
        # InceptionI3d.forward 返回 (B, num_classes, T') 时间维 logits
        # 加上时间维 mean 得到片段 logits
        logits = self.i3d(x)
        if logits.dim() == 3:
            logits = logits.mean(dim=2)
        return logits
