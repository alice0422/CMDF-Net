"""嵌入对齐损失：拉近 RGB Stream 和 Motion Stream 的嵌入"""
import torch.nn as nn


class EmbeddingLoss(nn.Module):
    """L_emb = MSE(z_RGB, z_Motion)"""

    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, z_rgb, z_motion):
        return self.mse(z_rgb, z_motion)
