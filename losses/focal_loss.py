"""Focal Loss 实现，处理类别不平衡"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss: FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    alpha_t 为 per-class 标量（论文原始设计），通过 class_weights 传入。
    ce_loss 内部不再叠加 weight，避免与 focal 项双重放大。
    """

    def __init__(self, alpha=1.0, gamma=2.0, reduction="mean",
                 class_weights=None, label_smoothing=0.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.label_smoothing = label_smoothing
        if class_weights is not None:
            if isinstance(class_weights, torch.Tensor):
                self.register_buffer("class_weights", class_weights.float())
            else:
                self.register_buffer("class_weights",
                                     torch.tensor(class_weights, dtype=torch.float32))
        else:
            self.class_weights = None

    def forward(self, inputs, targets):
        """
        Args:
            inputs:  (B, C) logits
            targets: (B,) class indices
        """
        # CE 不传 weight，避免与 focal 项双重放大
        ce_loss = F.cross_entropy(
            inputs, targets,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        pt = torch.exp(-ce_loss)

        # alpha_t：per-sample 的 per-class 权重
        if self.class_weights is not None:
            alpha_t = self.class_weights[targets]   # (B,)
        else:
            alpha_t = self.alpha

        focal_loss = alpha_t * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss
