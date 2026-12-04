"""评估指标：Accuracy, Precision, Recall, F1, 混淆矩阵"""
import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report,
)


class MetricTracker:
    """训练/测试过程中的指标追踪器"""

    def __init__(self, class_names):
        self.class_names = class_names
        self.reset()

    def reset(self):
        self.all_preds = []
        self.all_labels = []

    def update(self, preds, labels):
        """
        Args:
            preds: (B, C) logits 或 (B,) 预测类别
            labels: (B,) 真实类别
        """
        if preds.dim() > 1:
            preds = preds.argmax(dim=1)
        self.all_preds.extend(preds.cpu().numpy())
        self.all_labels.extend(labels.cpu().numpy())

    def accuracy(self):
        return accuracy_score(self.all_labels, self.all_preds)

    def per_class_metrics(self):
        p, r, f1, support = precision_recall_fscore_support(
            self.all_labels, self.all_preds, average=None, zero_division=0
        )
        return {
            'precision': p, 'recall': r, 'f1': f1, 'support': support
        }

    def confusion_mat(self):
        return confusion_matrix(self.all_labels, self.all_preds)

    def report(self):
        return classification_report(
            self.all_labels, self.all_preds,
            target_names=self.class_names, zero_division=0
        )
