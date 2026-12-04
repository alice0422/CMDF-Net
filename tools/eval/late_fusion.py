"""
Late Fusion (Score Average) 基线 — 任务书 B6

加载 visible-only 和 thermal-only 两个单流 checkpoint，
对测试集分别推理，softmax 输出取平均，报告 accuracy 和 per-class 指标。
"""
import os
import sys
import yaml
import torch
import numpy as np
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from models.single_stream_i3d import SingleStreamI3D
from data.mihab_dataset import MIHABDataset, CLASS_NAMES
from utils.metrics import MetricTracker


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--visible_ckpt', required=True)
    parser.add_argument('--thermal_ckpt', required=True)
    parser.add_argument('--gpu', default='2')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda')

    # 数据集（加载 visible 和 thermal 两路 RGB）
    ds = MIHABDataset('./MIHAB_dataset/datasets_all', split='test', augment=False,
                      bbox_expand=2.0, window_step_ratio=0.5, load_flow=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False,
                                         num_workers=4, pin_memory=True)

    # 两个模型
    model_vis = SingleStreamI3D(num_classes=6, in_channels=3,
                                pretrained_path='./pretrained/pytorch-i3d/models/rgb_imagenet.pt').to(device)
    model_thr = SingleStreamI3D(num_classes=6, in_channels=3,
                                pretrained_path='./pretrained/pytorch-i3d/models/rgb_imagenet.pt').to(device)

    for ckpt_path, model, name in [(args.visible_ckpt, model_vis, 'visible'),
                                    (args.thermal_ckpt, model_thr, 'thermal')]:
        ckpt = torch.load(ckpt_path, map_location='cpu')
        sd = ckpt['model_state_dict']
        sd = {k.replace('module.', ''): v for k, v in sd.items()}
        model.load_state_dict(sd, strict=False)
        print(f'Loaded {name}: {ckpt_path} (epoch {ckpt.get("epoch","?")}, acc {ckpt.get("best_acc","?")})')

    model_vis.eval()
    model_thr.eval()

    tracker = MetricTracker(CLASS_NAMES)

    for batch in loader:
        labels = batch['label'].to(device)
        vis = batch['visible_rgb'].to(device)
        thr = batch['thermal_rgb'].to(device)

        logits_vis = model_vis(vis)
        logits_thr = model_thr(thr)

        # Score average (softmax → mean → argmax)
        prob_vis = torch.softmax(logits_vis, dim=1)
        prob_thr = torch.softmax(logits_thr, dim=1)
        prob_avg = (prob_vis + prob_thr) / 2.0

        tracker.update(prob_avg, labels)

    acc = tracker.accuracy()
    report = tracker.report()
    print(f'\nLate Fusion (Score Average) Accuracy: {acc:.4f} ({acc*100:.2f}%)')
    print(f'\n{report}')


if __name__ == '__main__':
    main()
