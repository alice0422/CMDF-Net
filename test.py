"""STFN 测试脚本"""
import os
import sys
import yaml
import argparse
import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(__file__))
from models.stfn import STFN
from data.mihab_dataset import MIHABDataset, CLASS_NAMES
from losses.focal_loss import FocalLoss
from utils.metrics import MetricTracker


@torch.no_grad()
def test(model, loader, device, zero_flow=False):
    model.eval()
    tracker = MetricTracker(CLASS_NAMES)
    all_embeddings = []
    all_labels = []

    for batch in loader:
        thermal_rgb = batch['thermal_rgb'].to(device)
        visible_rgb = batch['visible_rgb'].to(device)
        labels = batch['label'].to(device)

        if zero_flow:
            b, c, t, h, w = thermal_rgb.shape
            flow_thermal = torch.zeros(b, 2, t, h, w, device=device)
            flow_visible = torch.zeros(b, 2, t, h, w, device=device)
        else:
            flow_thermal = batch['flow_thermal'].to(device)
            flow_visible = batch['flow_visible'].to(device)

        logits_fus, _, _, z_rgb, _ = model(
            thermal_rgb, visible_rgb, flow_thermal, flow_visible
        )
        tracker.update(logits_fus, labels)
        all_embeddings.append(z_rgb.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    acc = tracker.accuracy()
    report = tracker.report()
    cm = tracker.confusion_mat()
    embeddings = np.concatenate(all_embeddings, axis=0)
    labels_arr = np.array(all_labels)

    return acc, report, cm, embeddings, labels_arr


def plot_confusion_matrix(cm, class_names, save_path):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved to {save_path}")


def plot_tsne(embeddings, labels, class_names, save_path):
    from sklearn.manifold import TSNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(labels)-1))
    coords = tsne.fit_transform(embeddings)

    plt.figure(figsize=(10, 8))
    for i, name in enumerate(class_names):
        mask = labels == i
        if mask.sum() > 0:
            plt.scatter(coords[mask, 0], coords[mask, 1], label=name, alpha=0.7, s=20)
    plt.legend()
    plt.title('t-SNE Feature Visualization')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"t-SNE plot saved to {save_path}")


def plot_training_curve(log_path, save_path):
    """从训练日志解析并绘制 loss/accuracy 曲线"""
    import re
    epochs, train_loss, train_acc, test_loss, test_acc = [], [], [], [], []
    pattern = r'Epoch \[(\d+)/\d+\] train_loss=([\d.]+) train_acc=([\d.]+) \| test_loss=([\d.]+) test_acc=([\d.]+)'
    with open(log_path, 'r') as f:
        for line in f:
            m = re.search(pattern, line)
            if m:
                epochs.append(int(m.group(1)))
                train_loss.append(float(m.group(2)))
                train_acc.append(float(m.group(3)))
                test_loss.append(float(m.group(4)))
                test_acc.append(float(m.group(5)))

    if not epochs:
        print("No epoch data found in log.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, train_loss, label='Train Loss', color='royalblue')
    ax1.plot(epochs, test_loss, label='Test Loss', color='tomato')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss Curve')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, [a * 100 for a in train_acc], label='Train Acc', color='royalblue')
    ax2.plot(epochs, [a * 100 for a in test_acc], label='Test Acc', color='tomato')
    best_epoch = epochs[test_acc.index(max(test_acc))]
    best_acc = max(test_acc) * 100
    ax2.axhline(best_acc, color='gray', linestyle='--', alpha=0.5,
                label=f'Best Test {best_acc:.1f}% (ep{best_epoch})')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Accuracy Curve')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Training curve saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(description='STFN Testing')
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--gpu', type=str, default='2')
    parser.add_argument('--output_dir', type=str, default='./results')
    parser.add_argument('--log', type=str, default=None,
                        help='训练日志路径，用于绘制 loss/accuracy 曲线')
    parser.add_argument('--zero_flow', action='store_true',
                        help='使用零光流（用于测试 RGB-only 阶段的 checkpoint）')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    os.makedirs(args.output_dir, exist_ok=True)

    # 数据集
    test_dataset = MIHABDataset(
        dataset_root=cfg['data']['dataset_root'],
        num_frames=cfg['data']['num_frames'],
        frame_stride=cfg['data']['frame_stride'],
        input_size=cfg['data']['input_size'],
        split='test',
        augment=False,
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=cfg['train']['batch_size'],
        shuffle=False, num_workers=4, pin_memory=True,
    )

    # 模型
    model = STFN(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    # 处理 DataParallel 保存的权重
    state_dict = ckpt['model_state_dict']
    new_state = {}
    for k, v in state_dict.items():
        new_state[k.replace('module.', '')] = v
    model.load_state_dict(new_state, strict=False)
    print(f"Loaded checkpoint: {args.checkpoint} (epoch {ckpt.get('epoch', '?')})")

    # 测试
    acc, report, cm, embeddings, labels = test(model, test_loader, device,
                                               zero_flow=args.zero_flow)

    print(f"\nTest Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print(f"\nClassification Report:\n{report}")

    # 可视化
    plot_confusion_matrix(cm, CLASS_NAMES, os.path.join(args.output_dir, 'confusion_matrix.png'))
    if len(labels) > 5:
        plot_tsne(embeddings, labels, CLASS_NAMES, os.path.join(args.output_dir, 'tsne.png'))
    if args.log and os.path.exists(args.log):
        plot_training_curve(args.log, os.path.join(args.output_dir, 'training_curve.png'))


if __name__ == '__main__':
    main()
