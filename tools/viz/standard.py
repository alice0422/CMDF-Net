"""
CMDF-Net 可视化工具：混淆矩阵、t-SNE 特征、训练曲线、注意力图

Usage:
  python tools/visualize_cmdf.py \
    --config configs/cmdf/cmdf_final.yaml \
    --checkpoint checkpoints/cmdf/cmdf_final/best_model.pth \
    --log logs/f_cmdf_final.log \
    --output_dir results/cmdf_final \
    --gpu 2
"""
import os
import sys
import re
import copy
import yaml
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.manifold import TSNE

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from data.mihab_dataset import MIHABDataset, CLASS_NAMES
from models.cmdf_net import CMDFNet
from models.stfn_enhanced_stack import STFNEnhancedStack
from models.single_stream_i3d import SingleStreamI3D


# ---------- 模型构建 ----------

def build_model(cfg, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)

    # Prefer the architecture settings saved with the checkpoint to avoid
    # silent mismatches when the external YAML has drifted after training.
    build_cfg = copy.deepcopy(cfg)
    ckpt_cfg = ckpt.get('config') if isinstance(ckpt, dict) else None
    if isinstance(ckpt_cfg, dict):
        for section in ('model', 'fusion'):
            if isinstance(ckpt_cfg.get(section), dict):
                build_cfg.setdefault(section, {}).update(ckpt_cfg[section])
        if isinstance(ckpt_cfg.get('data'), dict) and 'num_classes' in ckpt_cfg['data']:
            build_cfg.setdefault('data', {})
            build_cfg['data']['num_classes'] = ckpt_cfg['data']['num_classes']

    kind = build_cfg['model'].get('kind', '')
    input_mode = build_cfg['model'].get('input_mode', 'visible')

    if kind == 'cmdf':
        model = CMDFNet(build_cfg)
    elif kind == 'enhanced_stack':
        model = STFNEnhancedStack(build_cfg)
    else:
        in_ch = {'visible': 3, 'thermal': 3, 'early_avg': 3, 'early_stack': 6,
                 'flow_visible': 2, 'flow_thermal': 2, 'flow_stack': 4}[input_mode]
        model = SingleStreamI3D(
            num_classes=build_cfg['data']['num_classes'],
            in_channels=in_ch,
            dropout=build_cfg['model'].get('dropout', 0.5),
            pretrained_path=build_cfg['model'].get('pretrained_rgb'),
        )

    sd = ckpt.get('model_state_dict', ckpt)
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    load_result = model.load_state_dict(sd, strict=False)
    missing = list(getattr(load_result, 'missing_keys', []))
    unexpected = list(getattr(load_result, 'unexpected_keys', []))
    if missing or unexpected:
        print(f"[load_state_dict] missing={len(missing)} unexpected={len(unexpected)}")
        if missing:
            print("  missing sample:", missing[:10])
        if unexpected:
            print("  unexpected sample:", unexpected[:10])
    return model.to(device).eval()


def build_input(batch, input_mode, device):
    rgb_v = batch['visible_rgb'].to(device)
    rgb_t = batch['thermal_rgb'].to(device)
    if input_mode == 'visible':
        return rgb_v
    elif input_mode == 'thermal':
        return rgb_t
    elif input_mode == 'early_avg':
        return (rgb_v + rgb_t) / 2.0
    elif input_mode == 'early_stack':
        return torch.cat([rgb_v, rgb_t], dim=1)
    elif input_mode == 'dual_rgb':
        return rgb_v, rgb_t
    elif input_mode in ('flow_visible',):
        return batch['flow_visible'].to(device)
    elif input_mode in ('flow_thermal',):
        return batch['flow_thermal'].to(device)
    raise ValueError(f"Unknown input mode: {input_mode}")


# ---------- 1. 混淆矩阵 ----------

@torch.no_grad()
def evaluate_and_get_predictions(model, loader, cfg, device, return_features=False):
    """运行推理，返回 (preds, labels, features?)"""
    input_mode = cfg['model'].get('input_mode', 'visible')
    kind = cfg['model'].get('kind', '')
    all_logits, all_labels, all_feats = [], [], []

    # Hook to extract pre-classifier features for t-SNE
    features = {}
    if return_features:
        if kind == 'cmdf':
            handle = model.fc.register_forward_hook(
                lambda m, i, o: features.update({'pre_fc': i[0].detach().cpu()}))
        elif kind == 'enhanced_stack':
            handle = model.fc.register_forward_hook(
                lambda m, i, o: features.update({'pre_fc': i[0].detach().cpu()}))
        else:
            handle = model.i3d.logits.register_forward_hook(
                lambda m, i, o: features.update({'pre_fc': i[0].detach().cpu().mean(dim=-1).flatten(1)}))

    for batch in loader:
        labels = batch['label'].to(device)
        x = build_input(batch, input_mode, device)
        if kind == 'cmdf':
            logits = model(*x)
        else:
            logits = model(x)
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())
        if return_features and 'pre_fc' in features:
            all_feats.append(features['pre_fc'].cpu())

    if return_features:
        handle.remove()

    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    preds = logits.argmax(dim=1)

    if return_features and all_feats:
        feats = torch.cat(all_feats, dim=0)
        return preds.numpy(), labels.numpy(), feats.numpy(), logits.numpy()
    return preds.numpy(), labels.numpy(), None, logits.numpy()


def plot_confusion_matrix(y_true, y_pred, class_names, output_path, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=axes[0])
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('True')
    axes[0].set_title(f'{title} (count)')

    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=axes[1])
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('True')
    axes[1].set_title(f'{title} (normalized)')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved confusion matrix → {output_path}")


# ---------- 2. t-SNE ----------

def plot_tsne(features, labels, class_names, output_path, title="t-SNE"):
    print(f"Computing t-SNE on {features.shape}...")
    try:
        tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42)
    except TypeError:
        tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42)
    embeddings = tsne.fit_transform(features)

    plt.figure(figsize=(10, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(class_names)))
    for c in range(len(class_names)):
        mask = labels == c
        plt.scatter(embeddings[mask, 0], embeddings[mask, 1],
                    c=[colors[c]], label=class_names[c], alpha=0.6, s=20)
    plt.legend(loc='best', fontsize=10)
    plt.title(title, fontsize=14)
    plt.xlabel('t-SNE dim 1')
    plt.ylabel('t-SNE dim 2')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved t-SNE → {output_path}")


# ---------- 3. 训练曲线 ----------

def plot_training_curve(log_path, output_path, title="Training Curve"):
    if not os.path.exists(log_path):
        print(f"  [skip] log file not found: {log_path}")
        return

    epochs, train_loss, train_acc, test_loss, test_acc = [], [], [], [], []
    pattern = re.compile(
        r'Epoch \[(\d+)/\d+\] train_loss=([\d.]+) train_acc=([\d.]+) \| '
        r'test_loss=([\d.]+) test_acc=([\d.]+)'
    )
    with open(log_path, 'r', encoding='utf-8') as f:
        for line in f:
            m = pattern.search(line)
            if m:
                epochs.append(int(m.group(1)))
                train_loss.append(float(m.group(2)))
                train_acc.append(float(m.group(3)))
                test_loss.append(float(m.group(4)))
                test_acc.append(float(m.group(5)))

    if not epochs:
        print(f"  [skip] no epochs parsed from {log_path}")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(epochs, train_loss, label='Train', color='blue')
    axes[0].plot(epochs, test_loss, label='Test', color='red')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss Curve')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, train_acc, label='Train', color='blue')
    axes[1].plot(epochs, test_acc, label='Test', color='red')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Accuracy Curve')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved training curve → {output_path}")


# ---------- 4. 注意力图（仅 CMDF 模型） ----------

@torch.no_grad()
def visualize_attention(model, loader, cfg, device, output_dir, max_samples=4):
    """从 CMDF 模型提取 CMFI 中的空间注意力图"""
    kind = cfg['model'].get('kind', '')
    if kind != 'cmdf':
        print("  [skip] attention visualization only for CMDF model")
        return
    if not hasattr(model.cmfi, 'csa_v2t'):
        print("  [skip] CMFI mode does not include spatial attention")
        return

    os.makedirs(output_dir, exist_ok=True)
    saved = 0

    # Hook to extract attention maps
    attn_v2t = []
    attn_t2v = []
    def hook_v2t(m, i, o):
        # o = x_target * sigmoid(...), we want the sigmoid(...) part
        # So compute it manually from inputs
        x_target, x_guide = i[0], i[1]
        avg_g = torch.mean(x_guide, dim=1, keepdim=True)
        max_g, _ = torch.max(x_guide, dim=1, keepdim=True)
        spatial_desc = torch.cat([avg_g, max_g], dim=1)
        a = torch.sigmoid(m.conv(spatial_desc))
        attn_v2t.append(a.detach().cpu())

    def hook_t2v(m, i, o):
        x_target, x_guide = i[0], i[1]
        avg_g = torch.mean(x_guide, dim=1, keepdim=True)
        max_g, _ = torch.max(x_guide, dim=1, keepdim=True)
        spatial_desc = torch.cat([avg_g, max_g], dim=1)
        a = torch.sigmoid(m.conv(spatial_desc))
        attn_t2v.append(a.detach().cpu())

    h1 = model.cmfi.csa_v2t.register_forward_hook(hook_v2t)
    h2 = model.cmfi.csa_t2v.register_forward_hook(hook_t2v)

    # 为了多样化展示，先收集每个类别的一个样本索引
    seen_classes = set()
    target_indices = []
    for idx in range(len(loader.dataset)):
        lbl = loader.dataset.samples[idx]['label']
        if lbl not in seen_classes:
            seen_classes.add(lbl)
            target_indices.append(idx)
        if len(seen_classes) >= max_samples:
            break

    # Iterate: load specific samples
    for tidx in target_indices:
        if saved >= max_samples:
            break
        attn_v2t.clear()
        attn_t2v.clear()

        sample = loader.dataset[tidx]
        rgb_v = sample['visible_rgb'].unsqueeze(0).to(device)
        rgb_t = sample['thermal_rgb'].unsqueeze(0).to(device)
        labels = torch.tensor([sample['label']])
        _ = model(rgb_v, rgb_t)

        if not attn_v2t:
            continue

        attn_vis = attn_v2t[0]  # (B, 1, T', H', W')
        attn_thr = attn_t2v[0]
        attn_vis_mean = attn_vis.mean(dim=2).squeeze(1)  # (B, H', W')
        attn_thr_mean = attn_thr.mean(dim=2).squeeze(1)

        for b in range(rgb_v.shape[0]):
            if saved >= max_samples:
                break
            label = CLASS_NAMES[labels[b].item()]
            # Get a representative frame (middle)
            frame_v = rgb_v[b, :, rgb_v.shape[2]//2].cpu().numpy().transpose(1, 2, 0)
            frame_t = rgb_t[b, :, rgb_t.shape[2]//2].cpu().numpy().transpose(1, 2, 0)
            # Denormalize
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            frame_v = np.clip(frame_v * std + mean, 0, 1)
            frame_t = np.clip(frame_t * std + mean, 0, 1)

            fig, axes = plt.subplots(2, 2, figsize=(10, 10))
            axes[0, 0].imshow(frame_v)
            axes[0, 0].set_title('Visible RGB')
            axes[0, 0].axis('off')

            axes[0, 1].imshow(frame_t)
            axes[0, 1].set_title('Thermal RGB')
            axes[0, 1].axis('off')

            axes[1, 0].imshow(frame_v)
            attn_v_resized = np.array(torch.nn.functional.interpolate(
                attn_vis_mean[b:b+1].unsqueeze(0), size=(224, 224), mode='bilinear'
            ).squeeze())
            axes[1, 0].imshow(attn_v_resized, cmap='jet', alpha=0.5)
            axes[1, 0].set_title('IR-guided spatial attention (on visible)')
            axes[1, 0].axis('off')

            axes[1, 1].imshow(frame_t)
            attn_t_resized = np.array(torch.nn.functional.interpolate(
                attn_thr_mean[b:b+1].unsqueeze(0), size=(224, 224), mode='bilinear'
            ).squeeze())
            axes[1, 1].imshow(attn_t_resized, cmap='jet', alpha=0.5)
            axes[1, 1].set_title('Visible-guided spatial attention (on thermal)')
            axes[1, 1].axis('off')

            plt.suptitle(f'Sample {saved+1} | Class: {label}')
            plt.tight_layout()
            output_path = os.path.join(output_dir, f'attention_{saved+1:02d}_{label}.png')
            plt.savefig(output_path, dpi=120, bbox_inches='tight')
            plt.close()
            print(f"Saved attention map → {output_path}")
            saved += 1

    h1.remove()
    h2.remove()


# ---------- Main ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--log', default=None, help='Training log for curve')
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--gpu', default='2')
    parser.add_argument('--num_workers', type=int, default=None)
    parser.add_argument('--no_tsne', action='store_true')
    parser.add_argument('--no_attn', action='store_true')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    # Test dataset (always standard split)
    print("Loading test dataset...")
    input_mode = cfg['model'].get('input_mode', 'visible')
    load_flow = input_mode in ('flow_visible', 'flow_thermal', 'flow_stack', 'dual')
    test_ds = MIHABDataset(
        dataset_root=cfg['data']['dataset_root'],
        num_frames=cfg['data']['num_frames'],
        frame_stride=cfg['data']['frame_stride'],
        input_size=cfg['data']['input_size'],
        split='test', train_ratio=0.7, seed=42, augment=False,
        bbox_expand=cfg['data'].get('bbox_expand', 2.0),
        window_step_ratio=cfg['data'].get('window_step_ratio', 0.5),
        load_flow=load_flow,
    )
    if args.num_workers is None:
        num_workers = 0 if os.name == 'nt' else 4
    else:
        num_workers = args.num_workers
    loader = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=num_workers)

    print(f"Loading model from {args.checkpoint}...")
    model = build_model(cfg, args.checkpoint, device)

    # 1. Confusion matrix + report
    print("\n=== Evaluating ===")
    preds, labels, feats, logits = evaluate_and_get_predictions(
        model, loader, cfg, device, return_features=not args.no_tsne)
    acc = (preds == labels).mean()
    print(f"Test accuracy: {acc*100:.2f}%")
    print("\n" + classification_report(labels, preds, target_names=CLASS_NAMES, digits=4))

    plot_confusion_matrix(
        labels, preds, CLASS_NAMES,
        os.path.join(args.output_dir, 'confusion_matrix.png'),
        title=f"CMDF-Net Confusion Matrix (Acc={acc*100:.2f}%)"
    )

    # Save report as text
    with open(os.path.join(args.output_dir, 'classification_report.txt'), 'w') as f:
        f.write(f"Test accuracy: {acc*100:.4f}%\n\n")
        f.write(classification_report(labels, preds, target_names=CLASS_NAMES, digits=4))

    # 2. t-SNE
    if not args.no_tsne and feats is not None:
        plot_tsne(feats, labels, CLASS_NAMES,
                  os.path.join(args.output_dir, 'tsne.png'),
                  title=f"t-SNE of Pre-classifier Features (Acc={acc*100:.2f}%)")

    # 3. Training curve
    if args.log:
        plot_training_curve(args.log,
                            os.path.join(args.output_dir, 'training_curve.png'),
                            title="Training Curve")

    # 4. Attention visualization
    if not args.no_attn:
        visualize_attention(model, loader, cfg, device,
                            os.path.join(args.output_dir, 'attention'),
                            max_samples=6)

    print(f"\n=== Done! All outputs in {args.output_dir} ===")


if __name__ == '__main__':
    main()
