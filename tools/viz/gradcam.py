"""
改进的注意力可视化：基于 Grad-CAM 的类激活图

相比原版 visualize_cmdf.py 的改进：
  1. 使用 Grad-CAM（类激活图）代替原始 sigmoid attention
     → 反映"模型对该类别的决策依据在哪里"，而非中间层的 raw attention
  2. 分别对 Visible 和 Thermal 两条支路计算 CAM
     → 展示每个模态在决策中的贡献差异
  3. 展示多个时间步 (t=5, 15, 25)，显示时序关注点的迁移
  4. Per-sample 独立归一化 + 顶部 percentile cutoff
     → 避免整图红色，只突出真正重要区域
  5. 自动从每个类别选一个高置信度样本
     → 确保可视化覆盖所有类别且选到"代表性"样本

Usage:
  python tools/visualize_attention_v2.py \
    --config configs/cmdf/cmdf_final.yaml \
    --checkpoint checkpoints/cmdf/cmdf_final/best_model.pth \
    --output_dir results/cmdf_final/attention_v2 \
    --gpu 2
"""
import os
import sys
import yaml
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from data.mihab_dataset import MIHABDataset, CLASS_NAMES
from models.cmdf_net import CMDFNet, FE_LAYERS, CLS_LAYERS


class GradCAM3D:
    """对 3D I3D 特征图计算 Grad-CAM

    target_layer: 一个 nn.Module，取其输出的 activation 作为 CAM 对象
    forward_fn:   一个可调用，返回 (B, num_classes) logits
    """

    def __init__(self, model, target_layer_name='classifier.Mixed_5c'):
        self.model = model
        self.target_name = target_layer_name
        self._activations = None
        self._gradients = None

        # 找到目标层
        tgt = model
        for p in target_layer_name.split('.'):
            tgt = getattr(tgt, p) if not p.isdigit() else tgt[int(p)]
        self.target_layer = tgt

        # 注册 hook
        self.h_fwd = self.target_layer.register_forward_hook(self._save_activation)
        self.h_bwd = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self._activations = out

    def _save_gradient(self, module, grad_input, grad_output):
        self._gradients = grad_output[0]

    def compute(self, vis, thr, class_idx):
        """vis, thr: (1, 3, T, H, W) → CAM: (T', H', W') on target layer"""
        self.model.zero_grad()
        logits = self.model(vis, thr)  # (1, num_classes)
        score = logits[0, class_idx]
        score.backward(retain_graph=False)

        # GAP over spatial+temporal to get channel weights
        # gradients: (1, C, T, H, W) → weights: (1, C)
        weights = self._gradients.mean(dim=(2, 3, 4), keepdim=True)
        # weighted sum of activations: (1, C, T, H, W) → (1, T, H, W)
        cam = (weights * self._activations).sum(dim=1)
        cam = F.relu(cam)  # only positive contribution
        return cam.squeeze(0).detach()  # (T, H, W)

    def close(self):
        self.h_fwd.remove()
        self.h_bwd.remove()


class CMDFSingleBranch(torch.nn.Module):
    """包装 CMDFNet 以便对单一支路做 Grad-CAM

    mode='visible': 把 thermal 冻结为零输入，Grad-CAM 只响应 visible 特征
    mode='thermal': 反之
    mode='both':    正常双流
    """

    def __init__(self, cmdf_model, mode='both'):
        super().__init__()
        self.model = cmdf_model
        self.mode = mode

    def forward(self, vis, thr):
        if self.mode == 'visible':
            thr = torch.zeros_like(thr)
        elif self.mode == 'thermal':
            vis = torch.zeros_like(vis)
        return self.model(vis, thr)


def normalize_cam(cam, percentile=99):
    """Per-sample normalize + percentile clip for visualization"""
    cam_np = cam.cpu().numpy() if isinstance(cam, torch.Tensor) else cam
    lo = np.percentile(cam_np, 1)
    hi = np.percentile(cam_np, percentile)
    cam_np = np.clip((cam_np - lo) / (hi - lo + 1e-8), 0, 1)
    return cam_np


def denormalize_frame(frame_tensor):
    """(3, H, W) tensor [imagenet-normalized] → (H, W, 3) uint8"""
    frame = frame_tensor.cpu().numpy().transpose(1, 2, 0)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    frame = frame * std + mean
    return np.clip(frame, 0, 1)


def overlay_cam(frame_rgb, cam_2d, alpha=0.45, cmap='turbo'):
    """frame_rgb: (H, W, 3) [0,1], cam_2d: (H, W) [0,1] → overlay (H, W, 3)"""
    import matplotlib.cm as cm
    colormap = cm.get_cmap(cmap)
    cam_rgba = colormap(cam_2d)[:, :, :3]  # (H, W, 3)
    # 低值区域更透明：用 cam_2d 作为 blending weight 的一部分
    weight = alpha * cam_2d
    overlay = (1 - weight[..., None]) * frame_rgb + weight[..., None] * cam_rgba
    return np.clip(overlay, 0, 1)


def find_best_samples_per_class(model, dataset, device, n_per_class=1, max_scan=500):
    """对每个类别找置信度最高的一个正确预测样本"""
    from torch.utils.data import DataLoader
    model.eval()
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=2)
    # (sample_idx, confidence, true_label)
    candidates = {c: [] for c in range(len(CLASS_NAMES))}
    scanned = 0
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            vis = batch['visible_rgb'].to(device)
            thr = batch['thermal_rgb'].to(device)
            lbl = batch['label'].to(device)
            logits = model(vis, thr)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)
            for i in range(vis.size(0)):
                true = lbl[i].item()
                pred = preds[i].item()
                conf = probs[i, true].item()
                # 只收集预测正确的样本
                if pred == true:
                    global_idx = batch_idx * loader.batch_size + i
                    candidates[true].append((global_idx, conf))
                scanned += 1
            if scanned >= max_scan and all(len(v) >= n_per_class for v in candidates.values()):
                break

    # 每类取置信度最高的 n_per_class 个
    selected = {}
    for c, lst in candidates.items():
        lst.sort(key=lambda x: -x[1])
        selected[c] = lst[:n_per_class]
    return selected


def visualize_one_sample(model_vis_branch, model_thr_branch, sample, device,
                         class_idx, class_name, t_indices, output_path):
    """一个样本：三时间步 × (visible|thermal|vis-CAM|thr-CAM) 四路"""
    vis = sample['visible_rgb'].unsqueeze(0).to(device)
    thr = sample['thermal_rgb'].unsqueeze(0).to(device)
    T = vis.size(2)

    # 计算 visible 和 thermal 各自的 Grad-CAM（在 classifier 末端的 Mixed_5c）
    cam_vis_layer = GradCAM3D(model_vis_branch, target_layer_name='model.classifier.Mixed_5c')
    cam_vis = cam_vis_layer.compute(vis, thr, class_idx).cpu()  # (T', H', W')
    cam_vis_layer.close()

    cam_thr_layer = GradCAM3D(model_thr_branch, target_layer_name='model.classifier.Mixed_5c')
    cam_thr = cam_thr_layer.compute(vis, thr, class_idx).cpu()
    cam_thr_layer.close()

    # Upsample to input resolution (224)
    cam_vis_up = F.interpolate(cam_vis.unsqueeze(0).unsqueeze(0), size=(T, 224, 224),
                               mode='trilinear', align_corners=False).squeeze().numpy()
    cam_thr_up = F.interpolate(cam_thr.unsqueeze(0).unsqueeze(0), size=(T, 224, 224),
                               mode='trilinear', align_corners=False).squeeze().numpy()

    # Per-sample normalize
    cam_vis_up = normalize_cam(cam_vis_up, percentile=95)
    cam_thr_up = normalize_cam(cam_thr_up, percentile=95)

    # Plot: rows = time steps, cols = [Vis | Thr | Vis+CAM(vis) | Thr+CAM(thr)]
    n_rows = len(t_indices)
    fig, axes = plt.subplots(n_rows, 4, figsize=(14, 3.5 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    col_titles = ['Visible RGB', 'Thermal RGB',
                  f'Visible + CAM→{class_name}', f'Thermal + CAM→{class_name}']

    for i, t in enumerate(t_indices):
        frame_v = denormalize_frame(vis[0, :, t])
        frame_t = denormalize_frame(thr[0, :, t])

        axes[i, 0].imshow(frame_v); axes[i, 0].axis('off')
        axes[i, 1].imshow(frame_t); axes[i, 1].axis('off')
        axes[i, 2].imshow(overlay_cam(frame_v, cam_vis_up[t])); axes[i, 2].axis('off')
        axes[i, 3].imshow(overlay_cam(frame_t, cam_thr_up[t])); axes[i, 3].axis('off')

        if i == 0:
            for j, title in enumerate(col_titles):
                axes[i, j].set_title(title, fontsize=11)
        axes[i, 0].set_ylabel(f't={t}', rotation=0, ha='right', va='center', fontsize=10)

    plt.suptitle(f'Class: {class_name}  —  Grad-CAM at Mixed_5c', fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(output_path, dpi=130, bbox_inches='tight')
    plt.close()
    print(f"  Saved → {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--gpu', default='2')
    parser.add_argument('--frames', nargs='+', type=int, default=[5, 15, 25],
                        help='time indices to visualize')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Load dataset (test split)
    print("Loading test dataset...")
    test_ds = MIHABDataset(
        dataset_root=cfg['data']['dataset_root'],
        num_frames=cfg['data']['num_frames'],
        frame_stride=cfg['data']['frame_stride'],
        input_size=cfg['data']['input_size'],
        split='test', train_ratio=0.7, seed=42, augment=False,
        bbox_expand=cfg['data'].get('bbox_expand', 2.0),
        window_step_ratio=cfg['data'].get('window_step_ratio', 0.5),
        load_flow=False,
    )

    # Load model
    print(f"Loading model from {args.checkpoint}...")
    model = CMDFNet(cfg)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    sd = ckpt.get('model_state_dict', ckpt)
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    model = model.to(device).eval()

    # Wrap for per-branch Grad-CAM
    model_vis_branch = CMDFSingleBranch(model, mode='visible').to(device).eval()
    model_thr_branch = CMDFSingleBranch(model, mode='thermal').to(device).eval()

    # Find best samples per class
    print("Selecting high-confidence correct samples per class...")
    selected = find_best_samples_per_class(model, test_ds, device, n_per_class=1, max_scan=len(test_ds))
    for c in range(len(CLASS_NAMES)):
        if selected[c]:
            idx, conf = selected[c][0]
            print(f"  {CLASS_NAMES[c]:20s} → sample {idx} (confidence {conf*100:.1f}%)")
        else:
            print(f"  {CLASS_NAMES[c]:20s} → no correct sample found")

    # Generate visualizations
    print("\nGenerating Grad-CAM visualizations...")
    for c, lst in selected.items():
        if not lst:
            continue
        idx, conf = lst[0]
        sample = test_ds[idx]
        class_name = CLASS_NAMES[c]
        output_path = os.path.join(args.output_dir,
                                   f'gradcam_{c:02d}_{class_name}.png')
        visualize_one_sample(model_vis_branch, model_thr_branch,
                             sample, device, c, class_name,
                             args.frames, output_path)

    print(f"\nDone! All outputs → {args.output_dir}")


if __name__ == '__main__':
    main()
