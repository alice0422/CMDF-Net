"""
视频级注意力可视化 (for paper appendix)

为每个类别生成一段 MP4：
  左右并列 4 路: [Visible RGB | Thermal RGB | Visible+CAM | Thermal+CAM]
  每帧叠加 6 类预测置信度条形图

输出示例：
  results/videos/video_01_Running.mp4   (30 帧 / ~3秒 @ 10fps)
  results/videos/video_02_Fighting.mp4
  ...

用途：
  - 论文 appendix 的补充材料
  - 展示模型在时序上的注意力迁移
  - 证明 CMDF 融合了两种模态（CAM 在 vis/thr 上不完全重合）

Usage:
  python tools/visualize_video.py \
    --config configs/cmdf/cmdf_final.yaml \
    --checkpoint checkpoints/cmdf/cmdf_final/best_model.pth \
    --output_dir results/videos \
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
# Use bundled ffmpeg from imageio-ffmpeg if system ffmpeg is unavailable
try:
    import imageio_ffmpeg
    matplotlib.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    pass
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from data.mihab_dataset import MIHABDataset, CLASS_NAMES
from models.cmdf_net import CMDFNet
# reuse helpers
from tools.viz.gradcam import (
    GradCAM3D, CMDFSingleBranch, normalize_cam, denormalize_frame,
    overlay_cam, find_best_samples_per_class
)


def generate_video_for_sample(model, model_vis_branch, model_thr_branch,
                              sample, device, class_idx, class_name,
                              output_path, fps=10):
    """生成一段视频可视化"""
    vis = sample['visible_rgb'].unsqueeze(0).to(device)
    thr = sample['thermal_rgb'].unsqueeze(0).to(device)
    T = vis.size(2)

    # 计算 CAM
    cam_vis_layer = GradCAM3D(model_vis_branch, target_layer_name='model.classifier.Mixed_5c')
    cam_vis = cam_vis_layer.compute(vis, thr, class_idx).cpu()
    cam_vis_layer.close()

    cam_thr_layer = GradCAM3D(model_thr_branch, target_layer_name='model.classifier.Mixed_5c')
    cam_thr = cam_thr_layer.compute(vis, thr, class_idx).cpu()
    cam_thr_layer.close()

    cam_vis_up = F.interpolate(cam_vis.unsqueeze(0).unsqueeze(0), size=(T, 224, 224),
                               mode='trilinear', align_corners=False).squeeze().numpy()
    cam_thr_up = F.interpolate(cam_thr.unsqueeze(0).unsqueeze(0), size=(T, 224, 224),
                               mode='trilinear', align_corners=False).squeeze().numpy()
    cam_vis_up = normalize_cam(cam_vis_up, percentile=95)
    cam_thr_up = normalize_cam(cam_thr_up, percentile=95)

    # 每帧的预测概率（用于条形图）
    # 我们也对每个单帧做一次 forward，但 I3D 需要完整 clip，
    # 所以直接用整个 clip 的单一概率就够了
    with torch.no_grad():
        logits = model(vis, thr)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    # 创建 figure
    fig = plt.figure(figsize=(14, 5))
    gs = fig.add_gridspec(2, 4, height_ratios=[3, 1], hspace=0.3)

    ax_vis = fig.add_subplot(gs[0, 0])
    ax_thr = fig.add_subplot(gs[0, 1])
    ax_cam_vis = fig.add_subplot(gs[0, 2])
    ax_cam_thr = fig.add_subplot(gs[0, 3])
    ax_bar = fig.add_subplot(gs[1, :])

    for a in (ax_vis, ax_thr, ax_cam_vis, ax_cam_thr):
        a.axis('off')

    ax_vis.set_title('Visible RGB', fontsize=10)
    ax_thr.set_title('Thermal RGB', fontsize=10)
    ax_cam_vis.set_title(f'Visible + CAM→{class_name}', fontsize=10)
    ax_cam_thr.set_title(f'Thermal + CAM→{class_name}', fontsize=10)

    colors = ['#2ecc71' if i == class_idx else '#95a5a6'
              for i in range(len(CLASS_NAMES))]
    bar_container = ax_bar.bar(CLASS_NAMES, probs, color=colors, edgecolor='black')
    ax_bar.set_ylim(0, 1.05)
    ax_bar.set_ylabel('Prob.', fontsize=10)
    ax_bar.set_title(f'Predicted: {CLASS_NAMES[np.argmax(probs)]} '
                     f'(conf={probs.max()*100:.1f}%) | True: {class_name}',
                     fontsize=10)
    for b, p in zip(bar_container, probs):
        ax_bar.text(b.get_x() + b.get_width()/2, b.get_height() + 0.02,
                    f'{p*100:.1f}%', ha='center', fontsize=8)

    # 初始化图像 handles
    im_vis = ax_vis.imshow(np.zeros((224, 224, 3)))
    im_thr = ax_thr.imshow(np.zeros((224, 224, 3)))
    im_cam_vis = ax_cam_vis.imshow(np.zeros((224, 224, 3)))
    im_cam_thr = ax_cam_thr.imshow(np.zeros((224, 224, 3)))
    frame_text = fig.text(0.5, 0.01, '', ha='center', fontsize=11, fontweight='bold')

    def update(t):
        frame_v = denormalize_frame(vis[0, :, t])
        frame_t = denormalize_frame(thr[0, :, t])
        im_vis.set_data(frame_v)
        im_thr.set_data(frame_t)
        im_cam_vis.set_data(overlay_cam(frame_v, cam_vis_up[t]))
        im_cam_thr.set_data(overlay_cam(frame_t, cam_thr_up[t]))
        frame_text.set_text(f'Frame {t+1}/{T}')
        return im_vis, im_thr, im_cam_vis, im_cam_thr, frame_text

    anim = FuncAnimation(fig, update, frames=T, interval=1000//fps, blit=False)

    # 尝试 mp4 → fallback gif
    try:
        writer = FFMpegWriter(fps=fps, bitrate=2000)
        anim.save(output_path, writer=writer)
    except Exception as e:
        print(f"  [WARN] mp4 save failed ({e}), falling back to gif")
        gif_path = output_path.replace('.mp4', '.gif')
        anim.save(gif_path, writer='pillow', fps=fps)
        output_path = gif_path

    plt.close(fig)
    print(f"  Saved → {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--gpu', default='2')
    parser.add_argument('--fps', type=int, default=10)
    parser.add_argument('--samples_per_class', type=int, default=1)
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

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

    print(f"Loading model from {args.checkpoint}...")
    model = CMDFNet(cfg)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    sd = ckpt.get('model_state_dict', ckpt)
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    model = model.to(device).eval()

    model_vis_branch = CMDFSingleBranch(model, mode='visible').to(device).eval()
    model_thr_branch = CMDFSingleBranch(model, mode='thermal').to(device).eval()

    print("Selecting samples per class...")
    selected = find_best_samples_per_class(
        model, test_ds, device,
        n_per_class=args.samples_per_class,
        max_scan=len(test_ds))

    print("\nGenerating videos...")
    for c, lst in selected.items():
        if not lst:
            continue
        for rank, (idx, conf) in enumerate(lst):
            sample = test_ds[idx]
            class_name = CLASS_NAMES[c]
            suffix = f'_{rank+1}' if args.samples_per_class > 1 else ''
            output_path = os.path.join(
                args.output_dir,
                f'video_{c:02d}_{class_name}{suffix}.mp4'
            )
            generate_video_for_sample(
                model, model_vis_branch, model_thr_branch,
                sample, device, c, class_name,
                output_path, fps=args.fps)

    print(f"\nDone! All videos → {args.output_dir}")


if __name__ == '__main__':
    main()
