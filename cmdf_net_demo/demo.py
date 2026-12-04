"""
CMDF-Net 双模态异常行为识别演示系统

功能：
  - 上传或选择红外 + 可见光视频
  - 自动提取帧、推理
  - 显示分类结果 + 概率分布柱状图

启动：
  python3 demo.py --gpu 0
  # 浏览器打开 http://localhost:7860
"""
import os
import sys
import cv2
import yaml
import torch
import numpy as np
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.cmdf_net import CMDFNet
from data.mihab_dataset import CLASS_NAMES

import gradio as gr


# 全局模型（启动时加载一次）
MODEL = None
DEVICE = None
CFG = None

# 默认配置
DEFAULT_CONFIG = 'configs/cmdf/cmdf_final.yaml'
DEFAULT_CKPT = 'checkpoints/cmdf/cmdf_final/best_model.pth'

# 类别中文显示名（用于结果展示）
CLASS_NAMES_ZH = {
    'Running': '奔跑 (Running)',
    'Fighting': '打架 (Fighting)',
    'Biking': '骑车 (Biking)',
    'Object_Carrying': '携带可疑物品 (Object Carrying)',
    'Object_Unattended': '遗留可疑物品 (Object Unattended)',
    'Normal': '正常 (Normal)',
}


def load_model(config_path, ckpt_path, gpu):
    """加载模型"""
    global MODEL, DEVICE, CFG

    if gpu is not None and gpu != '':
        os.environ['CUDA_VISIBLE_DEVICES'] = gpu
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with open(config_path, 'r', encoding='utf-8') as f:
        CFG = yaml.safe_load(f)

    # 演示场景：避免训练用的预训练 I3D 权重路径在 Win 上不存在导致加载失败
    CFG.setdefault('model', {})
    if not os.path.exists(CFG['model'].get('pretrained_rgb', '')):
        CFG['model']['pretrained_rgb'] = ''

    MODEL = CMDFNet(CFG).to(DEVICE)

    ckpt = torch.load(ckpt_path, map_location='cpu')
    sd = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    missing, unexpected = MODEL.load_state_dict(sd, strict=False)
    MODEL.eval()

    epoch = ckpt.get('epoch', '?') if isinstance(ckpt, dict) else '?'
    acc = ckpt.get('best_acc', '?') if isinstance(ckpt, dict) else '?'
    print(f'Model loaded: {ckpt_path}')
    print(f'  epoch={epoch}, best_acc={acc}, device={DEVICE}')
    if missing:
        print(f'  missing keys: {len(missing)}')
    if unexpected:
        print(f'  unexpected keys: {len(unexpected)}')


def extract_frames_from_video(video_path, num_frames=30, stride=2):
    """从视频中均匀采样帧"""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total <= 0:
        cap.release()
        return None

    needed = num_frames * stride
    if total >= needed:
        start = (total - needed) // 2
    else:
        start = 0
        stride = max(1, total // num_frames)

    frames = []
    for i in range(num_frames):
        idx = start + i * stride
        idx = min(idx, total - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            frame = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            frame = cv2.resize(frame, (224, 224))
        frames.append(frame)

    cap.release()
    return frames


def frames_to_tensor(frames):
    """list of (H,W,C) uint8 → (1, C, T, H, W) float32, ImageNet normalized"""
    arr = np.stack(frames).astype(np.float32) / 255.0  # (T, H, W, C)
    arr = arr.transpose(3, 0, 1, 2)  # (C, T, H, W)
    mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1, 1)
    arr = (arr - mean) / std
    return torch.from_numpy(arr).unsqueeze(0).float()  # (1, C, T, H, W)


def make_bar_plot(probs, class_names):
    """画概率分布柱状图（使用英文标签以避免缺少中文字体）"""
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ['#2196F3', '#F44336', '#4CAF50', '#FF9800', '#9C27B0', '#607D8B']
    bars = ax.barh(class_names, probs, color=colors[:len(class_names)])
    ax.set_xlim(0, 1)
    ax.set_xlabel('Probability')
    ax.set_title('Classification Probability Distribution')

    for bar, p in zip(bars, probs):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f'{p:.1%}', va='center', fontsize=11)

    plt.tight_layout()
    return fig


@torch.no_grad()
def predict(thermal_video, visible_video):
    """推理入口"""
    if MODEL is None:
        return "模型未加载", None

    if thermal_video is None or visible_video is None:
        return "请上传红外视频和可见光视频", None

    thermal_frames = extract_frames_from_video(thermal_video, num_frames=30, stride=2)
    visible_frames = extract_frames_from_video(visible_video, num_frames=30, stride=2)

    if thermal_frames is None or visible_frames is None:
        return "视频读取失败", None

    visible_tensor = frames_to_tensor(visible_frames).to(DEVICE)  # (1, 3, 30, 224, 224)
    thermal_tensor = frames_to_tensor(thermal_frames).to(DEVICE)

    # CMDF-Net forward: (vis, thr) → logits
    logits = MODEL(visible_tensor, thermal_tensor)  # (1, 6)
    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    pred_idx = int(probs.argmax())
    pred_label_en = CLASS_NAMES[pred_idx]
    pred_label = CLASS_NAMES_ZH.get(pred_label_en, pred_label_en)
    confidence = probs[pred_idx]

    result_text = (
        f"## 预测结果：{pred_label}\n\n"
        f"**置信度**：{confidence:.1%}\n\n"
        f"**推理设备**：{DEVICE}"
    )

    fig = make_bar_plot(probs, CLASS_NAMES)
    return result_text, fig


def build_demo():
    """构建 Gradio 界面"""

    # 找一些样例视频
    example_pairs = []
    candidate_roots = [
        './MIHAB数据集/datasets_all',
        './samples',
    ]
    for root_dir in candidate_roots:
        if not os.path.isdir(root_dir):
            continue
        for root, dirs, files in os.walk(root_dir):
            if 'resized_thermal.avi' in files and 'registered_visible.avi' in files:
                thermal = os.path.join(root, 'resized_thermal.avi')
                visible = os.path.join(root, 'registered_visible.avi')
                example_pairs.append([thermal, visible])
                if len(example_pairs) >= 5:
                    break
        if example_pairs:
            break

    with gr.Blocks(title="CMDF-Net 双模态异常行为识别系统") as demo:
        gr.Markdown("""
        # CMDF-Net — 红外-可见光双模态异常行为识别系统

        **Cross-Modal Dynamic Fusion Network with Shared I3D Backbone**

        上传同步采集的红外视频和可见光视频，系统将自动识别视频中的行为类型。

        支持 6 类行为：奔跑 (Running) | 打架 (Fighting) | 骑车 (Biking) |
        携带可疑物品 (Object Carrying) | 遗留可疑物品 (Object Unattended) | 正常 (Normal)
        """)

        with gr.Row():
            with gr.Column():
                thermal_input = gr.Video(label="红外视频 (Thermal)")
            with gr.Column():
                visible_input = gr.Video(label="可见光视频 (Visible)")

        predict_btn = gr.Button("开始识别", variant="primary", size="lg")

        with gr.Row():
            with gr.Column():
                result_output = gr.Markdown(label="识别结果")
            with gr.Column():
                plot_output = gr.Plot(label="概率分布")

        predict_btn.click(
            fn=predict,
            inputs=[thermal_input, visible_input],
            outputs=[result_output, plot_output],
        )

        if example_pairs:
            gr.Markdown("### 示例视频")
            gr.Examples(
                examples=example_pairs,
                inputs=[thermal_input, visible_input],
                label="点击加载示例",
            )

        gr.Markdown("""
        ---
        **模型信息**：CMDF-Net (Shared I3D + CMFI) | 参数量 12.74M | 测试 Top-1 准确率 87.41%

        **技术栈**：I3D (Kinetics pretrained) + CMFI (CCM + CSA + AGF) | 输入 30 帧 224×224 双模态视频
        """)

    return demo


def main():
    parser = argparse.ArgumentParser(description='CMDF-Net Demo')
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    parser.add_argument('--checkpoint', default=DEFAULT_CKPT)
    parser.add_argument('--gpu', default='0', help='GPU id, empty string for CPU')
    parser.add_argument('--port', type=int, default=7861)
    parser.add_argument('--share', action='store_true', help='Create public link')
    args = parser.parse_args()

    load_model(args.config, args.checkpoint, args.gpu)

    demo = build_demo()
    demo.launch(
        server_name='0.0.0.0',
        server_port=args.port,
        share=args.share,
        theme=gr.themes.Soft(),
    )


if __name__ == '__main__':
    main()
