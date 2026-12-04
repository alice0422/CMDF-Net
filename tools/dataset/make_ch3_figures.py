"""
Generate thesis-ready Chapter 3 figures for dataset processing.

Outputs:
  results/ch3_figs/
    pipeline_overview.png
    class_examples.png
    annotation_format.png
    sliding_window.png
    bbox_compare_Object_Carrying.png
    bbox_compare_Object_Unattended.png
    augmentation_demo.png

Usage:
  python make_ch3_figures.py --dataset_root "D:\\CMDF-Net_release\\CMDF-Net\\MIHAB_dataset\\datasets_all"
"""
import argparse
import os
import random
import re

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CLASS_MAP = {
    "Rn": "Running",
    "Fi": "Fighting",
    "Bk": "Biking",
    "Oc": "Object_Carrying",
    "Ou": "Object_Unattended",
    "No": "Normal",
    "Ob": "Biking",
    "Oe": "Biking",
    "Om": "Object_Carrying",
    "Ba": "Running",
    "Bw": "Running",
    "Sb": "Running",
    "Sl": "Normal",
}

CLASS_CODE = {
    "Running": "Rn",
    "Fighting": "Fi",
    "Biking": "Bk",
    "Object_Carrying": "Oc",
    "Object_Unattended": "Ou",
    "Normal": "No",
}


def parse_anomaly_info(path):
    mapping = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read().strip().replace("\r", "")
    for match in re.finditer(r"(tracker_\d+\.txt)\s*-\s*([A-Za-z]+)", content):
        mapping[match.group(1)] = match.group(2)
    return mapping


def parse_tracker(path):
    records = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            records.append((
                int(parts[0]),
                float(parts[2]),
                float(parts[3]),
                float(parts[4]),
                float(parts[5]),
            ))
    return records


def find_video_dirs(dataset_root):
    out = []
    for root, _, files in os.walk(dataset_root):
        if "registered_visible.avi" in files and "resized_thermal.avi" in files:
            out.append(root)
    return sorted(out)


def crop_frame(frame, xtl, ytl, xbr, ybr, expand=1.0):
    h, w = frame.shape[:2]
    cx = (xtl + xbr) / 2.0
    cy = (ytl + ybr) / 2.0
    bw = (xbr - xtl) * expand
    bh = (ybr - ytl) * expand
    x1 = max(0, int(cx - bw / 2))
    y1 = max(0, int(cy - bh / 2))
    x2 = min(w, int(cx + bw / 2))
    y2 = min(h, int(cy + bh / 2))
    if x2 <= x1 or y2 <= y1:
        return None, (x1, y1, x2, y2)
    return frame[y1:y2, x1:x2], (x1, y1, x2, y2)


def load_frame(vdir, modality, frame_id):
    frames_dir = os.path.join(vdir, f"frames_{modality}")
    if os.path.isdir(frames_dir):
        p = os.path.join(frames_dir, f"{frame_id:06d}.jpg")
        if os.path.exists(p):
            return cv2.imread(p)

    video_name = "registered_visible.avi" if modality == "visible" else "resized_thermal.avi"
    cap = cv2.VideoCapture(os.path.join(vdir, video_name))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def choose_sample(dataset_root, target_class):
    candidates = []
    for vdir in find_video_dirs(dataset_root):
        anomaly_path = os.path.join(vdir, "anomaly_info.txt")
        ann_dir = os.path.join(vdir, "annotations")
        if not os.path.exists(anomaly_path) or not os.path.isdir(ann_dir):
            continue
        mapping = parse_anomaly_info(anomaly_path)
        for tracker_file, code in mapping.items():
            if CLASS_MAP.get(code) != target_class:
                continue
            tracker_path = os.path.join(ann_dir, tracker_file)
            if not os.path.exists(tracker_path):
                continue
            records = parse_tracker(tracker_path)
            if len(records) >= 30:
                candidates.append((vdir, tracker_file, records))
    if not candidates:
        return None
    candidates.sort(key=lambda x: len(x[2]), reverse=True)
    return candidates[0]


def save_pipeline_overview(dataset_root, out_path):
    sample = choose_sample(dataset_root, "Object_Carrying")
    if sample is None:
        raise RuntimeError("No sample found for pipeline overview")

    vdir, _, records = sample
    frame_id, xtl, ytl, xbr, ybr = records[len(records) // 2]

    vis = load_frame(vdir, "visible", frame_id)
    thr = load_frame(vdir, "thermal", frame_id)
    if vis is None or thr is None:
        raise RuntimeError("Failed to load frames for pipeline overview")

    vis_full = cv2.resize(vis, (220, 150))
    thr_full = cv2.resize(thr, (220, 150))
    vis_crop, _ = crop_frame(vis, xtl, ytl, xbr, ybr, 2.0)
    thr_crop, _ = crop_frame(thr, xtl, ytl, xbr, ybr, 2.0)
    if vis_crop is None:
        vis_crop = vis
    if thr_crop is None:
        thr_crop = thr
    vis_crop = cv2.resize(vis_crop, (180, 150))
    thr_crop = cv2.resize(thr_crop, (180, 150))

    fig = plt.figure(figsize=(14.2, 4.6))
    gs = fig.add_gridspec(2, 6, height_ratios=[2.2, 0.9], wspace=0.16, hspace=0.10)

    imgs = [
        cv2.cvtColor(vis_full, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(thr_full, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(vis_crop, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(thr_crop, cv2.COLOR_BGR2RGB),
    ]
    titles = [
        "Visible frame",
        "Thermal frame",
        "Visible crop",
        "Thermal crop",
    ]

    for i in range(4):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(imgs[i])
        ax.set_title(titles[i], fontsize=10, pad=3, fontname="Times New Roman")
        ax.axis("off")

    ax5 = fig.add_subplot(gs[0, 4])
    ax5.axis("off")
    ax5.text(
        0.5, 0.55,
        "Sliding-window clips\n60-frame window\nsample every 2 frames\n30-frame input",
        ha="center", va="center", fontsize=10,
        fontname="Times New Roman",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#CBD5E1")
    )

    ax6 = fig.add_subplot(gs[0, 5])
    ax6.axis("off")
    ax6.text(
        0.5, 0.55,
        "Tensor construction\naugmentation\nnormalization",
        ha="center", va="center", fontsize=10,
        fontname="Times New Roman",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#CBD5E1")
    )

    axb = fig.add_subplot(gs[1, :])
    axb.axis("off")
    labels = [
        "Raw videos",
        "Frame extraction",
        "BBox crop",
        "Clip generation",
        "Tensor preprocessing",
    ]
    xs = [0.08, 0.28, 0.49, 0.71, 0.90]
    for x, label in zip(xs, labels):
        axb.text(x, 0.45, label, ha="center", va="center", fontsize=10, fontname="Times New Roman")
    for x1, x2 in zip(xs[:-1], xs[1:]):
        axb.annotate(
            "", xy=(x2 - 0.065, 0.45), xytext=(x1 + 0.065, 0.45),
            arrowprops=dict(arrowstyle="->", lw=1.4, color="#64748B")
        )

    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_class_examples(dataset_root, out_path):
    classes = ["Running", "Fighting", "Biking", "Object_Carrying", "Object_Unattended", "Normal"]

    # 无 ylabel，左边距缩小；行间距极小但不为 0
    cell_w, cell_h = 2.10, 1.65
    pad_l, pad_r   = 0.06, 0.06
    pad_t, pad_b   = 0.42, 0.06
    row_gap        = 0.07           # 两行之间留一丝细缝
    col_gap        = 0.02

    fig_w = pad_l + 6 * cell_w + 5 * col_gap + pad_r
    fig_h = pad_b + 2 * cell_h + row_gap + pad_t

    fig = plt.figure(figsize=(fig_w, fig_h))

    axes = []
    for row in range(2):
        for col in range(6):
            left   = (pad_l + col * (cell_w + col_gap)) / fig_w
            bottom = (pad_b + (1 - row) * (cell_h + row_gap)) / fig_h
            width  = cell_w / fig_w
            height = cell_h / fig_h
            ax = fig.add_axes([left, bottom, width, height])
            axes.append(ax)

    for col, cls in enumerate(classes):
        sample = choose_sample(dataset_root, cls)
        if sample is None:
            raise RuntimeError(f"No sample found for class: {cls}")
        vdir, _, records = sample
        frame_id, _, _, _, _ = records[len(records) // 2]

        vis = load_frame(vdir, "visible", frame_id)
        thr = load_frame(vdir, "thermal", frame_id)
        if vis is None or thr is None:
            raise RuntimeError(f"Failed to load class example for {cls}")

        vis_full = cv2.resize(vis, (220, 140))
        thr_full = cv2.resize(thr, (220, 140))

        ax_vis = axes[col]        # row 0: visible
        ax_thr = axes[6 + col]    # row 1: thermal

        ax_vis.imshow(cv2.cvtColor(vis_full, cv2.COLOR_BGR2RGB), aspect="auto")
        ax_thr.imshow(cv2.cvtColor(thr_full, cv2.COLOR_BGR2RGB), aspect="auto")
        ax_vis.axis("off")
        ax_thr.axis("off")

        ax_vis.set_title(CLASS_CODE[cls], fontsize=14, pad=5,
                         color="black", fontname="Times New Roman")

    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_annotation_format(dataset_root, out_path):
    sample = choose_sample(dataset_root, "Fighting")
    if sample is None:
        raise RuntimeError("No sample found for annotation format figure")
    vdir, tracker_file, _ = sample

    anomaly_path = os.path.join(vdir, "anomaly_info.txt")
    tracker_path = os.path.join(vdir, "annotations", tracker_file)

    mapping = parse_anomaly_info(anomaly_path)
    code = mapping.get(tracker_file, "Fi")
    final_cls = CLASS_MAP.get(code, code)

    with open(anomaly_path, "r", encoding="utf-8", errors="ignore") as f:
        anomaly_raw = f.read().replace("\r", "")
    with open(tracker_path, "r", encoding="utf-8", errors="ignore") as f:
        tracker_lines = [line.strip() for line in f if line.strip()][:5]

    anomaly_show = re.findall(r"(tracker_\d+\.txt\s*-\s*[A-Za-z]+)", anomaly_raw)
    anomaly_show = anomaly_show[:4] if anomaly_show else [anomaly_raw[:120]]

    fig = plt.figure(figsize=(12.6, 4.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.18)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axis("off")
    ax1.text(0.02, 0.94, "anomaly_info.txt", fontsize=12, fontname="Times New Roman", weight="bold")
    ax1.text(
        0.02, 0.82,
        "\n".join(anomaly_show),
        ha="left", va="top",
        fontsize=10,
        fontname="Consolas",
        bbox=dict(boxstyle="round,pad=0.40", facecolor="#F7F7F7", edgecolor="#C7CDD4")
    )

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis("off")
    ax2.text(0.02, 0.94, tracker_file, fontsize=12, fontname="Times New Roman", weight="bold")
    tracker_text = "frame_id action xtl ytl xbr ybr\n" + "\n".join(tracker_lines)
    ax2.text(
        0.02, 0.82,
        tracker_text,
        ha="left", va="top",
        fontsize=10,
        fontname="Consolas",
        bbox=dict(boxstyle="round,pad=0.40", facecolor="#F7F7F7", edgecolor="#C7CDD4")
    )

    fig.text(0.5, 0.10, "Mapping relation", ha="center", fontsize=10, fontname="Times New Roman")
    fig.text(
        0.5, 0.04,
        f"{tracker_file}  ->  {code}  ->  {final_cls}",
        ha="center",
        fontsize=11,
        fontname="Consolas"
    )

    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_sliding_window_figure(dataset_root, out_path):
    sample = choose_sample(dataset_root, "Running")
    if sample is None:
        raise RuntimeError("No sample found for sliding window figure")
    vdir, _, records = sample
    if len(records) < 90:
        raise RuntimeError("Need a tracker with at least 90 frames for sliding window figure")

    records = records[:90]
    n_show = 8
    indices = np.linspace(0, len(records) - 1, n_show).astype(int)

    thumbs = []
    for idx in indices:
        frame_id, xtl, ytl, xbr, ybr = records[idx]
        frame = load_frame(vdir, "visible", frame_id)
        if frame is None:
            continue
        crop, _ = crop_frame(frame, xtl, ytl, xbr, ybr, 2.0)
        if crop is None:
            crop = frame
        crop = cv2.resize(crop, (150, 110))
        thumbs.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

    # ── 用 add_axes 精确控制各行高度和间距，避免 gridspec hspace 均匀分配的问题 ──
    # 尺寸（英寸）
    fig_w   = 13.0
    pad_l   = 0.06          # 左边距（归一化后用）
    pad_r   = 0.008
    pad_b   = 0.13          # 底部留给 xlabel
    pad_t   = 0.02          # 顶部
    gap_img_bar = 0.025     # 图片行与 Test 行之间的间距（归一化）
    gap_bar_bar = 0.06      # Test 行与 Train 行之间的间距（归一化），留足空间防重叠
    h_bar   = 0.175         # 每个横轴行高度（归一化）
    h_img   = 1.0 - pad_t - gap_img_bar - 2 * h_bar - gap_bar_bar - pad_b  # 图片行占剩余

    fig = plt.figure(figsize=(fig_w, 6.2))

    # ── 图片行（8 个小图，等宽排列）──
    n = len(thumbs)
    img_w = (1.0 - pad_l - pad_r) / n
    bottom_img = pad_b + 2 * h_bar + gap_bar_bar + gap_img_bar
    for i, img in enumerate(thumbs):
        ax = fig.add_axes([pad_l + i * img_w, bottom_img, img_w, h_img])
        ax.imshow(img, aspect="auto")
        ax.set_title(f"t{i+1}", fontsize=14, pad=4, fontname="Times New Roman")
        ax.axis("off")

    # ── Test 横轴行（紧贴图片下方）──
    bottom_test = pad_b + h_bar + gap_bar_bar
    ax_test = fig.add_axes([pad_l, bottom_test, 1.0 - pad_l - pad_r, h_bar])
    ax_test.set_xlim(0, 90)
    ax_test.set_ylim(0, 1.55)
    for sp in ["top", "right", "left"]:
        ax_test.spines[sp].set_visible(False)
    ax_test.set_yticks([])
    ax_test.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax_test.tick_params(axis="x", labelsize=13, pad=2)
    for lab in ax_test.get_xticklabels():
        lab.set_fontname("Times New Roman")
    ax_test.text(45, 1.40, "Test", ha="center", va="center", fontsize=14, fontname="Times New Roman")
    ax_test.add_patch(plt.Rectangle((0,  0.88), 60, 0.22, color="#5B6F8C"))
    ax_test.add_patch(plt.Rectangle((30, 0.26), 60, 0.22, color="#A7B0BA"))
    ax_test.text(1,  1.14, "Window 1: 0–59",  fontsize=13, color="#334155", fontname="Times New Roman")
    ax_test.text(31, 0.50, "Window 2: 30–89", fontsize=13, color="#4B5563", fontname="Times New Roman")

    # ── Train 横轴行（Test 下方，有足够间距不重叠）──
    bottom_train = pad_b
    ax_train = fig.add_axes([pad_l, bottom_train, 1.0 - pad_l - pad_r, h_bar])
    ax_train.set_xlim(0, 90)
    ax_train.set_ylim(0, 1.55)
    for sp in ["top", "right", "left"]:
        ax_train.spines[sp].set_visible(False)
    ax_train.set_yticks([])
    ax_train.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax_train.tick_params(axis="x", labelsize=13, pad=2)
    for lab in ax_train.get_xticklabels():
        lab.set_fontname("Times New Roman")
    ax_train.text(45, 1.40, "Train", ha="center", va="center", fontsize=14, fontname="Times New Roman")
    ax_train.set_xlabel("Frame index along one tracker", fontsize=14, labelpad=4, fontname="Times New Roman")
    ax_train.add_patch(plt.Rectangle((0,  0.88), 60, 0.22, color="#6F8C74"))
    ax_train.add_patch(plt.Rectangle((15, 0.26), 60, 0.22, color="#B7C4B7"))
    ax_train.text(1,  1.14, "Window 1: 0–59",  fontsize=13, color="#334155", fontname="Times New Roman")
    ax_train.text(16, 0.50, "Window 2: 15–74", fontsize=13, color="#4B5563", fontname="Times New Roman")

    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_bbox_compare(dataset_root, target_class, out_path):
    sample = choose_sample(dataset_root, target_class)
    if sample is None:
        raise RuntimeError(f"No sample found for class: {target_class}")
    vdir, _, records = sample
    record = records[len(records) // 2]
    frame_id, xtl, ytl, xbr, ybr = record

    vis = load_frame(vdir, "visible", frame_id)
    thr = load_frame(vdir, "thermal", frame_id)
    if vis is None or thr is None:
        raise RuntimeError(f"Failed to load frames for {target_class}")

    # ── 在全帧上画框 ──
    vis_full = vis.copy()
    thr_full = thr.copy()
    cv2.rectangle(vis_full, (int(xtl), int(ytl)), (int(xbr), int(ybr)), (0, 0, 255), 2)
    cv2.rectangle(thr_full, (int(xtl), int(ytl)), (int(xbr), int(ybr)), (0, 0, 255), 2)

    vis_1x, box_1x = crop_frame(vis, xtl, ytl, xbr, ybr, 1.0)
    vis_2x, box_2x = crop_frame(vis, xtl, ytl, xbr, ybr, 2.0)
    thr_1x, _      = crop_frame(thr, xtl, ytl, xbr, ybr, 1.0)
    thr_2x, _      = crop_frame(thr, xtl, ytl, xbr, ybr, 2.0)

    # 把 2x 扩展框也画在全帧上（绿色）
    cv2.rectangle(vis_full, (box_2x[0], box_2x[1]), (box_2x[2], box_2x[3]), (0, 255, 0), 2)
    cv2.rectangle(thr_full, (box_2x[0], box_2x[1]), (box_2x[2], box_2x[3]), (0, 255, 0), 2)

    # ── 关键修复：所有 panel 统一 resize 到完全相同的像素尺寸 ──
    # 这样 matplotlib 的 axes 展示时不会因内容大小不同而产生拉伸错位
    PANEL_W, PANEL_H = 280, 210   # 4:3 比例，与原视频一致

    def to_rgb_fixed(img):
        if img is None:
            img = np.zeros((PANEL_H, PANEL_W, 3), dtype=np.uint8)
        return cv2.cvtColor(cv2.resize(img, (PANEL_W, PANEL_H)), cv2.COLOR_BGR2RGB)

    panels = [
        to_rgb_fixed(vis_full), to_rgb_fixed(vis_1x), to_rgb_fixed(vis_2x),
        to_rgb_fixed(thr_full), to_rgb_fixed(thr_1x), to_rgb_fixed(thr_2x),
    ]
    titles = [
        "Visible + bbox", "Visible crop (1\u00d7)", "Visible crop (2\u00d7)",
        "Thermal + bbox", "Thermal crop (1\u00d7)", "Thermal crop (2\u00d7)",
    ]

    # ── 用英寸精确定位各 axes，保证三列等宽、间距完全对称 ──
    cell_w, cell_h = 2.8, 2.3        # 每格宽/高（英寸）
    pad_l, pad_r   = 0.30, 0.22      # 左右外边距
    pad_t, pad_b   = 0.60, 0.22      # 上（含总标题）、下外边距
    col_gap        = 0.18            # 列间距（英寸）
    row_gap        = 0.44            # 行间距（英寸），足够放标题

    fig_w = pad_l + 3 * cell_w + 2 * col_gap + pad_r
    fig_h = pad_b + 2 * cell_h + row_gap + pad_t

    fig = plt.figure(figsize=(fig_w, fig_h))

    axes = []
    for row in range(2):
        for col in range(3):
            left   = (pad_l + col * (cell_w + col_gap)) / fig_w
            bottom = (pad_b + (1 - row) * (cell_h + row_gap)) / fig_h
            width  = cell_w / fig_w
            height = cell_h / fig_h
            ax = fig.add_axes([left, bottom, width, height])
            axes.append(ax)

    for ax, img, title in zip(axes, panels, titles):
        ax.imshow(img, aspect="auto")
        # pad=8 让标题与图像之间有足够间距，不再紧贴
        ax.set_title(title, fontsize=10, pad=8,
                     color="black", fontname="Times New Roman")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#BBBBBB")

    # 总标题：y 坐标基于 fig_h 计算，确保位置稳定
    title_y = 1.0 - (0.12 / fig_h)
    fig.suptitle(
        target_class.replace("_", " "),
        fontsize=13, y=title_y,
        fontname="Times New Roman"
    )

    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_augmentation_demo(dataset_root, out_path):
    sample = choose_sample(dataset_root, "Running")
    if sample is None:
        raise RuntimeError("No sample found for augmentation demo")
    vdir, _, records = sample
    frame_id, xtl, ytl, xbr, ybr = records[len(records) // 3]

    vis = load_frame(vdir, "visible", frame_id)
    thr = load_frame(vdir, "thermal", frame_id)
    if vis is None or thr is None:
        raise RuntimeError("Failed to load augmentation demo frames")

    vis_crop, _ = crop_frame(vis, xtl, ytl, xbr, ybr, 2.0)
    thr_crop, _ = crop_frame(thr, xtl, ytl, xbr, ybr, 2.0)
    if vis_crop is None:
        vis_crop = vis
    if thr_crop is None:
        thr_crop = thr
    vis_crop = cv2.resize(vis_crop, (224, 224))
    thr_crop = cv2.resize(thr_crop, (224, 224))

    vis_flip = cv2.flip(vis_crop, 1)
    thr_flip = cv2.flip(thr_crop, 1)
    vis_bright = np.clip(vis_crop.astype(np.float32) * 1.2, 0, 255).astype(np.uint8)
    thr_bright = np.clip(thr_crop.astype(np.float32) * 1.1, 0, 255).astype(np.uint8)

    panels = [
        vis_crop, vis_flip, vis_bright,
        thr_crop, thr_flip, thr_bright,
    ]
    titles = [
        "Visible original", "Visible h-flip", "Visible brightness",
        "Thermal original", "Thermal h-flip", "Thermal brightness",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.4))
    for ax, img, title in zip(axes.flat, panels, titles):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)
        ax.set_title(title, fontsize=10, pad=6, fontname="Times New Roman")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", default="./MIHAB_dataset/datasets_all")
    ap.add_argument("--output_dir", default="results/ch3_figs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    save_pipeline_overview(args.dataset_root, os.path.join(args.output_dir, "pipeline_overview.png"))
    save_class_examples(args.dataset_root, os.path.join(args.output_dir, "class_examples.png"))
    save_annotation_format(args.dataset_root, os.path.join(args.output_dir, "annotation_format.png"))
    save_sliding_window_figure(args.dataset_root, os.path.join(args.output_dir, "sliding_window.png"))
    save_bbox_compare(args.dataset_root, "Object_Carrying", os.path.join(args.output_dir, "bbox_compare_Object_Carrying.png"))
    save_bbox_compare(args.dataset_root, "Object_Unattended", os.path.join(args.output_dir, "bbox_compare_Object_Unattended.png"))
    save_augmentation_demo(args.dataset_root, os.path.join(args.output_dir, "augmentation_demo.png"))
    print(f"Saved Chapter 3 figures -> {args.output_dir}")


if __name__ == "__main__":
    main()