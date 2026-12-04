"""
Generate a Chapter 3 scene overview figure for MIHAB.

Target figure style:
  Figure 3-2  MIHAB dataset examples from three scenes
  (left column: visible, right column: thermal)

Layout:
  3 rows x 2 columns
    - rows: Indoor / Outdoor / Park
    - cols: Visible / Thermal

Usage:
  python make_ch3_scene_supplement.py \
      --dataset_root "D:\\CMDF-Net_release\\CMDF-Net\\MIHAB_dataset\\datasets_all"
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

# Prefer visually representative classes for each scene.
SCENE_CLASS_PREFERENCES = {
    "Indoor": ["Fighting", "Running", "Object_Unattended", "Object_Carrying", "Normal"],
    "Outdoor": ["Biking", "Fighting", "Object_Carrying", "Running", "Normal"],
    "Park": ["Biking", "Running", "Fighting", "Object_Unattended", "Object_Carrying"],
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


def load_frame(vdir, modality, frame_id):
    frames_dir = os.path.join(vdir, f"frames_{modality}")
    if os.path.isdir(frames_dir):
        fp = os.path.join(frames_dir, f"{frame_id:06d}.jpg")
        if os.path.exists(fp):
            return cv2.imread(fp)

    video_name = "registered_visible.avi" if modality == "visible" else "resized_thermal.avi"
    cap = cv2.VideoCapture(os.path.join(vdir, video_name))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def choose_best_scene_sample(dataset_root, scene_name):
    """
    Pick one representative tracker for a scene.

    Preference order:
      1. preferred class for that scene
      2. longest tracker within that class
      3. fallback to any class if preferred classes are unavailable
    """
    candidates_by_class = {}

    for vdir in find_video_dirs(dataset_root):
        rel = os.path.relpath(vdir, dataset_root)
        top_scene = rel.split(os.sep)[0]
        if top_scene != scene_name:
            continue

        anomaly_path = os.path.join(vdir, "anomaly_info.txt")
        ann_dir = os.path.join(vdir, "annotations")
        if not os.path.exists(anomaly_path) or not os.path.isdir(ann_dir):
            continue

        mapping = parse_anomaly_info(anomaly_path)
        for tracker_file, code in mapping.items():
            class_name = CLASS_MAP.get(code)
            if class_name is None:
                continue
            tracker_path = os.path.join(ann_dir, tracker_file)
            if not os.path.exists(tracker_path):
                continue
            records = parse_tracker(tracker_path)
            if len(records) < 30:
                continue

            sample = {
                "video_dir": vdir,
                "tracker": tracker_file,
                "class_name": class_name,
                "records": records,
            }
            prev = candidates_by_class.get(class_name)
            if prev is None or len(records) > len(prev["records"]):
                candidates_by_class[class_name] = sample

    if not candidates_by_class:
        raise RuntimeError(f"No usable sample found for scene: {scene_name}")

    for class_name in SCENE_CLASS_PREFERENCES.get(scene_name, []):
        if class_name in candidates_by_class:
            return candidates_by_class[class_name]

    return max(candidates_by_class.values(), key=lambda x: len(x["records"]))


def to_rgb_fixed(img, size):
    width, height = size
    if img is None:
        img = np.zeros((height, width, 3), dtype=np.uint8)
    img = cv2.resize(img, (width, height))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def add_scene_row(fig, dataset_root, scene_name, row_index):
    sample = choose_best_scene_sample(dataset_root, scene_name)
    records = sample["records"]
    frame_id, _, _, _, _ = records[len(records) // 2]

    visible = load_frame(sample["video_dir"], "visible", frame_id)
    thermal = load_frame(sample["video_dir"], "thermal", frame_id)
    if visible is None or thermal is None:
        raise RuntimeError(f"Failed to load frames for scene: {scene_name}")

    visible_rgb = to_rgb_fixed(visible, size=(420, 260))
    thermal_rgb = to_rgb_fixed(thermal, size=(420, 260))

    left_margin = 0.12
    col_gap = 0.015
    panel_w = 0.37
    panel_h = 0.275
    top_start = 0.94
    row_gap = 0.008

    bottom = top_start - (row_index + 1) * panel_h - row_index * row_gap
    left_visible = left_margin
    left_thermal = left_margin + panel_w + col_gap

    ax_v = fig.add_axes([left_visible, bottom, panel_w, panel_h])
    ax_t = fig.add_axes([left_thermal, bottom, panel_w, panel_h])

    ax_v.imshow(visible_rgb, aspect="auto")
    ax_t.imshow(thermal_rgb, aspect="auto")
    ax_v.axis("off")
    ax_t.axis("off")

    row_center = bottom + panel_h / 2
    fig.text(
        0.07, row_center, scene_name,
        ha="center", va="center",
        fontsize=16, fontname="Times New Roman", weight="bold"
    )


def save_scene_overview(dataset_root, out_path):
    fig = plt.figure(figsize=(10.5, 8.1))
    fig.patch.set_facecolor("white")

    add_scene_row(fig, dataset_root, "Indoor", 0)
    add_scene_row(fig, dataset_root, "Outdoor", 1)
    add_scene_row(fig, dataset_root, "Park", 2)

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

    out_path = os.path.join(args.output_dir, "scene_examples_overview.png")
    save_scene_overview(args.dataset_root, out_path)
    print(f"Saved scene overview figure -> {out_path}")


if __name__ == "__main__":
    main()
