r"""
Generate a PPT-ready baseline-input illustration using real MIHAB samples.

The figure covers:
  (a) Thermal Only
  (b) Visible Only
  (c) Early Fusion-Average
  (d) Early Fusion-Stack (6 channels)

Example:
  C:\Users\YYX\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe ^
    tools\dataset\make_baseline_input_figure.py ^
    --dataset_root "D:\CMDF-Net_release\CMDF-Net\MIHAB_dataset\datasets_all" ^
    --target_class Object_Unattended ^
    --output_path "D:\CMDF-Net_release\Paper\ch5_fig\baseline_input_forms_real.png"
"""
import argparse
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFilter, ImageFont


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

DEFAULT_FFMPEG = (
    r"E:\Edge__download\ffmpeg-2025-02-06-git-6da82b4485-full_build\ffmpeg-2025-02-06-git-6da82b4485-full_build\bin\ffmpeg.exe"
)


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
            records.append(
                (
                    int(parts[0]),
                    float(parts[2]),
                    float(parts[3]),
                    float(parts[4]),
                    float(parts[5]),
                )
            )
    return records


def find_video_dirs(dataset_root):
    out = []
    for root, _, files in os.walk(dataset_root):
        if "registered_visible.avi" in files and "resized_thermal.avi" in files:
            out.append(root)
    return sorted(out)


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


def load_font(size, bold=False):
    candidates = []
    if bold:
        candidates.extend(
            [
                r"C:\Windows\Fonts\arialbd.ttf",
                r"C:\Windows\Fonts\timesbd.ttf",
                r"C:\Windows\Fonts\calibrib.ttf",
            ]
        )
    else:
        candidates.extend(
            [
                r"C:\Windows\Fonts\arial.ttf",
                r"C:\Windows\Fonts\times.ttf",
                r"C:\Windows\Fonts\calibri.ttf",
            ]
        )
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def load_times_font(size, bold=False):
    candidates = [
        r"C:\Windows\Fonts\timesbd.ttf" if bold else r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\timesbi.ttf" if bold else r"C:\Windows\Fonts\timesi.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return load_font(size=size, bold=bold)


def extract_frame_with_ffmpeg(video_path, frame_id, out_path, ffmpeg_path):
    vf = f"select=eq(n\\,{frame_id})"
    cmd = [
        ffmpeg_path,
        "-y",
        "-i",
        video_path,
        "-vf",
        vf,
        "-frames:v",
        "1",
        out_path,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def load_frame(vdir, modality, frame_id, ffmpeg_path):
    frames_dir = os.path.join(vdir, f"frames_{modality}")
    frame_jpg = os.path.join(frames_dir, f"{frame_id:06d}.jpg")
    frame_png = os.path.join(frames_dir, f"{frame_id:06d}.png")
    if os.path.isdir(frames_dir):
        if os.path.exists(frame_jpg):
            return Image.open(frame_jpg).convert("RGB")
        if os.path.exists(frame_png):
            return Image.open(frame_png).convert("RGB")

    video_name = "registered_visible.avi" if modality == "visible" else "resized_thermal.avi"
    video_path = os.path.join(vdir, video_name)
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, f"{modality}_{frame_id:06d}.png")
        extract_frame_with_ffmpeg(video_path, frame_id, out_path, ffmpeg_path)
        return Image.open(out_path).convert("RGB")


def crop_frame(image, xtl, ytl, xbr, ybr, expand=2.0):
    w, h = image.size
    cx = (xtl + xbr) / 2.0
    cy = (ytl + ybr) / 2.0
    bw = (xbr - xtl) * expand
    bh = (ybr - ytl) * expand
    x1 = max(0, int(cx - bw / 2))
    y1 = max(0, int(cy - bh / 2))
    x2 = min(w, int(cx + bw / 2))
    y2 = min(h, int(cy + bh / 2))
    if x2 <= x1 or y2 <= y1:
        return image
    return image.crop((x1, y1, x2, y2))


def prepare_sample(dataset_root, target_class, input_size, expand, ffmpeg_path):
    sample = choose_sample(dataset_root, target_class)
    if sample is None:
        raise RuntimeError(f"No sample found for class: {target_class}")

    vdir, tracker_file, records = sample
    frame_id, xtl, ytl, xbr, ybr = records[len(records) // 2]

    visible = load_frame(vdir, "visible", frame_id, ffmpeg_path)
    thermal = load_frame(vdir, "thermal", frame_id, ffmpeg_path)

    visible = crop_frame(visible, xtl, ytl, xbr, ybr, expand).resize((input_size, input_size), Image.Resampling.BICUBIC)
    thermal = crop_frame(thermal, xtl, ytl, xbr, ybr, expand).resize((input_size, input_size), Image.Resampling.BICUBIC)
    averaged = Image.blend(visible, thermal, alpha=0.5)

    meta = {
        "video_dir": vdir,
        "tracker_file": tracker_file,
        "frame_id": frame_id,
        "target_class": target_class,
    }
    return visible, thermal, averaged, meta


def prepare_sample_native(dataset_root, target_class, expand, ffmpeg_path):
    sample = choose_sample(dataset_root, target_class)
    if sample is None:
        raise RuntimeError(f"No sample found for class: {target_class}")

    vdir, tracker_file, records = sample
    frame_id, xtl, ytl, xbr, ybr = records[len(records) // 2]

    visible = load_frame(vdir, "visible", frame_id, ffmpeg_path)
    thermal = load_frame(vdir, "thermal", frame_id, ffmpeg_path)

    visible = crop_frame(visible, xtl, ytl, xbr, ybr, expand)
    thermal = crop_frame(thermal, xtl, ytl, xbr, ybr, expand)
    averaged = Image.blend(visible, thermal, alpha=0.5)

    meta = {
        "video_dir": vdir,
        "tracker_file": tracker_file,
        "frame_id": frame_id,
        "target_class": target_class,
    }
    return visible, thermal, averaged, meta


def add_panel_frame(draw, box, line_color="#CCD4DD", width=3):
    draw.rounded_rectangle(box, radius=18, outline=line_color, width=width, fill="white")


def paste_contain(canvas, image, box, border="#C9D0D8"):
    x1, y1, x2, y2 = box
    target_w = x2 - x1
    target_h = y2 - y1
    img = image.copy()
    scale = min(target_w / max(1, img.width), target_h / max(1, img.height))
    new_w = max(1, int(round(img.width * scale)))
    new_h = max(1, int(round(img.height * scale)))
    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    px = x1 + (target_w - img.width) // 2
    py = y1 + (target_h - img.height) // 2
    canvas.paste(img, (px, py))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((px, py, px + img.width, py + img.height), outline=border, width=2)
    return px, py, img.width, img.height


def draw_centered_text(draw, x_center, y, text, font, fill, anchor="ma"):
    draw.text((x_center, y), text, font=font, fill=fill, anchor=anchor)


def paste_fit(canvas, image, box):
    x1, y1, x2, y2 = box
    target_w = max(1, x2 - x1)
    target_h = max(1, y2 - y1)
    img = image.copy()
    scale = min(target_w / max(1, img.width), target_h / max(1, img.height))
    new_w = max(1, int(round(img.width * scale)))
    new_h = max(1, int(round(img.height * scale)))
    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    px = x1 + (target_w - new_w) // 2
    py = y1 + (target_h - new_h) // 2
    canvas.paste(img, (px, py))
    return px, py, new_w, new_h


def make_shadowed_card(image, border_color, label_text, label_color, size=(178, 178)):
    base = Image.new("RGBA", (size[0] + 18, size[1] + 18), (255, 255, 255, 0))
    shadow = Image.new("RGBA", base.size, (255, 255, 255, 0))
    shadow_draw = ImageDraw.Draw(shadow)
    shadow_draw.rounded_rectangle((12, 12, size[0] + 12, size[1] + 12), radius=12, fill=(188, 198, 210, 110))
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=5))
    base.alpha_composite(shadow)

    card = Image.new("RGB", size, "white")
    img = image.copy().resize(size, Image.Resampling.LANCZOS)
    card.paste(img, (0, 0))
    border = ImageDraw.Draw(card)
    border.rounded_rectangle((1, 1, size[0] - 2, size[1] - 2), radius=10, outline=border_color, width=4)

    card_rgba = card.convert("RGBA")
    base.alpha_composite(card_rgba, dest=(0, 0))
    draw = ImageDraw.Draw(base)
    font = load_font(24, bold=True)
    draw.rounded_rectangle((12, 12, 64, 48), radius=10, fill=(255, 255, 255, 220), outline=border_color, width=2)
    draw.text((38, 30), label_text, font=font, fill=label_color, anchor="mm")
    return base


def channel_view(image, channel_index):
    arr = np.array(image)
    out = np.zeros_like(arr)
    out[..., channel_index] = arr[..., channel_index]
    return Image.fromarray(out)


def thermal_gray(image):
    gray = image.convert("L")
    return Image.merge("RGB", (gray, gray, gray))


def draw_arrow(draw, start, end, color="#90A4C4", width=4, head=14):
    draw.line((start, end), fill=color, width=width)
    sx, sy = start
    ex, ey = end
    dx = ex - sx
    dy = ey - sy
    length = max((dx * dx + dy * dy) ** 0.5, 1.0)
    ux = dx / length
    uy = dy / length
    left = (
        ex - ux * head - uy * head * 0.6,
        ey - uy * head + ux * head * 0.6,
    )
    right = (
        ex - ux * head + uy * head * 0.6,
        ey - uy * head - ux * head * 0.6,
    )
    draw.polygon([end, left, right], fill=color)


def make_plain_stack_card(image, tint=None, size=(96, 144)):
    img = image.copy().resize(size, Image.Resampling.LANCZOS).convert("RGB")
    if tint is not None:
        arr = np.array(img).astype(np.float32)
        tint_arr = np.array(ImageColor.getrgb(tint), dtype=np.float32)
        gray = arr.mean(axis=2, keepdims=True) / 255.0
        out = np.clip(gray * tint_arr, 0, 255).astype(np.uint8)
        img = Image.fromarray(out)
    return img


def tint_from_gray(image, color, size=(96, 144)):
    gray = np.array(image.convert("L").resize(size, Image.Resampling.LANCZOS)).astype(np.float32) / 255.0
    tint_arr = np.array(ImageColor.getrgb(color), dtype=np.float32)
    out = np.clip(gray[..., None] * tint_arr[None, None, :], 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def draw_polyline(draw, points, color="#B9C9EA", width=2):
    for p1, p2 in zip(points, points[1:]):
        draw.line((p1, p2), fill=color, width=width)


def draw_diagonal_bracket(draw, start, end, color="#B9C9EA", width=2, tick=12):
    draw.line((start, end), fill=color, width=width)
    sx, sy = start
    ex, ey = end
    dx = ex - sx
    dy = ey - sy
    length = max((dx * dx + dy * dy) ** 0.5, 1.0)
    px = -dy / length
    py = dx / length
    draw.line((sx - px * tick, sy - py * tick, sx + px * tick, sy + py * tick), fill=color, width=width)
    draw.line((ex - px * tick, ey - py * tick, ex + px * tick, ey + py * tick), fill=color, width=width)


def render_reference_figure(visible, thermal, averaged, meta, output_path, panel_order="visible_first"):
    W, H = 951, 751
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)

    caption_font = load_times_font(22, bold=False)
    small_font = load_times_font(17, bold=False)
    small_bold = load_times_font(17, bold=True)
    tiny_font = load_times_font(15, bold=False)

    if panel_order == "visible_first":
        left_main = visible
        center_main = thermal
        left_caption = "(a) Visible Only"
        center_caption = "(b) Thermal Only"
    else:
        left_main = thermal
        center_main = visible
        left_caption = "(a) Thermal Only"
        center_caption = "(b) Visible Only"

    # Top row: two direct-input panels plus averaging panel.
    left_box = (18, 30, 163, 275)
    center_box = (260, 30, 435, 275)
    c_thermal_box = (582, 4, 674, 126)
    c_visible_box = (582, 172, 674, 294)
    c_avg_box = (736, 82, 860, 266)

    paste_fit(canvas, left_main, left_box)
    paste_fit(canvas, center_main, center_box)
    paste_fit(canvas, thermal, c_thermal_box)
    paste_fit(canvas, visible, c_visible_box)
    paste_fit(canvas, averaged, c_avg_box)

    plus_center = (704, 154)
    circle_r = 18
    draw.ellipse(
        (plus_center[0] - circle_r, plus_center[1] - circle_r, plus_center[0] + circle_r, plus_center[1] + circle_r),
        outline="#4F77C8",
        width=2,
        fill="white",
    )
    draw.text(plus_center, "+", font=small_bold, fill="#4F77C8", anchor="mm")
    junction_x = 686
    line_y = 154
    draw_polyline(
        draw,
        [(c_thermal_box[2], 65), (junction_x, 65), (junction_x, line_y), (plus_center[0] - circle_r, line_y)],
        color="#B9C9EA",
        width=2,
    )
    draw_polyline(
        draw,
        [(c_visible_box[2], 233), (junction_x, 233), (junction_x, line_y), (plus_center[0] - circle_r, line_y)],
        color="#B9C9EA",
        width=2,
    )
    draw_arrow(draw, (plus_center[0] + circle_r, line_y), (c_avg_box[0] - 8, line_y), color="#B9C9EA", width=2, head=8)

    draw_centered_text(draw, (c_thermal_box[0] + c_thermal_box[2]) // 2 - 10, 132, "Thermal image", small_font, "#222222", anchor="mt")
    draw_centered_text(draw, (c_visible_box[0] + c_visible_box[2]) // 2 - 8, 300, "Visible image", small_font, "#222222", anchor="mt")
    draw_centered_text(draw, (c_avg_box[0] + c_avg_box[2]) // 2 + 2, 271, "Averaging multimodal image", tiny_font, "#222222", anchor="mt")

    draw_centered_text(draw, (left_box[0] + left_box[2]) // 2, 323, left_caption, caption_font, "#000000")
    draw_centered_text(draw, (center_box[0] + center_box[2]) // 2, 323, center_caption, caption_font, "#000000")
    draw_centered_text(draw, 706, 328, "(c) Early Fusion-Average", caption_font, "#000000")

    # Bottom row: a single centered stacking panel in the same visual language.
    stack_cards = [
        tint_from_gray(visible, "#7C0A02", size=(102, 154)),
        tint_from_gray(visible, "#0C7A20", size=(102, 154)),
        tint_from_gray(visible, "#143CB8", size=(102, 154)),
        make_plain_stack_card(thermal_gray(thermal), size=(102, 154)),
        make_plain_stack_card(thermal_gray(thermal), size=(102, 154)),
        make_plain_stack_card(thermal_gray(thermal), size=(102, 154)),
    ]

    stack_origin_x = 360
    stack_origin_y = 408
    dx = 36
    dy = 18
    for idx, card in enumerate(stack_cards):
        x = stack_origin_x + idx * dx
        y = stack_origin_y + idx * dy
        canvas.paste(card, (x, y))

    draw_centered_text(draw, 286, 568, "R-G-B channels", small_bold, "#333333")
    draw_centered_text(draw, 292, 635, "Thermal images", small_bold, "#333333")
    draw_centered_text(draw, W // 2, 710, "(d) Early Fusion-Stack", caption_font, "#000000")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    canvas.save(output_path)


def render_figure(
    visible,
    thermal,
    averaged,
    meta,
    output_path,
    layout="paper",
    panel_order="thermal_first",
    include_title=True,
    include_footer=True,
    title_text="Illustration of Baseline Input Forms with Real MIHAB Samples",
):
    if layout == "reference":
        render_reference_figure(visible, thermal, averaged, meta, output_path, panel_order=panel_order)
        return

    if layout == "ppt":
        W, H = 3200, 1800
    else:
        W, H = 3200, 1760
    canvas = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    if layout == "ppt":
        title_font = load_font(56, bold=True)
        panel_title_font = load_font(38, bold=True)
        sub_font = load_font(24, bold=False)
        tiny_font = load_font(21, bold=False)
        label_font = load_font(26, bold=True)
        pad_x = 42
        pad_y = 44 if not include_title else 132
        gap_x = 34
        gap_y = 42
        bottom_margin = 36 if not include_footer else 66
    else:
        title_font = load_font(60, bold=True)
        panel_title_font = load_font(42, bold=True)
        sub_font = load_font(26, bold=False)
        tiny_font = load_font(22, bold=False)
        label_font = load_font(28, bold=True)
        pad_x = 60
        pad_y = 160 if include_title else 56
        gap_x = 50
        gap_y = 60
        bottom_margin = 70 if include_footer else 38

    if include_title:
        draw_centered_text(draw, W // 2, 72, title_text, title_font, "#183153")

    panel_w = (W - 2 * pad_x - gap_x) // 2
    panel_h = (H - pad_y - bottom_margin - gap_y) // 2

    panels = {
        "a": (pad_x, pad_y, pad_x + panel_w, pad_y + panel_h),
        "b": (pad_x + panel_w + gap_x, pad_y, W - pad_x, pad_y + panel_h),
        "c": (pad_x, pad_y + panel_h + gap_y, pad_x + panel_w, H - bottom_margin),
        "d": (pad_x + panel_w + gap_x, pad_y + panel_h + gap_y, W - pad_x, H - bottom_margin),
    }

    panel_types = {
        "visible": ("Visible Only", "Single-stream I3D input"),
        "thermal": ("Thermal Only", "Single-stream I3D input"),
        "average": ("Early Fusion-Average", "Pixel-wise average of paired visible / thermal frames"),
        "stack": ("Early Fusion-Stack (6 channels)", "RGB + thermal-channel concatenation"),
    }
    if panel_order == "visible_first":
        panel_assignment = {"a": "visible", "b": "thermal", "c": "average", "d": "stack"}
    else:
        panel_assignment = {"a": "thermal", "b": "visible", "c": "average", "d": "stack"}

    content_boxes = {}

    for key, box in panels.items():
        add_panel_frame(draw, box)
        x1, y1, x2, y2 = box
        panel_type = panel_assignment[key]
        title, subtitle = panel_types[panel_type]
        draw.text((x1 + 32, y1 + 28), f"({key}) {title}", font=panel_title_font, fill="#111827")
        draw.text((x1 + 34, y1 + 82), subtitle, font=sub_font, fill="#6B7280")
        content_boxes[panel_type] = box

    # Direct single-stream inputs.
    direct_margin_x = 72 if layout == "ppt" else 120
    direct_margin_top = 122 if layout == "ppt" else 140
    direct_margin_bottom = 40 if layout == "ppt" else 80
    for panel_type, image in [("visible", visible), ("thermal", thermal)]:
        x1, y1, x2, y2 = content_boxes[panel_type]
        paste_contain(
            canvas,
            image,
            (x1 + direct_margin_x, y1 + direct_margin_top, x2 - direct_margin_x, y2 - direct_margin_bottom),
        )

    # Average fusion.
    x1, y1, x2, y2 = content_boxes["average"]
    small_box_w = 240
    small_box_h = 240
    if layout == "ppt":
        source_x = x1 + 74
        top_y = y1 + 156
        bottom_y = y1 + 404
        dest_x = x1 + 720
        dest_y = y1 + 276
    else:
        source_x = x1 + 90
        top_y = y1 + 165
        bottom_y = y1 + 430
        dest_x = x1 + 760
        dest_y = y1 + 300

    paste_contain(canvas, thermal, (source_x, top_y, source_x + small_box_w, top_y + small_box_h))
    paste_contain(canvas, visible, (source_x, bottom_y, source_x + small_box_w, bottom_y + small_box_h))
    draw.text((source_x + small_box_w // 2, top_y - 18), "Thermal", font=tiny_font, fill="#374151", anchor="mb")
    draw.text((source_x + small_box_w // 2, bottom_y - 18), "Visible", font=tiny_font, fill="#374151", anchor="mb")

    circle_center = (x1 + 555, y1 + 405)
    draw.ellipse(
        (
            circle_center[0] - 46,
            circle_center[1] - 46,
            circle_center[0] + 46,
            circle_center[1] + 46,
        ),
        fill="white",
        outline="#4B83D1",
        width=4,
    )
    draw.text(circle_center, "+", font=load_font(44, bold=True), fill="#4B83D1", anchor="mm")
    draw_arrow(draw, (source_x + small_box_w + 25, top_y + 120), (circle_center[0] - 60, circle_center[1] - 40))
    draw_arrow(draw, (source_x + small_box_w + 25, bottom_y + 120), (circle_center[0] - 60, circle_center[1] + 40))

    paste_contain(canvas, averaged, (dest_x, dest_y, dest_x + 280, dest_y + 280))
    draw_arrow(draw, (circle_center[0] + 60, circle_center[1]), (dest_x - 18, dest_y + 140))
    draw.text((dest_x + 140, dest_y + 305), "Averaged RGB image", font=tiny_font, fill="#374151", anchor="ma")

    # Stacked-channel illustration.
    x1, y1, x2, y2 = content_boxes["stack"]
    cards = [
        ("R", channel_view(visible, 0), "#D94B4B"),
        ("G", channel_view(visible, 1), "#2FA768"),
        ("B", channel_view(visible, 2), "#3B82F6"),
        ("T1", thermal_gray(thermal), "#6B7280"),
        ("T2", thermal_gray(thermal), "#9CA3AF"),
        ("T3", thermal_gray(thermal), "#C9CED6"),
    ]
    if layout == "ppt":
        start_x = x1 + 128
        start_y = y1 + 214
        dx = 88
        dy = 54
    else:
        start_x = x1 + 160
        start_y = y1 + 235
        dx = 95
        dy = 58
    for idx, (label, img, color) in enumerate(cards):
        card = make_shadowed_card(img, color, label, color)
        canvas.alpha_composite(card, dest=(start_x + idx * dx, start_y + idx * dy))

    draw.text((x1 + 340, y2 - 72), "RGB channels", font=label_font, fill="#374151", anchor="mm")
    draw.text((x1 + 955, y2 - 72), "Thermal replicated to 3 channels", font=label_font, fill="#374151", anchor="mm")
    draw.text((x1 + (x2 - x1) // 2, y1 + 142), "RGB + Thermal concatenation", font=label_font, fill="#111827", anchor="mm")

    if include_footer:
        footer = (
            f"Sample class: {meta['target_class']}   |   frame_id: {meta['frame_id']}   |   "
            f"{Path(meta['video_dir']).relative_to(Path(meta['video_dir']).parents[2])}"
        )
        draw_centered_text(draw, W // 2, H - 22, footer, tiny_font, "#6B7280")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    canvas.convert("RGB").save(output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", required=True)
    parser.add_argument("--target_class", default="Object_Unattended")
    parser.add_argument("--input_size", type=int, default=224)
    parser.add_argument("--expand", type=float, default=2.0)
    parser.add_argument("--ffmpeg_path", default=DEFAULT_FFMPEG)
    parser.add_argument("--layout", choices=["paper", "ppt", "reference"], default="paper")
    parser.add_argument("--panel_order", choices=["thermal_first", "visible_first"], default="thermal_first")
    parser.add_argument("--hide_title", action="store_true")
    parser.add_argument("--hide_footer", action="store_true")
    parser.add_argument("--title_text", default="Illustration of Baseline Input Forms with Real MIHAB Samples")
    parser.add_argument("--output_path", required=True)
    args = parser.parse_args()

    if args.layout == "reference":
        visible, thermal, averaged, meta = prepare_sample_native(
            dataset_root=args.dataset_root,
            target_class=args.target_class,
            expand=args.expand,
            ffmpeg_path=args.ffmpeg_path,
        )
    else:
        visible, thermal, averaged, meta = prepare_sample(
            dataset_root=args.dataset_root,
            target_class=args.target_class,
            input_size=args.input_size,
            expand=args.expand,
            ffmpeg_path=args.ffmpeg_path,
        )
    render_figure(
        visible,
        thermal,
        averaged,
        meta,
        args.output_path,
        layout=args.layout,
        panel_order=args.panel_order,
        include_title=not args.hide_title,
        include_footer=not args.hide_footer,
        title_text=args.title_text,
    )
    print(args.output_path)


if __name__ == "__main__":
    main()
