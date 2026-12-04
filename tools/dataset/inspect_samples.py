"""
Sample inspection: dump frame grids for suspicious classes/codes to verify
the bbox-crop hypothesis and the Bk-class-merging guess.

Outputs to tools/inspection/<code>_<idx>.jpg
Each grid: 5 trackers x 6 frames per tracker (start/early/mid1/mid2/late/end)
"""
import os
import sys
import re
import cv2
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

DATASET_ROOT = './MIHAB_dataset/datasets_all'
OUT_DIR = './tools/inspection'
TRACKERS_PER_CODE = 5
FRAMES_PER_TRACKER = 6
THUMB_SIZE = 224

# Codes we want to inspect:
# - Oc, Ou: known weak classes; verify bbox content
# - Ba, Bw, Sb: candidates for the missing Bk class
# - Ob, Oe, Sl: merged-to-Normal codes; verify they really look "normal"
TARGET_CODES = ['Oc', 'Ou', 'Ba', 'Bw', 'Sb', 'Ob', 'Oe', 'Sl', 'Om']


def parse_anomaly_info(anomaly_path):
    mapping = {}
    with open(anomaly_path, 'r') as f:
        content = f.read().strip().replace('\r', '')
    for match in re.finditer(r'(tracker_\d+\.txt)\s*-\s*([A-Za-z]+)', content):
        mapping[match.group(1)] = match.group(2)
    return mapping


def parse_tracker(tracker_path):
    records = []
    with open(tracker_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            records.append((
                int(parts[0]),
                float(parts[2]), float(parts[3]),
                float(parts[4]), float(parts[5]),
            ))
    return records


def collect_trackers_by_code():
    """Returns {code: [(video_dir, tracker_file, label_text)]}"""
    by_code = defaultdict(list)
    for root, dirs, files in os.walk(DATASET_ROOT):
        if 'resized_thermal.avi' not in files:
            continue
        ann_path = os.path.join(root, 'anomaly_info.txt')
        if not os.path.exists(ann_path):
            continue
        mapping = parse_anomaly_info(ann_path)
        ann_dir = os.path.join(root, 'annotations')
        if not os.path.isdir(ann_dir):
            continue
        for tracker_file, code in mapping.items():
            if code in TARGET_CODES:
                tracker_path = os.path.join(ann_dir, tracker_file)
                if os.path.exists(tracker_path):
                    by_code[code].append((root, tracker_file))
    return by_code


def crop_frame(frame, xtl, ytl, xbr, ybr, expand=1.0):
    h, w = frame.shape[:2]
    cx = (xtl + xbr) / 2
    cy = (ytl + ybr) / 2
    bw = (xbr - xtl) * expand
    bh = (ybr - ytl) * expand
    x1 = max(0, int(cx - bw / 2))
    y1 = max(0, int(cy - bh / 2))
    x2 = min(w, int(cx + bw / 2))
    y2 = min(h, int(cy + bh / 2))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def make_grid(frames, label):
    """frames: list of (orig_full, crop1x, crop2x, crop3x) per frame_id; build a grid"""
    rows = []
    for orig, c1, c2, c3 in frames:
        thumbs = []
        for img, tag in [(orig, 'full'), (c1, '1x'), (c2, '2x'), (c3, '3x')]:
            if img is None or img.size == 0:
                t = np.zeros((THUMB_SIZE, THUMB_SIZE, 3), dtype=np.uint8)
            else:
                t = cv2.resize(img, (THUMB_SIZE, THUMB_SIZE))
            cv2.putText(t, tag, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            thumbs.append(t)
        rows.append(np.concatenate(thumbs, axis=1))
    grid = np.concatenate(rows, axis=0)
    # Banner
    banner = np.zeros((30, grid.shape[1], 3), dtype=np.uint8)
    cv2.putText(banner, label, (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return np.concatenate([banner, grid], axis=0)


def inspect_tracker(vdir, tracker_file, code, idx):
    tracker_path = os.path.join(vdir, 'annotations', tracker_file)
    records = parse_tracker(tracker_path)
    if len(records) < FRAMES_PER_TRACKER:
        return None

    # Pick FRAMES_PER_TRACKER evenly spaced frames
    indices = np.linspace(0, len(records) - 1, FRAMES_PER_TRACKER).astype(int)
    chosen = [records[i] for i in indices]

    # Load frames - prefer pre-extracted frames_visible (color, easier to read)
    frames_dir = os.path.join(vdir, 'frames_visible')
    use_dir = os.path.isdir(frames_dir)
    cap = None
    if not use_dir:
        cap = cv2.VideoCapture(os.path.join(vdir, 'registered_visible.avi'))

    grid_data = []
    for (fid, xtl, ytl, xbr, ybr) in chosen:
        if use_dir:
            fp = os.path.join(frames_dir, f'{fid:06d}.jpg')
            frame = cv2.imread(fp) if os.path.exists(fp) else None
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
            _, frame = cap.read()
        if frame is None:
            continue
        # Draw bbox on full frame
        full = frame.copy()
        cv2.rectangle(full, (int(xtl), int(ytl)), (int(xbr), int(ybr)), (0, 0, 255), 2)
        c1 = crop_frame(frame, xtl, ytl, xbr, ybr, 1.0)
        c2 = crop_frame(frame, xtl, ytl, xbr, ybr, 2.0)
        c3 = crop_frame(frame, xtl, ytl, xbr, ybr, 3.0)
        grid_data.append((full, c1, c2, c3))

    if cap:
        cap.release()

    if not grid_data:
        return None

    rel = os.path.relpath(vdir, DATASET_ROOT)
    label = f'[{code}] {rel} / {tracker_file}  ({len(records)} frames)'
    return make_grid(grid_data, label)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    by_code = collect_trackers_by_code()

    print('Trackers found per code:')
    for code in TARGET_CODES:
        print(f'  {code}: {len(by_code.get(code, []))}')
    print()

    summary_lines = []
    for code in TARGET_CODES:
        trackers = by_code.get(code, [])
        if not trackers:
            continue
        # Take first N trackers
        for i, (vdir, tf) in enumerate(trackers[:TRACKERS_PER_CODE]):
            grid = inspect_tracker(vdir, tf, code, i)
            if grid is None:
                continue
            out_path = os.path.join(OUT_DIR, f'{code}_{i:02d}.jpg')
            cv2.imwrite(out_path, grid, [cv2.IMWRITE_JPEG_QUALITY, 80])
            summary_lines.append(f'{code}  ->  {out_path}')

    print('\nGenerated:')
    for line in summary_lines:
        print(' ', line)


if __name__ == '__main__':
    main()
