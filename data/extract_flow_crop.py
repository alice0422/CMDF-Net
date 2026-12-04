"""
按 bbox 裁切后提取并缓存光流

流程：
1. 读取已裁切好的 224×224 RGB 帧（frames_thermal / frames_visible）
2. 按 tracker 的 bbox 信息确定帧范围
3. 对裁切后帧计算 Farneback 光流
4. 存储为 flow_thermal_crop / flow_visible_crop，文件名与帧 ID 对齐

存储规格：
  每帧 112×112×2ch float16 ≈ 50KB
  总计约 35万帧 × 50KB ≈ 17GB
"""
import os
import cv2
import re
import numpy as np
import argparse
from multiprocessing import Pool


FLOW_STORE_SIZE = 112   # 存储分辨率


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
            frame_id = int(parts[0])
            xtl, ytl, xbr, ybr = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            records.append((frame_id, xtl, ytl, xbr, ybr))
    return records


def process_video_dir(vdir):
    anomaly_path = os.path.join(vdir, 'anomaly_info.txt')
    if not os.path.exists(anomaly_path):
        return

    ann_dir = os.path.join(vdir, 'annotations')
    if not os.path.isdir(ann_dir):
        return

    for modality in ('thermal', 'visible'):
        frames_dir = os.path.join(vdir, f'frames_{modality}')
        flow_out_dir = os.path.join(vdir, f'flow_{modality}_crop')

        if not os.path.isdir(frames_dir):
            continue

        # 检查是否已提取完
        all_frames = sorted([f for f in os.listdir(frames_dir) if f.endswith('.jpg')])
        if not all_frames:
            continue
        expected = len(all_frames) - 1
        if os.path.isdir(flow_out_dir):
            existing = len([f for f in os.listdir(flow_out_dir) if f.endswith('.npy')])
            if existing >= expected * 0.95:
                # 检查是否是 TV-L1 提取的（值域更大，Farneback 提取的 max 通常 <0.6）
                sample_files = [f for f in os.listdir(flow_out_dir) if f.endswith('.npy')][:3]
                is_tvl1 = False
                for sf in sample_files:
                    arr = np.load(os.path.join(flow_out_dir, sf))
                    if arr.max() > 0.7:  # TV-L1 通常有更大的值
                        is_tvl1 = True
                        break
                if is_tvl1:
                    print(f'  [SKIP] {flow_out_dir} (TV-L1)', flush=True)
                    continue
                print(f'  [RE-EXTRACT] {flow_out_dir} (Farneback → TV-L1)', flush=True)

        os.makedirs(flow_out_dir, exist_ok=True)

        # 收集所有 tracker 的 bbox（frame_id → avg bbox，多个 tracker 取并集）
        tracker_map = parse_anomaly_info(anomaly_path)
        bbox_map = {}  # frame_id → (xtl, ytl, xbr, ybr)
        for tracker_file in tracker_map:
            tracker_path = os.path.join(ann_dir, tracker_file)
            if not os.path.exists(tracker_path):
                continue
            for (fid, xtl, ytl, xbr, ybr) in parse_tracker(tracker_path):
                if fid not in bbox_map:
                    bbox_map[fid] = (xtl, ytl, xbr, ybr)

        # 按帧序号顺序提取光流
        frame_ids = sorted([int(os.path.splitext(f)[0]) for f in all_frames])
        print(f'  Processing {flow_out_dir} ({len(frame_ids)} frames)', flush=True)

        # TV-L1 算法（与 I3D 预训练时一致）
        tvl1 = cv2.optflow.DualTVL1OpticalFlow_create()

        prev_gray = None
        for i, fid in enumerate(frame_ids):
            frame_path = os.path.join(frames_dir, f'{fid:06d}.jpg')
            frame = cv2.imread(frame_path)
            if frame is None:
                prev_gray = None
                continue

            # bbox 裁切
            h, w = frame.shape[:2]
            if fid in bbox_map:
                xtl, ytl, xbr, ybr = bbox_map[fid]
                x1, y1 = max(0, int(xtl)), max(0, int(ytl))
                x2, y2 = min(w, int(xbr)), min(h, int(ybr))
                if x2 > x1 and y2 > y1:
                    frame = frame[y1:y2, x1:x2]

            frame_resized = cv2.resize(frame, (FLOW_STORE_SIZE, FLOW_STORE_SIZE))
            curr_gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)

            if prev_gray is not None:
                flow = tvl1.calc(prev_gray, curr_gray, None)
                flow = np.clip(flow, -20, 20) / 20.0
                out_path = os.path.join(flow_out_dir, f'{fid:06d}.npy')
                np.save(out_path, flow.astype(np.float16))

            prev_gray = curr_gray

        print(f'  Done: {flow_out_dir}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_root', default='./MIHAB_dataset/datasets_all')
    parser.add_argument('--workers', type=int, default=60)
    args = parser.parse_args()

    video_dirs = []
    for root, dirs, files in os.walk(args.dataset_root):
        if 'resized_thermal.avi' in files and 'registered_visible.avi' in files:
            video_dirs.append(root)
    video_dirs = sorted(video_dirs)
    print(f'Found {len(video_dirs)} video dirs')

    with Pool(args.workers) as pool:
        pool.map(process_video_dir, video_dirs)

    print('All done!')


if __name__ == '__main__':
    main()
