"""
预提取视频帧到磁盘，加速训练时的数据加载
将每个视频的所有帧提取为 jpg 文件，训练时直接读图片而非 seek 视频
"""
import os
import cv2
import argparse
from multiprocessing import Pool


def extract_video_frames(args):
    """提取单个视频的所有帧"""
    video_path, output_dir = args
    if not os.path.exists(video_path):
        return

    # 如果已经提取过且帧数足够，跳过
    if os.path.isdir(output_dir):
        existing = len([f for f in os.listdir(output_dir) if f.endswith('.jpg')])
        if existing > 100:
            return

    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        out_path = os.path.join(output_dir, f'{idx:06d}.jpg')
        cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        idx += 1
    cap.release()
    print(f"  {video_path} → {idx} frames")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_root', type=str, default='./MIHAB_dataset/datasets_all')
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()

    tasks = []
    for root, dirs, files in os.walk(args.dataset_root):
        if 'resized_thermal.avi' in files:
            tasks.append((
                os.path.join(root, 'resized_thermal.avi'),
                os.path.join(root, 'frames_thermal'),
            ))
        if 'registered_visible.avi' in files:
            tasks.append((
                os.path.join(root, 'registered_visible.avi'),
                os.path.join(root, 'frames_visible'),
            ))

    print(f"Extracting frames from {len(tasks)} videos with {args.workers} workers...")

    if args.workers > 1:
        with Pool(args.workers) as pool:
            pool.map(extract_video_frames, tasks)
    else:
        for t in tasks:
            extract_video_frames(t)

    print("Done!")


if __name__ == '__main__':
    main()
