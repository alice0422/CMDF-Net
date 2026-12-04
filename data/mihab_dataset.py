"""
MIHAB 数据集加载器

数据集结构：
  datasets_all/
    Indoor|Outdoor/
      Breaching|Fighting|Running|Sneaking|Suspicious_Objects/
        子场景/
          video_N/
            resized_thermal.avi    ← 红外视频 (1024x768, 30fps)
            registered_visible.avi ← 可见光视频 (1024x768, 30fps)
            annotations.xml        ← CVAT 格式标注
            anomaly_info.txt       ← "tracker_N.txt - 行为代号"
            annotations/
              tracker_N.txt        ← 每帧 bbox: frame_id action xtl ytl xbr ybr
    Park/
      场景名/
        (同上结构，但无 video_N 子目录)

行为代号映射：
  Rn=Running, Fi=Fighting, Bk=Biking, Oc=Object_Carrying,
  Ou=Object_Unattended, No=Normal, Ba=Breaching(→映射到Rn或No视情况)
"""
import os
import cv2
import random
import numpy as np
import torch
from torch.utils.data import Dataset


# 行为代号 → 类别索引
#
# 6 类（与 MFF 论文 / 任务书一致）：Rn, Fi, Bk, Oc, Ou, No
#
# 关键修正（v2）：
#   - 旧代码把 Ob/Oe 归并到 Normal，但 sample inspection (tools/inspect_samples.py)
#     证明 Ob/Oe 实际是 Biker：4 个专属 `Outdoor/Suspicious_Objects/Biker/` 场景全用
#     Ob 代号，Park/Biker_&_Bag_left_unattended 也是。这就是论文里的 Bk 类。
#   - 旧代码 num_classes=5（缺 Bk），现在恢复为 6 类。
ACTION_MAP = {
    'Rn': 0,  # Running
    'Fi': 1,  # Fighting
    'Bk': 2,  # Biking / Skateboarding
    'Oc': 3,  # Object Carrying
    'Ou': 4,  # Object Unattended
    'No': 5,  # Normal
    # === 别名（同语义不同写法）===
    'Ob': 2,  # Biker → Bk  (was → No, INCORRECT)
    'Oe': 2,  # Biker variant → Bk  (was → No, INCORRECT)
    'Om': 3,  # Object Moving → Object Carrying
    # === 保守归并（运动模式相近）===
    'Ba': 0,  # Breaching restricted area → Running
    'Bw': 0,  # Breaching wrong direction → Running
    'Sb': 0,  # Sneaking breaking doors → Running
    'Sl': 5,  # Sneaking loitering → Normal
}

CLASS_NAMES = ['Running', 'Fighting', 'Biking', 'Object_Carrying', 'Object_Unattended', 'Normal']


def parse_anomaly_info(anomaly_path):
    """
    解析 anomaly_info.txt，返回 {tracker_filename: action_code}
    格式可能是: "tracker_1.txt - Fitracker_2.txt - Rn"（多条粘连无换行）
    用正则拆分
    """
    import re
    mapping = {}
    with open(anomaly_path, 'r') as f:
        content = f.read().strip().replace('\r', '')

    # 用正则匹配所有 "tracker_N.txt - CODE" 模式
    pattern = r'(tracker_\d+\.txt)\s*-\s*([A-Za-z]+)'
    for match in re.finditer(pattern, content):
        tracker_file = match.group(1)
        action = match.group(2)
        mapping[tracker_file] = action
    return mapping


def parse_tracker(tracker_path):
    """
    解析 tracker_N.txt，返回帧级别的 bbox 列表
    格式: frame_id action xtl ytl xbr ybr
    Returns: list of (frame_id, action, xtl, ytl, xbr, ybr)
    """
    records = []
    with open(tracker_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            frame_id = int(parts[0])
            action = parts[1]
            xtl, ytl, xbr, ybr = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            records.append((frame_id, action, xtl, ytl, xbr, ybr))
    return records


def find_video_dirs(dataset_root):
    """
    遍历数据集，找到所有包含视频的目录
    返回: list of (video_dir_path, scene_type)
    """
    video_dirs = []
    for root, dirs, files in os.walk(dataset_root):
        # 判断是否是视频目录：包含 resized_thermal.avi 和 registered_visible.avi
        if 'resized_thermal.avi' in files and 'registered_visible.avi' in files:
            video_dirs.append(root)
    return sorted(video_dirs)


class MIHABDataset(Dataset):
    """
    MIHAB 数据集

    按照 MFF 论文的方式：
    1. 从每个 tracker 中提取连续 60 帧的片段
    2. stride=2 采样得到 30 帧
    3. 每帧用 bbox 裁剪出人物区域
    4. resize 到 224x224
    """

    def __init__(self, dataset_root, num_frames=30, frame_stride=2, input_size=224,
                 split='train', train_ratio=0.7, seed=42, augment=True,
                 bbox_expand=2.0, window_step_ratio=0.5, load_flow=True,
                 cross_scene_ratio=0.0):
        """
        Args:
            bbox_expand: 多放大 bbox（围绕中心），1.0=原始 bbox，2.0=面积扩 4 倍。
                         默认 2.0：解决 1x crop 太紧导致 Oc/Ou 看不到上下文物品的问题
                         （inspection 验证：1x 看不到包，2x 才能看到周围环境）。
            window_step_ratio: 滑窗步长占窗口大小的比例。
                               0.5=50% 重叠（旧默认，metrics 偏乐观）；
                               1.0=不重叠（更诚实的 metrics）。
            load_flow: 是否加载光流。基线实验（单流 I3D）设为 False 可省 IO。
        """
        super().__init__()
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        self.input_size = input_size
        self.split = split
        self.augment = augment and (split == 'train')
        self.bbox_expand = bbox_expand
        self.window_step_ratio = window_step_ratio
        self.load_flow = load_flow

        # 收集所有样本
        self.samples = []  # list of dict
        video_dirs = find_video_dirs(dataset_root)

        for vdir in video_dirs:
            anomaly_path = os.path.join(vdir, 'anomaly_info.txt')
            if not os.path.exists(anomaly_path):
                continue
            tracker_map = parse_anomaly_info(anomaly_path)
            ann_dir = os.path.join(vdir, 'annotations')
            if not os.path.isdir(ann_dir):
                continue

            for tracker_file, action_code in tracker_map.items():
                if action_code not in ACTION_MAP:
                    continue  # 跳过未知行为（如 Ba）
                tracker_path = os.path.join(ann_dir, tracker_file)
                if not os.path.exists(tracker_path):
                    continue
                records = parse_tracker(tracker_path)
                if len(records) < num_frames * frame_stride:
                    continue  # 太短的 tracker 跳过

                label = ACTION_MAP[action_code]
                # 按 60 帧窗口滑动切片，步长由 window_step_ratio 控制
                window_size = num_frames * frame_stride  # 60
                step = max(1, int(window_size * self.window_step_ratio))
                for start_idx in range(0, len(records) - window_size + 1, step):
                    segment = records[start_idx:start_idx + window_size:frame_stride]
                    self.samples.append({
                        'video_dir': vdir,
                        'segment': segment,  # 30 个 (frame_id, action, bbox)
                        'label': label,
                        'action_code': action_code,
                    })

        # 按视频目录分 train/test（同一视频的片段不跨 split）
        random.seed(seed)
        unique_vdirs = sorted(set(s['video_dir'] for s in self.samples))
        random.shuffle(unique_vdirs)
        n_train = int(len(unique_vdirs) * train_ratio)
        if split == 'train':
            valid_vdirs = set(unique_vdirs[:n_train])
            # Cross-scene augmentation: sample additional held-out scenes for diversity
            if cross_scene_ratio > 0:
                held_vdirs = unique_vdirs[n_train:]
                n_extra = max(1, int(len(held_vdirs) * cross_scene_ratio))
                valid_vdirs = valid_vdirs | set(held_vdirs[:n_extra])
        else:
            valid_vdirs = set(unique_vdirs[n_train:])
        self.samples = [s for s in self.samples if s['video_dir'] in valid_vdirs]

        # 统计（按归并后的类别显示）
        from collections import Counter
        label_counts = Counter(s['label'] for s in self.samples)
        print(f"[MIHAB {split}] {len(self.samples)} samples from {len(valid_vdirs)} videos")
        dist_str = {CLASS_NAMES[k]: v for k, v in sorted(label_counts.items())}
        print(f"  Class distribution: {dist_str}")

    def __len__(self):
        return len(self.samples)

    def get_labels(self):
        """返回所有样本的标签列表，用于构建 WeightedRandomSampler"""
        return [s['label'] for s in self.samples]

    def __getitem__(self, idx):
        sample = self.samples[idx]
        vdir = sample['video_dir']
        segment = sample['segment']
        label = sample['label']

        thermal_dir = os.path.join(vdir, 'frames_thermal')
        visible_dir = os.path.join(vdir, 'frames_visible')
        use_frames_dir = os.path.isdir(thermal_dir) and os.path.isdir(visible_dir)

        if not use_frames_dir:
            cap_t = cv2.VideoCapture(os.path.join(vdir, 'resized_thermal.avi'))
            cap_v = cv2.VideoCapture(os.path.join(vdir, 'registered_visible.avi'))

        thermal_frames = []
        visible_frames = []

        for (frame_id, action, xtl, ytl, xbr, ybr) in segment:
            if use_frames_dir:
                t_path = os.path.join(thermal_dir, f'{frame_id:06d}.jpg')
                v_path = os.path.join(visible_dir, f'{frame_id:06d}.jpg')
                frame_t = cv2.imread(t_path) if os.path.exists(t_path) else None
                frame_v = cv2.imread(v_path) if os.path.exists(v_path) else None
            else:
                cap_t.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
                _, frame_t = cap_t.read()
                cap_v.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
                _, frame_v = cap_v.read()

            if frame_t is None or frame_v is None:
                frame_t = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
                frame_v = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
            else:
                h, w = frame_t.shape[:2]
                # bbox 围绕中心放大 bbox_expand 倍（修复 1x crop 太紧问题）
                cx = (xtl + xbr) / 2
                cy = (ytl + ybr) / 2
                bw = (xbr - xtl) * self.bbox_expand
                bh = (ybr - ytl) * self.bbox_expand
                x1 = max(0, int(cx - bw / 2))
                y1 = max(0, int(cy - bh / 2))
                x2 = min(w, int(cx + bw / 2))
                y2 = min(h, int(cy + bh / 2))
                if x2 > x1 and y2 > y1:
                    frame_t = frame_t[y1:y2, x1:x2]
                    frame_v = frame_v[y1:y2, x1:x2]
                frame_t = cv2.resize(frame_t, (self.input_size, self.input_size))
                frame_v = cv2.resize(frame_v, (self.input_size, self.input_size))

            thermal_frames.append(frame_t)
            visible_frames.append(frame_v)

        if not use_frames_dir:
            cap_t.release()
            cap_v.release()

        # 转 tensor（RGB 流）
        thermal_tensor = self._to_tensor(thermal_frames)
        visible_tensor = self._to_tensor(visible_frames)

        # 光流（基线实验可关闭以省 IO）
        if self.load_flow:
            flow_t_dir = os.path.join(vdir, 'flow_thermal_crop')
            flow_v_dir = os.path.join(vdir, 'flow_visible_crop')
            use_cached_flow = os.path.isdir(flow_t_dir) and os.path.isdir(flow_v_dir)
            if use_cached_flow:
                flow_t_frames = self._load_flow(segment, flow_t_dir)
                flow_v_frames = self._load_flow(segment, flow_v_dir)
            else:
                flow_t_frames = self._compute_flow(thermal_frames)
                flow_v_frames = self._compute_flow(visible_frames)
            ft_arr = np.stack(flow_t_frames, axis=0).transpose(3, 0, 1, 2).astype(np.float32)
            fv_arr = np.stack(flow_v_frames, axis=0).transpose(3, 0, 1, 2).astype(np.float32)
            flow_t_tensor = torch.from_numpy(ft_arr)
            flow_v_tensor = torch.from_numpy(fv_arr)
        else:
            # 占位 zeros，模型若不用就不会触碰
            flow_t_tensor = torch.zeros(2, self.num_frames, self.input_size, self.input_size)
            flow_v_tensor = torch.zeros(2, self.num_frames, self.input_size, self.input_size)

        # 数据增强
        if self.augment:
            thermal_tensor, visible_tensor, flow_t_tensor, flow_v_tensor = self._augment(
                thermal_tensor, visible_tensor, flow_t_tensor, flow_v_tensor
            )

        # ImageNet 归一化（仅 RGB）
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)
        thermal_tensor = (thermal_tensor - mean) / std
        visible_tensor = (visible_tensor - mean) / std

        return {
            'thermal_rgb': thermal_tensor,
            'visible_rgb': visible_tensor,
            'flow_thermal': flow_t_tensor,
            'flow_visible': flow_v_tensor,
            'label': torch.tensor(label, dtype=torch.long),
        }

    def _load_flow(self, segment, flow_dir):
        """从缓存目录加载光流，resize 到 input_size"""
        flows = []
        for i, (frame_id, action, xtl, ytl, xbr, ybr) in enumerate(segment):
            # 当前帧光流是与前一帧之间的，文件名用当前帧 ID
            npy_path = os.path.join(flow_dir, f'{frame_id:06d}.npy')
            if os.path.exists(npy_path):
                flow = np.load(npy_path).astype(np.float32)  # (112, 112, 2)
                flow = cv2.resize(flow, (self.input_size, self.input_size))
            else:
                flow = np.zeros((self.input_size, self.input_size, 2), dtype=np.float32)
            flows.append(flow)
        return flows

    def _compute_flow(self, frames):
        """对已裁切的帧序列计算 Farneback 光流，返回 T 个 (H, W, 2) 数组"""
        flows = []
        T = len(frames)
        for i in range(T):
            if i == 0:
                # 第一帧用第二帧的光流（复制）
                prev = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
                curr = cv2.cvtColor(frames[1] if T > 1 else frames[0], cv2.COLOR_BGR2GRAY)
            else:
                prev = cv2.cvtColor(frames[i - 1], cv2.COLOR_BGR2GRAY)
                curr = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)

            flow = cv2.calcOpticalFlowFarneback(
                prev, curr, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
            flow = np.clip(flow, -20, 20) / 20.0
            flows.append(flow.astype(np.float32))
        return flows

    def _to_tensor(self, frames):
        """list of (H, W, C) uint8 → (C, T, H, W) float32 [0, 1]"""
        arr = np.stack(frames, axis=0)  # (T, H, W, C)
        arr = arr.astype(np.float32) / 255.0
        arr = arr.transpose(3, 0, 1, 2)  # (C, T, H, W)
        return torch.from_numpy(arr)

    def _augment(self, thermal, visible, flow_t=None, flow_v=None):
        """同步数据增强（RGB + 光流）"""
        # 随机水平翻转（光流 x 分量取反）
        if random.random() > 0.5:
            thermal = torch.flip(thermal, dims=[3])
            visible = torch.flip(visible, dims=[3])
            if flow_t is not None:
                flow_t = torch.flip(flow_t, dims=[3])
                flow_t[0] = -flow_t[0]  # x 分量取反
                flow_v = torch.flip(flow_v, dims=[3])
                flow_v[0] = -flow_v[0]
        # 随机时间翻转（光流方向取反）
        if random.random() > 0.5:
            thermal = torch.flip(thermal, dims=[1])
            visible = torch.flip(visible, dims=[1])
            if flow_t is not None:
                flow_t = torch.flip(flow_t, dims=[1])
                flow_t = -flow_t
                flow_v = torch.flip(flow_v, dims=[1])
                flow_v = -flow_v
        # 亮度/对比度抖动（仅 RGB）
        if random.random() > 0.3:
            bright_v = random.uniform(0.7, 1.3)
            bright_t = random.uniform(0.8, 1.2)
            visible = torch.clamp(visible * bright_v, 0.0, 1.0)
            thermal = torch.clamp(thermal * bright_t, 0.0, 1.0)
        if random.random() > 0.5:
            contrast = random.uniform(0.8, 1.2)
            mean_v = visible.mean(dim=[1, 2, 3], keepdim=True)
            visible = torch.clamp((visible - mean_v) * contrast + mean_v, 0.0, 1.0)
        return thermal, visible, flow_t, flow_v
