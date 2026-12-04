"""
STFN 训练脚本
支持多 GPU DataParallel、混合精度、Skip Training
"""
import os
import sys
import yaml
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from collections import Counter
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.amp import GradScaler
from torch.amp import autocast
from torch.optim.lr_scheduler import CyclicLR, CosineAnnealingWarmRestarts

sys.path.insert(0, os.path.dirname(__file__))
from models.stfn_enhanced_stack import STFNEnhancedStack
from models.single_stream_i3d import SingleStreamI3D
from models.cmdf_net import CMDFNet
from models.baselines_sota import CMXNet, CAINetCls
from data.mihab_dataset import MIHABDataset, CLASS_NAMES
from losses.focal_loss import FocalLoss
from losses.embedding_loss import EmbeddingLoss
from utils.metrics import MetricTracker


# 单流模式所需输入通道数
SINGLE_STREAM_CHANNELS = {
    'visible':       3,
    'thermal':       3,
    'early_avg':     3,
    'early_stack':   6,
    'flow_visible':  2,     # 光流 x, y 两通道
    'flow_thermal':  2,
    'flow_stack':    4,     # 可见光光流 2ch + 红外光流 2ch
}


def is_single_stream(input_mode):
    return input_mode in SINGLE_STREAM_CHANNELS


def build_input(batch, input_mode, device):
    """根据 input_mode 把 batch dict 组装成模型输入张量

    返回：
      - 单流模式：单个 tensor (B, C, T, H, W)
      - dual 模式：4 元组 (rgb_t, rgb_v, flow_t, flow_v)
    """
    rgb_t = batch['thermal_rgb'].to(device)
    rgb_v = batch['visible_rgb'].to(device)

    if input_mode == 'visible':
        return rgb_v
    elif input_mode == 'thermal':
        return rgb_t
    elif input_mode == 'early_avg':
        return (rgb_t + rgb_v) / 2.0
    elif input_mode == 'early_stack':
        return torch.cat([rgb_v, rgb_t], dim=1)  # (B, 6, T, H, W)
    elif input_mode == 'flow_visible':
        return batch['flow_visible'].to(device)  # (B, 2, T, H, W)
    elif input_mode == 'flow_thermal':
        return batch['flow_thermal'].to(device)
    elif input_mode == 'flow_stack':
        flow_v = batch['flow_visible'].to(device)
        flow_t = batch['flow_thermal'].to(device)
        return torch.cat([flow_v, flow_t], dim=1)  # (B, 4, T, H, W)
    elif input_mode == 'dual_rgb':
        return rgb_v, rgb_t  # 2-tuple for CMDF
    elif input_mode == 'dual':
        flow_t = batch['flow_thermal'].to(device)
        flow_v = batch['flow_visible'].to(device)
        return rgb_t, rgb_v, flow_t, flow_v
    else:
        raise ValueError(f'Unknown input_mode: {input_mode}')


def skip_probability(epoch, total_epochs, tau=10):
    """Skip Training: 随着 epoch 增加，逐渐增大跳过辅助损失的概率"""
    return 1.0 - np.exp(-epoch / tau)


def mixup_data(x, y, alpha):
    """对一个 batch 内的样本做 mixup（仅单流模式调用）"""
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1 - lam) * x[idx]
    return mixed_x, y, y[idx], lam


def mixup_loss(criterion, logits, y_a, y_b, lam):
    return lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)


_I3D_LAYER_MARKERS = (
    'Conv3d_', 'MaxPool3d_', 'Mixed_', 'avg_pool', 'dropout', 'fc.', 'logits.',
)


def _strip_to_i3d_leaf(key):
    """从一个 state_dict key 中切掉前缀，返回从 I3D 标准层名开始的子串。

    例：
      'i3d.end_points.Conv3d_1a_7x7.conv3d.weight' → 'Conv3d_1a_7x7.conv3d.weight'
      'stem_visible.layers.Conv3d_1a_7x7.conv3d.weight' → 同上
      'fe_rgb_thermal.layers.Mixed_4f.b3a.conv3d.weight' → 'Mixed_4f.b3a.conv3d.weight'
      'classifier_rgb.layers.Mixed_5c.b1.conv3d.weight' → 'Mixed_5c.b1.conv3d.weight'
    若不含已知 I3D 标记则返回 None
    """
    for marker in _I3D_LAYER_MARKERS:
        idx = key.find(marker)
        if idx >= 0:
            return key[idx:]
    return None


def warmstart_load(model, ckpt_path):
    """从一个 checkpoint 加载所有"语义匹配"的层。

    匹配规则：
      1. key 完全相同 + shape 一致 → 直接拷贝
      2. 否则把双方 key 都 strip 到 I3D 层名（如 'Conv3d_1a_7x7....'），按 leaf 匹配
         - 如果源里有多个 leaf 同名的层（理论上不会，因为单流只有一份），取第一个
         - 一个源 leaf 可以匹配多个目标 leaf（例如 SingleStreamI3D 的 Conv3d_1a_7x7
           同时灌给 STFNLite 的 stem_thermal 和 stem_visible 的 Conv3d_1a_7x7）
    """
    if not os.path.exists(ckpt_path):
        print(f"  [warmstart] checkpoint not found: {ckpt_path}")
        return
    src = torch.load(ckpt_path, map_location='cpu')
    src_sd = src.get('model_state_dict', src)
    src_sd = {k.replace('module.', ''): v for k, v in src_sd.items()}

    # 建立 src 的 leaf → tensor 索引
    src_by_leaf = {}
    for k, v in src_sd.items():
        leaf = _strip_to_i3d_leaf(k)
        if leaf is not None and leaf not in src_by_leaf:
            src_by_leaf[leaf] = v

    tgt_sd = model.state_dict()
    new_sd = dict(tgt_sd)
    matched_exact = 0
    matched_leaf = 0
    skipped = 0
    for k, v in tgt_sd.items():
        # 第 1 类：精确匹配
        if k in src_sd and src_sd[k].shape == v.shape:
            new_sd[k] = src_sd[k]
            matched_exact += 1
            continue
        # 第 2 类：leaf 匹配
        leaf = _strip_to_i3d_leaf(k)
        if leaf is not None and leaf in src_by_leaf and src_by_leaf[leaf].shape == v.shape:
            new_sd[k] = src_by_leaf[leaf]
            matched_leaf += 1
            continue
        skipped += 1
    model.load_state_dict(new_sd)
    total = matched_exact + matched_leaf + skipped
    print(f"  [warmstart] loaded from {ckpt_path}")
    print(f"  [warmstart]   exact={matched_exact}  leaf={matched_leaf}  skipped={skipped}  total={total}")


def train_one_epoch(model, loader, optimizer, scaler, criterion_cls, criterion_emb,
                    cfg, epoch, device):
    model.train()
    total_loss = 0.0
    tracker = MetricTracker(CLASS_NAMES)
    skip_cfg = cfg.get('skip_training', {})
    skip_enabled = skip_cfg.get('enabled', True)
    tau = skip_cfg.get('temperature', 10)
    emb_weight = cfg['loss'].get('embedding_weight', 1.0)
    input_mode = cfg['model'].get('input_mode', 'dual')
    kind = cfg['model'].get('kind', '')
    single = is_single_stream(input_mode)
    mixup_alpha = cfg['train'].get('mixup_alpha', 0.0)

    for batch_idx, batch in enumerate(loader):
        labels = batch['label'].to(device)
        model_input = build_input(batch, input_mode, device)

        optimizer.zero_grad()

        with autocast('cuda', enabled=cfg['train'].get('mixed_precision', True)):
            if kind in ('cmdf', 'cmx', 'cainet'):
                vis, thr = model_input
                logits = model(vis, thr)
                loss = criterion_cls(logits, labels)
                main_logits = logits
            elif single:
                if mixup_alpha > 0:
                    mixed_input, y_a, y_b, lam = mixup_data(model_input, labels, mixup_alpha)
                    logits = model(mixed_input)
                    loss = mixup_loss(criterion_cls, logits, y_a, y_b, lam)
                else:
                    logits = model(model_input)
                    loss = criterion_cls(logits, labels)
                main_logits = logits
            else:
                rgb_t, rgb_v, flow_t, flow_v = model_input
                logits_fus, logits_rgb, logits_mot, z_rgb, z_mot = model(
                    rgb_t, rgb_v, flow_t, flow_v
                )
                loss_fus = criterion_cls(logits_fus, labels)
                use_emb = cfg['loss'].get('embedding_loss', True)
                if skip_enabled and np.random.random() < skip_probability(epoch, cfg['train']['epochs'], tau):
                    loss = loss_fus
                else:
                    loss_rgb = criterion_cls(logits_rgb, labels)
                    loss_mot = criterion_cls(logits_mot, labels)
                    if use_emb:
                        loss_emb = criterion_emb(z_rgb, z_mot)
                        loss = loss_fus + loss_rgb + loss_mot + emb_weight * loss_emb
                    else:
                        loss = loss_fus + loss_rgb + loss_mot
                main_logits = logits_fus

        scaler.scale(loss).backward()
        grad_clip = cfg['train'].get('grad_clip', 0.0)
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        tracker.update(main_logits, labels)

        if (batch_idx + 1) % cfg['logging'].get('log_interval', 10) == 0:
            print(f"  [Batch {batch_idx+1}/{len(loader)}] loss={loss.item():.4f}", flush=True)

    avg_loss = total_loss / len(loader)
    acc = tracker.accuracy()
    return avg_loss, acc


@torch.no_grad()
def evaluate(model, loader, criterion_cls, cfg, device):
    model.eval()
    total_loss = 0.0
    tracker = MetricTracker(CLASS_NAMES)
    input_mode = cfg['model'].get('input_mode', 'dual')
    single = is_single_stream(input_mode)

    kind = cfg['model'].get('kind', '')

    for batch in loader:
        labels = batch['label'].to(device)
        model_input = build_input(batch, input_mode, device)

        if kind in ('cmdf', 'cmx', 'cainet'):
            vis, thr = model_input
            logits = model(vis, thr)
        elif single:
            logits = model(model_input)
        else:
            rgb_t, rgb_v, flow_t, flow_v = model_input
            logits, _, _, _, _ = model(rgb_t, rgb_v, flow_t, flow_v)

        loss = criterion_cls(logits, labels)
        total_loss += loss.item()
        tracker.update(logits, labels)

    avg_loss = total_loss / max(len(loader), 1)
    acc = tracker.accuracy()
    report = tracker.report()
    return avg_loss, acc, report


def main():
    parser = argparse.ArgumentParser(description='STFN Training')
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--gpu', type=str, default='2,3,4,5,6',
                        help='GPU device ids (e.g. 2,3,4,5,6)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from (full state)')
    parser.add_argument('--warmstart', type=str, default=None,
                        help='Path to checkpoint to warmstart from (only matched layers, fresh optimizer)')
    parser.add_argument('--log_name', type=str, default=None,
                        help='Log filename saved under logging.log_dir (e.g. my_run.log). '
                             'Output is mirrored to both the file and stdout.')
    args = parser.parse_args()

    # 设置 GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_gpus = torch.cuda.device_count()
    print(f"Using {num_gpus} GPUs: {args.gpu}")

    # 加载配置
    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    # 创建输出目录
    save_dir = cfg['logging']['save_dir']
    log_dir = cfg['logging']['log_dir']
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # 日志文件重定向（同时输出到终端和文件）
    if args.log_name:
        log_path = os.path.join(log_dir, args.log_name)
        _log_file = open(log_path, 'w', buffering=1)
        class _Tee:
            def __init__(self, *streams): self.streams = streams
            def write(self, data):
                for s in self.streams: s.write(data)
            def flush(self):
                for s in self.streams: s.flush()
        sys.stdout = _Tee(sys.__stdout__, _log_file)
        sys.stderr = _Tee(sys.__stderr__, _log_file)

    # 数据集
    input_mode = cfg['model'].get('input_mode', 'dual')
    load_flow = input_mode in ('dual', 'flow_visible', 'flow_thermal', 'flow_stack')
    bbox_expand = cfg['data'].get('bbox_expand', 2.0)
    window_step_ratio = cfg['data'].get('window_step_ratio', 0.5)

    train_ratio = cfg['data'].get('train_ratio', 0.7)
    split_seed = cfg['data'].get('seed', 42)

    cross_scene_ratio = cfg['data'].get('cross_scene_ratio', 0.0)
    train_step_ratio = cfg['data'].get('train_window_step_ratio', window_step_ratio)

    print(f"Loading dataset (input_mode={input_mode}, bbox_expand={bbox_expand}, "
          f"window_step_ratio={window_step_ratio}, load_flow={load_flow}, "
          f"train_ratio={train_ratio}, seed={split_seed})...")
    train_dataset = MIHABDataset(
        dataset_root=cfg['data']['dataset_root'],
        num_frames=cfg['data']['num_frames'],
        frame_stride=cfg['data']['frame_stride'],
        input_size=cfg['data']['input_size'],
        split='train',
        train_ratio=train_ratio,
        seed=split_seed,
        augment=True,
        bbox_expand=bbox_expand,
        window_step_ratio=train_step_ratio,
        load_flow=load_flow,
        cross_scene_ratio=cross_scene_ratio,
    )
    test_dataset = MIHABDataset(
        dataset_root=cfg['data']['dataset_root'],
        num_frames=cfg['data']['num_frames'],
        frame_stride=cfg['data']['frame_stride'],
        input_size=cfg['data']['input_size'],
        split='test',
        train_ratio=train_ratio,
        seed=split_seed,
        augment=False,
        bbox_expand=bbox_expand,
        window_step_ratio=window_step_ratio,
        load_flow=load_flow,
    )

    num_workers = cfg['train'].get('num_workers', 4)
    test_workers = max(1, num_workers // 2)
    prefetch = cfg['train'].get('prefetch_factor', 2)

    # WeightedRandomSampler：平衡各类在每个 batch 中的比例
    use_weighted_sampler = cfg['train'].get('use_weighted_sampler', False)
    if use_weighted_sampler:
        all_labels = train_dataset.get_labels()
        label_counts = Counter(all_labels)
        num_classes = cfg['data']['num_classes']
        sample_weights = [1.0 / label_counts[lbl] for lbl in all_labels]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
        print(f"WeightedRandomSampler enabled. Class counts: "
              f"{ {k: label_counts[k] for k in range(num_classes)} }")
        train_loader = DataLoader(
            train_dataset, batch_size=cfg['train']['batch_size'],
            sampler=sampler, num_workers=num_workers, pin_memory=True,
            drop_last=True,
            persistent_workers=(num_workers > 0),
            prefetch_factor=prefetch if num_workers > 0 else None,
        )
    else:
        train_loader = DataLoader(
            train_dataset, batch_size=cfg['train']['batch_size'],
            shuffle=True, num_workers=num_workers, pin_memory=True,
            drop_last=True,
            persistent_workers=(num_workers > 0),
            prefetch_factor=prefetch if num_workers > 0 else None,
        )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg['train']['batch_size'] * 2,
        shuffle=False, num_workers=test_workers, pin_memory=True,
    )

    # 模型
    print(f"Building model (input_mode={input_mode})...")
    kind = cfg['model'].get('kind', '')
    if kind == 'cmdf':
        # CMDF-Net: 双流共享 I3D + 跨模态特征交互
        model = CMDFNet(cfg)
    elif kind == 'cmx':
        # CMX (T-ITS 2023) SOTA comparison baseline
        model = CMXNet(cfg)
    elif kind == 'cainet':
        # CAINet (TMM 2024) SOTA comparison baseline
        model = CAINetCls(cfg)
    elif kind == 'enhanced_stack':
        # EnhancedStack: 6ch I3D + MAM（消融实验核心模型）
        model = STFNEnhancedStack(cfg)
    elif is_single_stream(input_mode):
        in_ch = SINGLE_STREAM_CHANNELS[input_mode]
        pretrained = cfg['model'].get('pretrained_rgb',
                                      './pretrained/pytorch-i3d/models/rgb_imagenet.pt')
        model = SingleStreamI3D(
            num_classes=cfg['data']['num_classes'],
            in_channels=in_ch,
            dropout=cfg['model'].get('dropout', 0.5),
            pretrained_path=pretrained,
        )
    else:
        raise ValueError(f"Unknown model kind: {kind!r}. Expected one of: "
                         f"'cmdf', 'cmx', 'cainet', 'enhanced_stack', or a single-stream input_mode.")

    # Freeze backbone：冻结 I3D 预训练层，只训练 MAM + FC
    freeze_backbone = cfg['model'].get('freeze_backbone', False)
    if freeze_backbone:
        frozen_count = 0
        for name, param in model.named_parameters():
            # 只保留 MAM (mam.*) 和 FC (fc.*) 可训练
            if not any(k in name for k in ['mam.', 'fc.']):
                param.requires_grad = False
                frozen_count += 1
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  [freeze] frozen {frozen_count} params, trainable: {trainable:,d} ({trainable/1e3:.1f}K)")

    # Warmstart：从单流 checkpoint 加载匹配层（仅用于双流冷启动加速）
    warmstart_path = args.warmstart or cfg['model'].get('warmstart_path')
    if warmstart_path:
        warmstart_load(model, warmstart_path)

    if num_gpus > 1:
        model = nn.DataParallel(model)
    model = model.to(device)

    # 损失函数
    # 计算逐类权重（训练集频率的倒数，归一化）
    class_weights_tensor = None
    if cfg['loss'].get('use_class_weights', False):
        if not use_weighted_sampler:
            all_labels = train_dataset.get_labels()
            label_counts = Counter(all_labels)
        total = sum(label_counts.values())
        num_cls = cfg['data']['num_classes']
        weights = [total / (num_cls * label_counts.get(i, 1)) for i in range(num_cls)]
        class_weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)
        print(f"Class weights: { {CLASS_NAMES[i]: f'{weights[i]:.3f}' for i in range(num_cls)} }")

    label_smoothing = cfg['train'].get('label_smoothing', 0.0)
    if cfg['loss']['classification'] == 'focal':
        criterion_cls = FocalLoss(
            alpha=cfg['loss']['focal_alpha'],
            gamma=cfg['loss']['focal_gamma'],
            class_weights=class_weights_tensor,
            label_smoothing=label_smoothing,
        )
    else:
        criterion_cls = nn.CrossEntropyLoss(
            weight=class_weights_tensor,
            label_smoothing=label_smoothing,
        )
    criterion_emb = EmbeddingLoss()

    # 优化器
    opt_name = cfg['train'].get('optimizer', 'sgd').lower()
    if opt_name == 'adam':
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=cfg['train']['lr'],
            weight_decay=cfg['train']['weight_decay'],
        )
    elif opt_name == 'adamw':
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=cfg['train']['lr'],
            weight_decay=cfg['train'].get('weight_decay', 0.01),
        )
    else:
        optimizer = torch.optim.SGD(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=cfg['train']['lr'],
            momentum=cfg['train']['momentum'],
            weight_decay=cfg['train']['weight_decay'],
        )

    # 学习率调度器
    sched_name = cfg['train'].get('lr_scheduler', 'cyclical').lower()
    if sched_name == 'cosine':
        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=cfg['train'].get('cosine_T0', 20),
            T_mult=cfg['train'].get('cosine_T_mult', 2),
            eta_min=cfg['train'].get('lr_min', 1e-6),
        )
    else:
        scheduler = CyclicLR(
            optimizer,
            base_lr=cfg['train']['lr_min'],
            max_lr=cfg['train']['lr_max'],
            step_size_up=cfg['train']['step_size_up'],
            step_size_down=cfg['train']['step_size_down'],
            mode='triangular2',
        )

    # 混合精度
    scaler = GradScaler('cuda', enabled=cfg['train'].get('mixed_precision', True))

    # 恢复训练
    start_epoch = 0
    best_acc = 0.0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location='cpu')
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        best_acc = ckpt.get('best_acc', 0.0)
        print(f"Resumed from epoch {start_epoch}, best_acc={best_acc:.4f}")

    # 训练循环
    patience = cfg['train'].get('early_stopping_patience', 20)
    no_improve = 0

    print(f"\n{'='*60}")
    print(f"Starting training: {cfg['train']['epochs']} epochs")
    print(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")
    print(f"Fusion type: {cfg['model'].get('fusion_type', '(single-stream, n/a)')}")
    print(f"{'='*60}\n")

    for epoch in range(start_epoch, cfg['train']['epochs']):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, scaler,
            criterion_cls, criterion_emb, cfg, epoch, device
        )
        scheduler.step()

        test_loss, test_acc, report = evaluate(model, test_loader, criterion_cls, cfg, device)
        elapsed = time.time() - t0

        print(f"Epoch [{epoch+1}/{cfg['train']['epochs']}] "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"test_loss={test_loss:.4f} test_acc={test_acc:.4f} | "
              f"lr={optimizer.param_groups[0]['lr']:.6f} | "
              f"time={elapsed:.1f}s", flush=True)

        # 保存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            no_improve = 0
            ckpt_path = os.path.join(save_dir, 'best_model.pth')
            # 保存训练时使用的 config（仅保留推理所需字段，丢弃仅训练期生效的 augmentation 参数）
            import copy
            save_cfg = copy.deepcopy(cfg)
            train_only_keys = ('train_window_step_ratio', 'cross_scene_ratio',
                               'augment', 'seed')
            for k in train_only_keys:
                save_cfg['data'].pop(k, None)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'config': save_cfg,
            }, ckpt_path)
            print(f"  ★ New best! acc={best_acc:.4f} → {ckpt_path}")
            print(report)
        else:
            no_improve += 1

        # 定期保存（默认关闭，开启需要 cfg.logging.save_every_n_epochs > 0）
        save_every = cfg['logging'].get('save_every_n_epochs', 0)
        if save_every > 0 and (epoch + 1) % save_every == 0:
            ckpt_path = os.path.join(save_dir, f'epoch_{epoch+1}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'config': save_cfg,
            }, ckpt_path)

        # 早停
        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
            break

    print(f"\nTraining finished. Best accuracy: {best_acc:.4f}")


if __name__ == '__main__':
    main()
