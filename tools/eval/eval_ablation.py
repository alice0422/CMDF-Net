"""
重新评估 CMFI 消融 checkpoint，产出 JSON 格式可验证数字

输出字段（每个变体）:
  top1:              Top-1 accuracy (float 0-1)
  report:            sklearn classification_report dict
  confusion_matrix:  2D list
  num_params:        模型参数量
  checkpoint_path:   用到的 checkpoint 路径
  load_info:         state_dict 加载情况 (missing/unexpected keys)

用法：
  python tools/eval_ablation.py --out results/ablation_verified.json --gpu 2
"""
import argparse
import json
import os
import sys
import yaml
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from models.cmdf_net import CMDFNet
from data.mihab_dataset import MIHABDataset, CLASS_NAMES


# 5 个 CMFI 消融变体 + 最终方法（兜底重测）
# mode 对应 fusion.cmfi_mode
VARIANTS = {
    "none":    {"mode": "none",    "ckpt": "checkpoints/cmdf/fig3_abl_none/best_model.pth"},
    "gate":    {"mode": "gate",    "ckpt": "checkpoints/cmdf/fig3_abl_gate/best_model.pth"},
    "channel": {"mode": "channel", "ckpt": "checkpoints/cmdf/fig3_abl_channel/best_model.pth"},
    "spatial": {"mode": "spatial", "ckpt": "checkpoints/cmdf/fig3_abl_spatial/best_model.pth"},
    "full":    {"mode": "full",    "ckpt": "checkpoints/cmdf/cmdf_final/best_model.pth"},
}


def build_cfg_for_variant(base_cfg_path, cmfi_mode):
    """Load base config, override cmfi_mode"""
    with open(base_cfg_path) as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault('fusion', {})
    cfg['fusion']['cmfi_mode'] = cmfi_mode
    return cfg


def evaluate_one(cfg, ckpt_path, device):
    """Build model, load checkpoint, eval on test set → return metrics dict"""
    model = CMDFNet(cfg).to(device)
    sd_obj = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = sd_obj.get('model_state_dict', sd_obj)
    sd = {k.replace('module.', ''): v for k, v in sd.items()}

    # 加载并记录匹配情况
    result = model.load_state_dict(sd, strict=False)
    missing = list(result.missing_keys)
    unexpected = list(result.unexpected_keys)

    num_params = sum(p.numel() for p in model.parameters())
    model.eval()

    # Dataset (standard test split)
    ds = MIHABDataset(
        dataset_root=cfg['data']['dataset_root'],
        num_frames=cfg['data']['num_frames'],
        frame_stride=cfg['data']['frame_stride'],
        input_size=cfg['data']['input_size'],
        split='test', train_ratio=0.7, seed=42, augment=False,
        bbox_expand=cfg['data'].get('bbox_expand', 2.0),
        window_step_ratio=cfg['data'].get('window_step_ratio', 0.5),
        load_flow=False,
    )
    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=4, pin_memory=True)

    all_pred, all_gt = [], []
    with torch.no_grad():
        for batch in dl:
            vis = batch['visible_rgb'].to(device)
            thr = batch['thermal_rgb'].to(device)
            labels = batch['label'].to(device)
            logits = model(vis, thr)
            preds = logits.argmax(dim=1)
            all_pred.extend(preds.cpu().tolist())
            all_gt.extend(labels.cpu().tolist())

    top1 = sum(1 for p, g in zip(all_pred, all_gt) if p == g) / len(all_gt)
    report = classification_report(
        all_gt, all_pred,
        target_names=CLASS_NAMES, output_dict=True, zero_division=0, digits=4
    )
    cm = confusion_matrix(all_gt, all_pred).tolist()

    return {
        'top1': top1,
        'report': report,
        'confusion_matrix': cm,
        'num_params': num_params,
        'checkpoint_path': ckpt_path,
        'load_info': {
            'missing_keys': missing,
            'unexpected_keys': unexpected,
            'missing_count': len(missing),
            'unexpected_count': len(unexpected),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base_config', default='configs/cmdf/cmdf_final.yaml',
                    help='Base config, we override fusion.cmfi_mode per variant')
    ap.add_argument('--out', default='results/ablation_verified.json')
    ap.add_argument('--gpu', default='2')
    ap.add_argument('--variants', nargs='+', default=None,
                    help='Subset of variants to run (default: all)')
    ap.add_argument('--overwrite', action='store_true',
                    help='Overwrite existing JSON (default: load and resume)')
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    variants_to_run = args.variants or list(VARIANTS.keys())

    # Load existing JSON if exists (incremental save supports resuming)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not args.overwrite:
        with open(out_path) as f:
            out = json.load(f)
        print(f"Loaded existing {out_path} with {len(out)} entries")
    else:
        out = {}

    for v_name in variants_to_run:
        if v_name not in VARIANTS:
            print(f"[SKIP] unknown variant: {v_name}"); continue
        v_info = VARIANTS[v_name]
        ckpt = v_info['ckpt']
        if not Path(ckpt).exists():
            print(f"[SKIP] {ckpt} missing"); continue

        print(f"\n=== [{v_name}] mode={v_info['mode']} ckpt={ckpt} ===")
        cfg = build_cfg_for_variant(args.base_config, v_info['mode'])

        try:
            result = evaluate_one(cfg, ckpt, device)
        except Exception as e:
            print(f"  [ERROR] {type(e).__name__}: {e}")
            print(f"  [SKIP] marking as failed, continuing")
            out[v_name] = {"error": str(e), "error_type": type(e).__name__}
            # Save incrementally and continue
            with open(out_path, 'w') as f:
                json.dump(out, f, indent=2)
            # Try to recover: reset CUDA
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            continue

        print(f"  Top-1: {result['top1']*100:.2f}%")
        print(f"  Params: {result['num_params']/1e6:.2f}M")
        print(f"  Load: missing={result['load_info']['missing_count']}, "
              f"unexpected={result['load_info']['unexpected_count']}")
        if result['load_info']['unexpected_count'] > 0:
            print(f"    unexpected: {result['load_info']['unexpected_keys'][:3]}...")

        out[v_name] = result
        # Incremental save — survives crashes
        with open(out_path, 'w') as f:
            json.dump(out, f, indent=2)

    print(f"\nSaved → {args.out}")

    # Summary
    print("\n=== Summary ===")
    for v_name, r in out.items():
        print(f"  {v_name:10s}: {r['top1']*100:.2f}%  ({r['num_params']/1e6:.2f}M)")


if __name__ == '__main__':
    main()
