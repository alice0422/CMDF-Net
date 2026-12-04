"""
Modality dropout robustness test.

At inference time, zero out one of the two modalities (visible or thermal)
and measure the accuracy drop. Strong dual-modal fusion methods should
degrade gracefully.

Three evaluations per sample:
  - 'full'     : both modalities present (baseline, expect 87.41%)
  - 'zero_vis' : visible channel zeroed → thermal-only at inference
  - 'zero_thr' : thermal channel zeroed → visible-only at inference

Comparison to pure single-modality baselines:
  visible_only: 76.38%  (trained without thermal)
  thermal_only: 74.51%  (trained without visible)

Usage:
  python tools/eval/modality_dropout.py --gpu 0 --out results/modality_dropout.json
"""
import argparse
import json
import os
import sys
import yaml
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

from data.mihab_dataset import MIHABDataset, CLASS_NAMES
from models.cmdf_net import CMDFNet


@torch.no_grad()
def eval_mode(model, loader, device, mode):
    """Run full test set with given modality-dropout mode"""
    preds_all, labels_all = [], []
    for batch in loader:
        vis = batch['visible_rgb'].to(device)
        thr = batch['thermal_rgb'].to(device)
        if mode == 'zero_vis':
            vis = torch.zeros_like(vis)
        elif mode == 'zero_thr':
            thr = torch.zeros_like(thr)
        logits = model(vis, thr)
        preds_all.append(logits.argmax(dim=1).cpu().numpy())
        labels_all.append(batch['label'].numpy())
    preds = np.concatenate(preds_all)
    labels = np.concatenate(labels_all)
    top1 = (preds == labels).mean()
    report = classification_report(labels, preds,
                                   target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0, digits=4)
    cm = confusion_matrix(labels, preds).tolist()
    return {'top1': float(top1), 'report': report, 'confusion_matrix': cm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/cmdf/cmdf_final.yaml')
    ap.add_argument('--ckpt', default='checkpoints/cmdf/cmdf_final/best_model.pth')
    ap.add_argument('--out', default='results/modality_dropout.json')
    ap.add_argument('--gpu', default='0')
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    print(f"Loading model from {args.ckpt}...")
    model = CMDFNet(cfg)
    ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    sd = ckpt.get('model_state_dict', ckpt)
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    model = model.to(device).eval()

    print("Loading test dataset...")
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
    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=4)

    results = {}
    baselines = {
        'visible_only_baseline': 0.7638,
        'thermal_only_baseline': 0.7451,
        'cmdf_full_baseline': 0.8741,
    }

    for mode in ['full', 'zero_vis', 'zero_thr']:
        print(f"\n=== Evaluating mode: {mode} ===")
        r = eval_mode(model, dl, device, mode)
        print(f"  Top-1: {r['top1']*100:.2f}%")
        results[mode] = r

    # Summary
    results['_baselines'] = baselines
    results['_analysis'] = {
        'drop_vs_full_zero_vis': results['full']['top1'] - results['zero_vis']['top1'],
        'drop_vs_full_zero_thr': results['full']['top1'] - results['zero_thr']['top1'],
        'zero_vis_vs_thermal_only_baseline': (
            results['zero_vis']['top1'] - baselines['thermal_only_baseline']
        ),
        'zero_thr_vs_visible_only_baseline': (
            results['zero_thr']['top1'] - baselines['visible_only_baseline']
        ),
    }

    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n=== Summary ===")
    print(f"  full     : {results['full']['top1']*100:.2f}%")
    print(f"  zero_vis : {results['zero_vis']['top1']*100:.2f}%  "
          f"(drop {results['_analysis']['drop_vs_full_zero_vis']*100:+.2f}%)")
    print(f"  zero_thr : {results['zero_thr']['top1']*100:.2f}%  "
          f"(drop {results['_analysis']['drop_vs_full_zero_thr']*100:+.2f}%)")
    print(f"\nSaved → {args.out}")


if __name__ == '__main__':
    main()
