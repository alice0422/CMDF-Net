"""
Model profiling: parameters, model size, FLOPs, and inference latency.

Usage:
    python tools/eval/profile_model.py --config configs/cmdf/cmdf_final.yaml --gpu 0
    python tools/eval/profile_model.py --config configs/baseline_v2/baseline_visible.yaml --gpu 0
"""
import os
import sys
import time
import argparse
import yaml
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from models.cmdf_net import CMDFNet
from models.single_stream_i3d import SingleStreamI3D
from models.stfn_enhanced_stack import STFNEnhancedStack
from models.baselines_sota import CMXNet, CAINetCls


SINGLE_STREAM_CHANNELS = {
    'visible': 3, 'thermal': 3,
    'early_avg': 3, 'early_stack': 6,
    'flow_visible': 2, 'flow_thermal': 2,
}


def resolve_kind(cfg):
    kind = cfg['model'].get('kind', None)
    if kind:
        return kind
    # Configs that predate 'kind' use input_mode to identify the model
    input_mode = cfg['model'].get('input_mode', 'dual_rgb')
    if input_mode == 'dual_rgb':
        return 'cmdf'
    return input_mode  # visible, thermal, early_avg, etc.


def build_model(cfg):
    kind = resolve_kind(cfg)
    if kind == 'cmdf':
        model = CMDFNet(cfg)
    elif kind in ('visible', 'thermal', 'early_avg', 'early_stack',
                  'flow_visible', 'flow_thermal'):
        in_ch = SINGLE_STREAM_CHANNELS[kind]
        model = SingleStreamI3D(
            num_classes=cfg['data']['num_classes'],
            in_channels=in_ch,
            dropout=cfg['model'].get('dropout', 0.5),
            pretrained_path=cfg['model'].get('pretrained_rgb'),
        )
    elif kind in ('stfn_stack', 'enhanced_stack'):
        model = STFNEnhancedStack(cfg)
    elif kind == 'cmx':
        model = CMXNet(cfg)
    elif kind == 'cainet':
        model = CAINetCls(cfg)
    else:
        raise ValueError(f"Unknown model kind: {kind}")
    return model


DUAL_INPUT_KINDS = ('cmdf', 'cmx', 'cainet')

def make_dummy_input(cfg, device):
    B, T = 1, cfg['data']['num_frames']
    H = W = cfg['data']['input_size']
    kind = resolve_kind(cfg)
    if kind in DUAL_INPUT_KINDS:
        vis = torch.randn(B, 3, T, H, W, device=device)
        thr = torch.randn(B, 3, T, H, W, device=device)
        return (vis, thr)
    else:
        input_mode = cfg['model'].get('input_mode', kind)
        in_ch = SINGLE_STREAM_CHANNELS.get(input_mode, SINGLE_STREAM_CHANNELS.get(kind, 3))
        x = torch.randn(B, in_ch, T, H, W, device=device)
        return (x,)


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def measure_latency(model, dummy_input, device, n_warmup=20, n_runs=100):
    model.eval()
    with torch.no_grad():
        for _ in range(n_warmup):
            model(*dummy_input)
    if device.type == 'cuda':
        torch.cuda.synchronize()

    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(*dummy_input)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)

    return np.mean(times), np.std(times)


def measure_flops(model, dummy_input, cfg):
    try:
        from thop import profile as thop_profile
        flops, params = thop_profile(model, inputs=dummy_input, verbose=False)
        return flops / 1e9
    except Exception as e:
        print(f"  (FLOPs via thop failed: {e})")
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    print(f"\nProfiling: {args.config}")
    print(f"Device: {device}")
    print(f"Model kind: {resolve_kind(cfg)}")
    print("=" * 50)

    model = build_model(cfg).to(device)
    model.eval()

    dummy = make_dummy_input(cfg, device)

    # Parameters
    total_p, train_p = count_params(model)
    print(f"Parameters (total):     {total_p/1e6:.2f} M")
    print(f"Parameters (trainable): {train_p/1e6:.2f} M")

    # Model file size (state dict in memory estimate)
    size_mb = total_p * 4 / (1024 ** 2)
    print(f"Model size (fp32 est.): {size_mb:.1f} MB")

    # FLOPs
    flops = measure_flops(model, dummy, cfg)
    if flops is not None:
        print(f"FLOPs (per forward):    {flops:.2f} G")

    # Latency
    print(f"\nMeasuring latency ({100} runs, batch=1)...")
    lat_mean, lat_std = measure_latency(model, dummy, device)
    print(f"Latency: {lat_mean:.1f} ± {lat_std:.1f} ms")
    print(f"Throughput: {1000/lat_mean:.1f} clips/s")

    print("=" * 50)


if __name__ == '__main__':
    main()
