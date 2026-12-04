"""
Extract test-set features, predictions, probs, and sample IDs from multiple
checkpoints. Foundation data for paper figures 2, 4, 6.

Covered models (per --models flag, default all):
  visible      baseline_v2/visible
  thermal      baseline_v2/thermal
  early_stack  baseline_v2/early_stack  (appendix-only)
  mam_v2       baseline_v2/mam_v2
  cmdf_final   cmdf/cmdf_final

For each model saves:
  results/features/{name}.npz
    features : (N, D)   float32  — pre-classifier GAP feature (D = 1024)
    probs    : (N, 6)   float32
    preds    : (N,)     int32
    labels   : (N,)     int32
    sample_id: (N,)     str
    acc      : float    — top-1 accuracy (for sanity)

For cmdf_final additionally saves (needed by Fig 5 internals):
  results/features/cmdf_internals.npz
    F_fused_gap : (N, 832) float32 — GAP(F_fused) for t-SNE [Fig 2]
    gamma_v     : (N, 832) float32 — CCM γ applied to visible
    beta_v      : (N, 832) float32 — CCM β
    gamma_t     : (N, 832) float32
    beta_t      : (N, 832) float32
    labels      : (N,)     int32
    sample_id   : (N,)     str
    — and for 48 sampled (8/class):
    sigma_v2t   : (48, T', H', W') float16 — CSA IR→Vis attention
    sigma_t2v   : (48, T', H', W') float16 — CSA Vis→IR attention
    alpha       : (48, T', H', W') float16 — AGF gate
    sampled_idx : (48,)  int64 — which test-set indices picked
    sampled_labels : (48,) int32

Usage:
  python tools/eval/extract_all_features.py --gpu 6
"""
import argparse
import os
import sys
import yaml
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from torch.utils.data import DataLoader

from data.mihab_dataset import MIHABDataset, CLASS_NAMES
from models.cmdf_net import CMDFNet
from models.stfn_enhanced_stack import STFNEnhancedStack
from models.single_stream_i3d import SingleStreamI3D


MODEL_SPECS = {
    'visible': {
        'config': 'configs/baseline_v2/baseline_visible.yaml',
        'ckpt':   'checkpoints/baseline_v2/visible/best_model.pth',
        'kind':   'single_stream',
    },
    'thermal': {
        'config': 'configs/baseline_v2/baseline_thermal.yaml',
        'ckpt':   'checkpoints/baseline_v2/thermal/best_model.pth',
        'kind':   'single_stream',
    },
    'early_stack': {
        'config': 'configs/baseline_v2/baseline_early_stack.yaml',
        'ckpt':   'checkpoints/baseline_v2/early_stack/best_model.pth',
        'kind':   'single_stream',
    },
    'mam_v2': {
        'config': 'configs/baseline_v2/baseline_mam.yaml',
        'ckpt':   'checkpoints/baseline_v2/mam_v2/best_model.pth',
        'kind':   'enhanced_stack',
    },
    'cmdf_final': {
        'config': 'configs/cmdf/cmdf_final.yaml',
        'ckpt':   'checkpoints/cmdf/cmdf_final/best_model.pth',
        'kind':   'cmdf',
    },
}


def load_model(name, device):
    spec = MODEL_SPECS[name]
    with open(spec['config']) as f:
        cfg = yaml.safe_load(f)
    kind = spec['kind']

    if kind == 'cmdf':
        model = CMDFNet(cfg)
    elif kind == 'enhanced_stack':
        model = STFNEnhancedStack(cfg)
    else:  # single_stream
        input_mode = cfg['model'].get('input_mode', 'visible')
        in_ch = {'visible': 3, 'thermal': 3, 'early_avg': 3, 'early_stack': 6}[input_mode]
        model = SingleStreamI3D(
            num_classes=cfg['data']['num_classes'],
            in_channels=in_ch,
            dropout=cfg['model'].get('dropout', 0.5),
            pretrained_path=cfg['model'].get('pretrained_rgb'),
        )

    ckpt = torch.load(spec['ckpt'], map_location='cpu', weights_only=False)
    sd = ckpt.get('model_state_dict', ckpt)
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    return model.to(device).eval(), cfg


def build_input(batch, input_mode, device):
    rgb_v = batch['visible_rgb'].to(device)
    rgb_t = batch['thermal_rgb'].to(device)
    if input_mode == 'visible':        return rgb_v
    if input_mode == 'thermal':        return rgb_t
    if input_mode == 'early_avg':      return (rgb_v + rgb_t) / 2.0
    if input_mode == 'early_stack':    return torch.cat([rgb_v, rgb_t], dim=1)
    if input_mode == 'dual_rgb':       return rgb_v, rgb_t
    raise ValueError(input_mode)


def make_sample_ids(dataset):
    """Build (N,) string list — format: '{vdir_basename}_track{label}_idx{i}'"""
    ids = []
    for i, s in enumerate(dataset.samples):
        vdir = os.path.basename(s['video_dir'])
        ids.append(f'{vdir}_cls{s["label"]}_idx{i:04d}')
    return np.array(ids, dtype=object)


@torch.no_grad()
def extract_features_predictions(model, cfg, loader, device, kind):
    """Run forward on full test set, collect pre-classifier GAP features + preds"""
    input_mode = cfg['model'].get('input_mode', 'visible')

    # Hook the fc layer's INPUT (= post-GAP feature)
    feats_buf = []
    def hook(m, inp, out):
        feats_buf.append(inp[0].detach().cpu())
    # Find fc layer
    if kind == 'cmdf':
        handle = model.fc.register_forward_hook(hook)
    elif kind == 'enhanced_stack':
        handle = model.fc.register_forward_hook(hook)
    else:
        handle = model.i3d.logits.register_forward_hook(
            lambda m, i, o: feats_buf.append(
                torch.nn.functional.adaptive_avg_pool3d(i[0], 1).flatten(1).detach().cpu()
            )
        )

    all_logits = []
    all_labels = []
    for batch in loader:
        labels = batch['label']
        if kind == 'cmdf':
            vis, thr = build_input(batch, 'dual_rgb', device)
            logits = model(vis, thr)
        else:
            x = build_input(batch, input_mode, device)
            logits = model(x)
        all_logits.append(logits.detach().cpu())
        all_labels.append(labels)
    handle.remove()

    features = torch.cat(feats_buf, dim=0).numpy().astype(np.float32)
    logits = torch.cat(all_logits, dim=0)
    probs = torch.softmax(logits, dim=1).numpy().astype(np.float32)
    preds = probs.argmax(axis=1).astype(np.int32)
    labels = torch.cat(all_labels).numpy().astype(np.int32)
    acc = float((preds == labels).mean())
    return features, probs, preds, labels, acc


class CMDFInternalsHook:
    """Hook CMFI sub-modules to capture CCM γ/β, CSA σ, AGF α"""

    def __init__(self, model):
        self.model = model
        self.reset()
        self._hooks = []
        cmfi = model.cmfi

        # CCM: hook gamma_net and beta_net for both directions (v2t and t2v).
        # ccm_v2t takes target=vis, guide=thr → guide-MLP is from thr; output (gamma_v, beta_v)
        # ccm_t2v takes target=thr, guide=vis → output (gamma_t, beta_t)
        if hasattr(cmfi, 'ccm_v2t'):
            self._hooks.append(cmfi.ccm_v2t.gamma_net.register_forward_hook(
                self._mk_store('gamma_v')))
            self._hooks.append(cmfi.ccm_v2t.beta_net.register_forward_hook(
                self._mk_store('beta_v')))
            self._hooks.append(cmfi.ccm_t2v.gamma_net.register_forward_hook(
                self._mk_store('gamma_t')))
            self._hooks.append(cmfi.ccm_t2v.beta_net.register_forward_hook(
                self._mk_store('beta_t')))

        # CSA: compute σ ourselves (inputs are (target, guide))
        if hasattr(cmfi, 'csa_v2t'):
            self._hooks.append(cmfi.csa_v2t.register_forward_hook(self._mk_csa('sigma_v2t')))
            self._hooks.append(cmfi.csa_t2v.register_forward_hook(self._mk_csa('sigma_t2v')))

        # AGF: hook fusion_gate.gate (Sequential ending in Sigmoid) for α
        if hasattr(cmfi, 'fusion_gate'):
            self._hooks.append(cmfi.fusion_gate.gate.register_forward_hook(
                self._mk_store('alpha')))

        # F_fused: hook cmfi output
        self._hooks.append(cmfi.register_forward_hook(self._mk_store('F_fused')))

    def reset(self):
        self.batch_store = {}

    def _mk_store(self, key):
        def _h(module, inp, out):
            self.batch_store[key] = out.detach().cpu()
        return _h

    def _mk_csa(self, key):
        def _h(module, inp, out):
            # inp = (x_target, x_guide), out = x_target * sigmoid(conv(...))
            x_guide = inp[1]
            avg_g = torch.mean(x_guide, dim=1, keepdim=True)
            max_g, _ = torch.max(x_guide, dim=1, keepdim=True)
            sigma = torch.sigmoid(module.conv(torch.cat([avg_g, max_g], dim=1)))
            self.batch_store[key] = sigma.detach().cpu()
        return _h

    def close(self):
        for h in self._hooks:
            h.remove()


@torch.no_grad()
def extract_cmdf_internals(model, cfg, loader, device, sampled_indices):
    """Extract CCM γ/β (all), CSA σ + AGF α (only sampled), F_fused GAP (all)"""
    hooks = CMDFInternalsHook(model)

    all_gamma_v, all_beta_v = [], []
    all_gamma_t, all_beta_t = [], []
    all_F_fused_gap = []
    sampled_sigma_v2t, sampled_sigma_t2v, sampled_alpha = [], [], []
    sampled_sample_global_idx = []

    # Need to track global sample index; iterate dataset directly to know indices
    global_idx = 0
    sampled_set = set(sampled_indices.tolist())

    for batch in loader:
        hooks.reset()
        vis = batch['visible_rgb'].to(device)
        thr = batch['thermal_rgb'].to(device)
        _ = model(vis, thr)

        # γ, β: each (B, 832); F_fused: (B, 832, T', H', W')
        gv = hooks.batch_store['gamma_v'].numpy().astype(np.float32)
        gt = hooks.batch_store['gamma_t'].numpy().astype(np.float32)
        bv = hooks.batch_store['beta_v'].numpy().astype(np.float32)
        bt = hooks.batch_store['beta_t'].numpy().astype(np.float32)
        F_fused = hooks.batch_store['F_fused']  # (B, 832, T', H', W')
        F_gap = F_fused.mean(dim=(2, 3, 4)).numpy().astype(np.float32)  # (B, 832)

        all_gamma_v.append(gv); all_beta_v.append(bv)
        all_gamma_t.append(gt); all_beta_t.append(bt)
        all_F_fused_gap.append(F_gap)

        # For sampled: extract CSA σ and AGF α
        sigma_v2t = hooks.batch_store.get('sigma_v2t')  # (B,1,T',H',W')
        sigma_t2v = hooks.batch_store.get('sigma_t2v')
        alpha = hooks.batch_store.get('alpha')          # (B,1,T',H',W')

        B = vis.size(0)
        for b in range(B):
            gi = global_idx + b
            if gi in sampled_set:
                if sigma_v2t is not None:
                    sampled_sigma_v2t.append(sigma_v2t[b, 0].numpy().astype(np.float16))
                    sampled_sigma_t2v.append(sigma_t2v[b, 0].numpy().astype(np.float16))
                if alpha is not None:
                    sampled_alpha.append(alpha[b, 0].numpy().astype(np.float16))
                sampled_sample_global_idx.append(gi)

        global_idx += B

    hooks.close()

    result = {
        'F_fused_gap': np.concatenate(all_F_fused_gap, axis=0),
        'gamma_v': np.concatenate(all_gamma_v, axis=0),
        'beta_v':  np.concatenate(all_beta_v, axis=0),
        'gamma_t': np.concatenate(all_gamma_t, axis=0),
        'beta_t':  np.concatenate(all_beta_t, axis=0),
    }
    if sampled_sigma_v2t:
        result['sigma_v2t'] = np.stack(sampled_sigma_v2t, axis=0)
        result['sigma_t2v'] = np.stack(sampled_sigma_t2v, axis=0)
    if sampled_alpha:
        result['alpha'] = np.stack(sampled_alpha, axis=0)
    result['sampled_idx'] = np.array(sampled_sample_global_idx, dtype=np.int64)
    return result


def pick_n_per_class(labels, n_per_class=8):
    """Return indices: first n samples of each class (deterministic)"""
    picked = []
    n_classes = int(labels.max()) + 1
    for c in range(n_classes):
        idx_c = np.where(labels == c)[0]
        take = idx_c[:n_per_class]
        picked.append(take)
    return np.concatenate(picked)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', default='results/features')
    ap.add_argument('--gpu', default='6')
    ap.add_argument('--models', nargs='+',
                    default=['visible', 'thermal', 'early_stack', 'mam_v2', 'cmdf_final'])
    ap.add_argument('--n_per_class_sampled', type=int, default=8)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out_dir, exist_ok=True)

    # Dataset (fixed for all models — standard test split)
    # Use cmdf_final's config as canonical dataset setup (same for all)
    with open(MODEL_SPECS['cmdf_final']['config']) as f:
        base_cfg = yaml.safe_load(f)
    print("Loading test dataset...")
    test_ds = MIHABDataset(
        dataset_root=base_cfg['data']['dataset_root'],
        num_frames=base_cfg['data']['num_frames'],
        frame_stride=base_cfg['data']['frame_stride'],
        input_size=base_cfg['data']['input_size'],
        split='test', train_ratio=0.7, seed=42, augment=False,
        bbox_expand=base_cfg['data'].get('bbox_expand', 2.0),
        window_step_ratio=base_cfg['data'].get('window_step_ratio', 0.5),
        load_flow=False,
    )
    loader = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=4)
    sample_ids = make_sample_ids(test_ds)
    print(f"Test set: {len(test_ds)} samples, {len(sample_ids)} IDs")

    labels_ref = None
    for name in args.models:
        if name not in MODEL_SPECS:
            print(f"[SKIP] unknown model: {name}"); continue
        print(f"\n=== {name} ===")
        model, cfg = load_model(name, device)
        kind = MODEL_SPECS[name]['kind']

        features, probs, preds, labels, acc = extract_features_predictions(
            model, cfg, loader, device, kind)
        print(f"  features: {features.shape}  acc: {acc*100:.2f}%")

        out_path = os.path.join(args.out_dir, f'{name}.npz')
        np.savez(out_path,
                 features=features, probs=probs, preds=preds, labels=labels,
                 sample_id=sample_ids, acc=np.array(acc))
        print(f"  saved {out_path}")
        if labels_ref is None:
            labels_ref = labels

        # CMDF internals
        if name == 'cmdf_final':
            print(f"  extracting CMFI internals...")
            sampled_idx = pick_n_per_class(labels, args.n_per_class_sampled)
            print(f"  sampled {len(sampled_idx)} = {args.n_per_class_sampled}/class × 6")
            internals = extract_cmdf_internals(model, cfg, loader, device, sampled_idx)
            internals['labels'] = labels
            internals['sample_id'] = sample_ids
            internals['sampled_labels'] = labels[sampled_idx].astype(np.int32)

            int_path = os.path.join(args.out_dir, 'cmdf_internals.npz')
            np.savez(int_path, **internals)
            print(f"  saved {int_path}")
            print(f"    F_fused_gap: {internals['F_fused_gap'].shape}")
            print(f"    gamma_v:     {internals['gamma_v'].shape}")
            if 'sigma_v2t' in internals:
                print(f"    sigma_v2t:   {internals['sigma_v2t'].shape}")
            if 'alpha' in internals:
                print(f"    alpha:       {internals['alpha'].shape}")

        del model
        torch.cuda.empty_cache()

    print(f"\n=== All done. Outputs in {args.out_dir}/ ===")


if __name__ == '__main__':
    main()
