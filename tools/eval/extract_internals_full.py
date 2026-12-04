"""
Extract CMFI internals (σ_v2t, σ_t2v, α) for ALL test samples.

Output: results/features/cmdf_internals_full.npz
  sigma_v2t : (N, T', H', W')  float16
  sigma_t2v : (N, T', H', W')  float16
  alpha     : (N, T', H', W')  float16
  gamma_v   : (N, 832)         float32
  gamma_t   : (N, 832)         float32
  beta_v    : (N, 832)         float32
  beta_t    : (N, 832)         float32
  labels    : (N,)             int32
  preds     : (N,)             int32

Used so Fig 5 can pick globally best α-extreme samples (not just the 48 sampled).
"""
import argparse
import os
import sys
import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from data.mihab_dataset import MIHABDataset
from models.cmdf_net import CMDFNet


class CMDFInternalsHook:
    def __init__(self, model):
        self._hooks = []
        self.batch_store = {}
        cmfi = model.cmfi

        # CCM γ/β (Linear modules inside ccm_v2t / ccm_t2v)
        if hasattr(cmfi, 'ccm_v2t'):
            self._hooks.append(cmfi.ccm_v2t.gamma_net.register_forward_hook(self._mk_store('gamma_v')))
            self._hooks.append(cmfi.ccm_v2t.beta_net.register_forward_hook(self._mk_store('beta_v')))
            self._hooks.append(cmfi.ccm_t2v.gamma_net.register_forward_hook(self._mk_store('gamma_t')))
            self._hooks.append(cmfi.ccm_t2v.beta_net.register_forward_hook(self._mk_store('beta_t')))

        # CSA σ (recompute from inputs)
        if hasattr(cmfi, 'csa_v2t'):
            self._hooks.append(cmfi.csa_v2t.register_forward_hook(self._mk_csa('sigma_v2t')))
            self._hooks.append(cmfi.csa_t2v.register_forward_hook(self._mk_csa('sigma_t2v')))

        # AGF α
        if hasattr(cmfi, 'fusion_gate'):
            self._hooks.append(cmfi.fusion_gate.gate.register_forward_hook(self._mk_store('alpha')))

    def _mk_store(self, key):
        def _h(module, inp, out):
            self.batch_store[key] = out.detach().cpu()
        return _h

    def _mk_csa(self, key):
        def _h(module, inp, out):
            x_guide = inp[1]
            avg_g = torch.mean(x_guide, dim=1, keepdim=True)
            max_g, _ = torch.max(x_guide, dim=1, keepdim=True)
            sigma = torch.sigmoid(module.conv(torch.cat([avg_g, max_g], dim=1)))
            self.batch_store[key] = sigma.detach().cpu()
        return _h

    def reset(self):
        self.batch_store = {}

    def close(self):
        for h in self._hooks:
            h.remove()


@torch.no_grad()
def extract(model, loader, device):
    hooks = CMDFInternalsHook(model)
    all_gv, all_gt, all_bv, all_bt = [], [], [], []
    all_sv2t, all_st2v, all_alpha = [], [], []
    all_labels, all_preds = [], []

    n_done = 0
    for batch in loader:
        hooks.reset()
        vis = batch['visible_rgb'].to(device)
        thr = batch['thermal_rgb'].to(device)
        labels = batch['label'].numpy().astype(np.int32)
        logits = model(vis, thr)
        preds = logits.argmax(dim=1).cpu().numpy().astype(np.int32)

        gv = hooks.batch_store['gamma_v'].numpy().astype(np.float32)
        gt = hooks.batch_store['gamma_t'].numpy().astype(np.float32)
        bv = hooks.batch_store['beta_v'].numpy().astype(np.float32)
        bt = hooks.batch_store['beta_t'].numpy().astype(np.float32)
        sv2t = hooks.batch_store['sigma_v2t'].numpy()[:, 0].astype(np.float16)  # (B,T',H',W')
        st2v = hooks.batch_store['sigma_t2v'].numpy()[:, 0].astype(np.float16)
        alpha = hooks.batch_store['alpha'].numpy()[:, 0].astype(np.float16)

        all_gv.append(gv); all_gt.append(gt); all_bv.append(bv); all_bt.append(bt)
        all_sv2t.append(sv2t); all_st2v.append(st2v); all_alpha.append(alpha)
        all_labels.append(labels); all_preds.append(preds)

        n_done += vis.size(0)
        if n_done % 80 == 0 or n_done == len(loader.dataset):
            print(f"  ... {n_done}/{len(loader.dataset)}")

    hooks.close()
    return {
        'gamma_v': np.concatenate(all_gv, axis=0),
        'gamma_t': np.concatenate(all_gt, axis=0),
        'beta_v':  np.concatenate(all_bv, axis=0),
        'beta_t':  np.concatenate(all_bt, axis=0),
        'sigma_v2t': np.concatenate(all_sv2t, axis=0),
        'sigma_t2v': np.concatenate(all_st2v, axis=0),
        'alpha': np.concatenate(all_alpha, axis=0),
        'labels': np.concatenate(all_labels, axis=0),
        'preds':  np.concatenate(all_preds, axis=0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/cmdf/cmdf_final.yaml')
    ap.add_argument('--ckpt', default='checkpoints/cmdf/cmdf_final/best_model.pth')
    ap.add_argument('--out', default='results/features/cmdf_internals_full.npz')
    ap.add_argument('--gpu', default='3')
    ap.add_argument('--batch_size', type=int, default=8)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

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
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    model = CMDFNet(cfg)
    ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    sd = ckpt.get('model_state_dict', ckpt)
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    model = model.to(device).eval()

    print(f"Extracting full-test internals: {len(ds)} samples on cuda {args.gpu}")
    result = extract(model, loader, device)
    np.savez(args.out, **result)
    print(f"Saved → {args.out}")
    for k, v in result.items():
        print(f"  {k:12s} shape={v.shape}  dtype={v.dtype}")
    acc = (result['preds'] == result['labels']).mean()
    print(f"\nTest acc = {acc*100:.2f}%  (sanity check)")


if __name__ == '__main__':
    main()
