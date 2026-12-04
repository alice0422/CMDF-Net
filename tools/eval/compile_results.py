"""
汇总所有实验结果，生成 Markdown 表格 + LaTeX 表格

Usage: python tools/compile_results.py
Output: results/RESULTS.md
"""
import os
import sys
import torch
import yaml
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


# 实验注册：(显示名, checkpoint路径, config路径, 类型, 备注)
EXPERIMENTS = [
    # 单流基线
    ("Visible RGB Only", "checkpoints/baseline_v2/visible/best_model.pth",
     "configs/baseline_v2/baseline_visible.yaml", "Single-stream", "RGB"),
    ("Thermal RGB Only", "checkpoints/baseline_v2/thermal/best_model.pth",
     "configs/baseline_v2/baseline_thermal.yaml", "Single-stream", "RGB"),
    ("Flow-Visible Only", "checkpoints/baseline_v2/flow_visible/best_model.pth",
     "configs/baseline_v2/baseline_flow_visible.yaml", "Single-stream", "Motion"),
    ("Flow-Thermal Only", "checkpoints/baseline_v2/flow_thermal/best_model.pth",
     "configs/baseline_v2/baseline_flow_thermal.yaml", "Single-stream", "Motion"),

    # 简单融合
    ("Early Fusion (Average)", "checkpoints/baseline_v2/early_avg/best_model.pth",
     "configs/baseline_v2/baseline_early_avg.yaml", "Naive Fusion", "RGB pixel avg"),
    ("Early Fusion (Stack)", "checkpoints/baseline_v2/early_stack/best_model.pth",
     "configs/baseline_v2/baseline_early_stack.yaml", "Naive Fusion", "6ch concat"),
    ("Late Fusion (Score Avg)", None, None, "Naive Fusion", "Softmax average"),

    # 对比方法
    ("Dual-stream + Concat", "checkpoints/cmdf/compare_concat/best_model.pth",
     "configs/cmdf/compare_concat.yaml", "Comparison", "No learned fusion"),
    ("Early Stack + MAM", "checkpoints/baseline_v2/mam_v2/best_model.pth",
     "configs/baseline_v2/baseline_mam.yaml", "Comparison", "CBAM-style attention"),

    # SOTA 对比方法 (2023-2024 论文)
    ("CMX (T-ITS 2023)", "checkpoints/sota/cmx/best_model.pth",
     "configs/baselines_sota/cmx.yaml", "SOTA comparison", "CM-FRM + FFM"),
    ("CAINet (TMM 2024)", "checkpoints/sota/cainet/best_model.pth",
     "configs/baselines_sota/cainet.yaml", "SOTA comparison", "CACR module"),

    # 我们的方法
    ("CMDF-Net (Full, Ours)", "checkpoints/cmdf/cmdf_final/best_model.pth",
     "configs/cmdf/cmdf_final.yaml", "Proposed", "Full CMFI"),
]

# CMFI ablation — fig3_abl_* checkpoints with matched training recipe
ABLATION = [
    ("None (avg fusion)", "checkpoints/cmdf/fig3_abl_none/best_model.pth", "none"),
    ("Gate only", "checkpoints/cmdf/fig3_abl_gate/best_model.pth", "gate"),
    ("Channel only", "checkpoints/cmdf/fig3_abl_channel/best_model.pth", "channel"),
    ("Spatial only", "checkpoints/cmdf/fig3_abl_spatial/best_model.pth", "spatial"),
    ("Full (Channel + Spatial + Gate)", "checkpoints/cmdf/cmdf_final/best_model.pth", "full"),
]

# Loss ablation
LOSS_ABL = [
    ("Cross-Entropy", "checkpoints/cmdf/cmdf_final_ce/best_model.pth", "ce"),
    ("Focal Loss", "checkpoints/cmdf/cmdf_final/best_model.pth", "focal"),
]


def get_acc(ckpt_path):
    if ckpt_path is None or not os.path.exists(ckpt_path):
        return None
    try:
        c = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        return c.get('best_acc', None)
    except Exception as e:
        print(f"Error loading {ckpt_path}: {e}")
        return None


def get_param_count(ckpt_path):
    if ckpt_path is None or not os.path.exists(ckpt_path):
        return None
    try:
        c = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        sd = c.get('model_state_dict', {})
        sd = {k.replace('module.', ''): v for k, v in sd.items()}
        return sum(v.numel() for v in sd.values() if v.dtype in (torch.float32, torch.float16))
    except Exception:
        return None


def main():
    os.makedirs('results', exist_ok=True)

    # Special: late fusion accuracy from log
    late_fusion_acc = None
    if os.path.exists('logs/late_fusion_v2.log'):
        with open('logs/late_fusion_v2.log') as f:
            for line in f:
                if 'Accuracy:' in line:
                    import re
                    m = re.search(r'\(([\d.]+)%\)', line)
                    if m:
                        late_fusion_acc = float(m.group(1)) / 100.0

    lines = []
    lines.append("# CMDF-Net Experimental Results")
    lines.append("")
    lines.append("Dataset: MIHAB (60 videos, 6 classes, ~961 test samples from 18 videos)")
    lines.append("Evaluation: Top-1 accuracy on standard test split (seed=42, 70/30)")
    lines.append("")

    # ===== Table 1: Main Comparison =====
    lines.append("## Table 1: Main Results")
    lines.append("")
    lines.append("| Method | Type | Top-1 Acc | Notes |")
    lines.append("|--------|------|-----------|-------|")

    for name, ckpt, cfg, type_, note in EXPERIMENTS:
        if name == "Late Fusion (Score Avg)":
            acc = late_fusion_acc
        else:
            acc = get_acc(ckpt)
        acc_str = f"**{acc*100:.2f}%**" if acc else "—"
        marker = " 🏆" if "Ours" in name else ""
        lines.append(f"| {name}{marker} | {type_} | {acc_str} | {note} |")

    lines.append("")

    # ===== Table 2: Ablation =====
    lines.append("## Table 2: Ablation Study (CMFI Components)")
    lines.append("")
    lines.append("| CMFI Variant | Top-1 Acc |")
    lines.append("|--------------|-----------|")
    for name, ckpt, mode in ABLATION:
        acc = get_acc(ckpt)
        acc_str = f"{acc*100:.2f}%" if acc else "—"
        marker = " 🏆" if "Full" in name else ""
        lines.append(f"| {name}{marker} | {acc_str} |")
    lines.append("")

    # ===== Table 3: Loss Ablation =====
    lines.append("## Table 3: Loss Function Ablation")
    lines.append("")
    lines.append("| Loss | Top-1 Acc |")
    lines.append("|------|-----------|")
    for name, ckpt, kind in LOSS_ABL:
        acc = get_acc(ckpt)
        acc_str = f"{acc*100:.2f}%" if acc else "—"
        lines.append(f"| {name} | {acc_str} |")
    lines.append("")

    # ===== Improvement Analysis =====
    proposed_acc = get_acc("checkpoints/cmdf/cmdf_final/best_model.pth")
    if proposed_acc:
        visible_acc = get_acc("checkpoints/baseline_v2/visible/best_model.pth")
        thermal_acc = get_acc("checkpoints/baseline_v2/thermal/best_model.pth")
        early_stack = get_acc("checkpoints/baseline_v2/early_stack/best_model.pth")
        mam_acc = get_acc("checkpoints/baseline_v2/mam_v2/best_model.pth")

        lines.append("## Improvement Analysis")
        lines.append("")
        lines.append(f"**CMDF-Net Top-1 Accuracy: {proposed_acc*100:.2f}%**")
        lines.append("")
        if visible_acc:
            lines.append(f"- vs. Visible Only: **+{(proposed_acc-visible_acc)*100:.2f}%**")
        if thermal_acc:
            lines.append(f"- vs. Thermal Only: **+{(proposed_acc-thermal_acc)*100:.2f}%**")
        if early_stack:
            lines.append(f"- vs. Early Stack: **+{(proposed_acc-early_stack)*100:.2f}%**")
        if mam_acc:
            lines.append(f"- vs. MAM (existing): **+{(proposed_acc-mam_acc)*100:.2f}%**")
        if late_fusion_acc:
            lines.append(f"- vs. Late Fusion: **+{(proposed_acc-late_fusion_acc)*100:.2f}%**")
        lines.append("")

    # ===== Model size =====
    lines.append("## Model Complexity")
    lines.append("")
    lines.append("| Method | Parameters |")
    lines.append("|--------|------------|")
    for name, ckpt, cfg, type_, note in EXPERIMENTS:
        if ckpt is None:
            continue
        params = get_param_count(ckpt)
        if params:
            lines.append(f"| {name} | {params/1e6:.2f}M |")
    lines.append("")

    out_path = "results/RESULTS.md"
    with open(out_path, 'w') as f:
        f.write('\n'.join(lines))
    print(f"Saved → {out_path}")
    print()
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
