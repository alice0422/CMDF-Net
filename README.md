# CMDF-Net

**Cross-Modal Dynamic Fusion Network** for infrared–visible abnormal behavior recognition.

Shared I3D backbone + **CMFI** (CCM / CSA / AGF). On MIHAB (961 test clips): **Top-1 87.41%**.

> This repository contains **code, configs, and result summaries only**.  
> Dataset and model weights are **not** included (see [docs/DOWNLOAD.md](docs/DOWNLOAD.md)).

---

## Highlights

- Feature-level cross-modal fusion for RGB–Thermal video behavior recognition
- CMFI: channel modulation + spatial attention + adaptive gating
- Full baseline suite (single-stream, early/late fusion, MAM, CMX, CAINet) under a unified I3D protocol
- Demo script for paired thermal/visible video inference

---

## Repository layout

```text
.
├── train.py / test.py / demo.py
├── configs/                 # CMDF, baselines, ablations
├── models/                  # CMDF-Net + comparison models
├── data/                    # MIHAB dataloader
├── losses/
├── tools/                   # eval / viz / figure scripts
├── results/                 # RESULTS.md + classification reports (text)
├── docs/DOWNLOAD.md         # dataset & weight placement
├── cmdf_net_demo/           # lightweight Gradio demo package
├── checkpoints/             # put downloaded weights here
├── pretrained/pytorch-i3d/  # put rgb_imagenet.pt under models/
└── MIHAB_dataset/           # put datasets_all/ here
```

---

## Setup

```bash
git clone https://github.com/<YOUR_USERNAME>/CMDF-Net.git
cd CMDF-Net
pip install -r requirements.txt
```

Then place:

| Resource | Path |
|----------|------|
| I3D Kinetics RGB weights | `pretrained/pytorch-i3d/models/rgb_imagenet.pt` |
| MIHAB | `MIHAB_dataset/datasets_all/` |
| Trained checkpoints | `checkpoints/` (e.g. `checkpoints/cmdf/cmdf_final/best_model.pth`) |

Details: [docs/DOWNLOAD.md](docs/DOWNLOAD.md).

---

## Train

```bash
python train.py --config configs/cmdf/cmdf_final.yaml --gpu 0 --log_name cmdf_final.log

# baseline example
python train.py --config configs/baseline_v2/baseline_visible.yaml --gpu 0 --log_name visible.log
```

On Windows, if DataLoader prefetch fails, set `prefetch_factor: 0` in the YAML.

---

## Test

```bash
python test.py \
  --config configs/cmdf/cmdf_final.yaml \
  --checkpoint checkpoints/cmdf/cmdf_final/best_model.pth \
  --output_dir results/cmdf_final \
  --gpu 0
```

---

## Main results (MIHAB)

See [results/RESULTS.md](results/RESULTS.md).

| Method | Top-1 | Params | FLOPs | Latency |
|--------|-------|--------|-------|---------|
| Visible only | 76.38% | 12.31M | 34.2G | 12.1ms |
| Thermal only | 74.51% | 12.31M | 34.2G | 12.1ms |
| Late fusion | 80.12% | 24.62M | 68.4G | 22.8ms |
| MAM | 80.23% | 12.46M | 35.1G | 13.9ms |
| CAINet | 81.80% | 18.07M | 56.1G | 21.2ms |
| **CMDF-Net** | **87.41%** | **12.75M** | **37.4G** | **15.3ms** |

---

## Demo

```bash
cd cmdf_net_demo
# place best_model.pth under checkpoints/cmdf/cmdf_final/
python demo.py --gpu 0
```

---

## Citation

If you use this code, please cite the related MIHAB / multimodal surveillance literature and this repository.  
Author: Yang Yuxuan, School of Integrated Circuits and Electronics, Beijing Institute of Technology (Prof. Meijing Gao’s group).

---

## License

See [LICENSE](LICENSE).
