# DGFA-SeaDiff

**Degradation-Guided Frequency-Adaptive Restoration for Underwater Image Enhancement: Diffusion vs. Single-Step Conditioning**

PyTorch implementation, reproducible blind evaluation pipeline, and experiment configs.

---

## Key Highlights

- **Multi-Scale Degradation Prior Encoder (DPE):** Decoupled physical (`[J || T || d]`) and chromatic (`[I || H]`) stems generate a 4-stage degradation pyramid driving FiLM modulation, deep prior-guided cross-attention (stages 3–4), a bottleneck frequency branch, joint depth-degradation spatial attention, and gated skip fusion (`8,358,994` params, `+39.75%` over the `5,981,234`-param SeaDiff baseline **A0**).
- **Strictly Blind, Leak-Free Evaluation:** Zero ground-truth access during validation or testing; supports DPM-Solver++ / DDIM (`10/25/50` steps from pure noise) and direct `1-step` supervised restoration (`t = 0, x_t = I`, zero train–test mismatch).
- **16 / 16 Completed Experiments:** 3-seed controlled multi-domain comparisons (Waves 1 & 3, `10,634` identical paired training images) plus all 7 converged ablations (Wave 2: 5 leave-one-out + `M8` physics-stem removal + `M9` global histogram FiLM).

---

## Main Results (3-Seed Mean ± Std, Strictly Blind `best_macro.pt`)

| Model | Params | NFE | UIEB-100 PSNR (dB) | UIEB-100 SSIM | UIEB-100 MSE100 | EUVP-491 Dedup PSNR | H100 Latency (FPS) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Input (unprocessed) | — | — | 17.20 | 0.7783 | 2.828 | 17.59 | — |
| **A0** SeaDiff (DDIM-10) | 5.98M | 10 | 21.09 ± 0.08 | 0.8700 ± 0.0063 | 1.322 ± 0.015 | 23.68 ± 0.28 | 269.64 ms (3.71) |
| **DGFA-M (DDIM-10)** | 8.36M | 10 | 23.29 ± 0.34 | 0.8919 ± 0.0057 | 0.930 ± 0.037 | 24.10 ± 0.13 | 396.79 ms (2.52) |
| **DGFA-M (1-step)** | 8.36M | **1** | **23.42 ± 0.23** | **0.9049 ± 0.0052** | **0.799 ± 0.051** | **24.91 ± 0.03** | **20.71 ms (48.30)** |

*Paired two-sided Wilcoxon tests (3-seed per-image means):*
- **UIEB-100:** `DGFA-M (DDIM-10)` vs `A0`: **+2.20 dB** (`p = 6.61e-10`); `DGFA-M (1-step)` vs `A0`: **+2.33 dB** (`p = 5.75e-11`); `1-step` vs `DDIM-10`: `+0.13 dB` (`p = 0.623`).
- **EUVP-491 (dedup):** `DGFA-M (DDIM-10)` vs `A0`: **+0.42 dB** (`p = 1.04e-11`); `DGFA-M (1-step)` vs `A0`: **+1.23 dB** (`p = 1.13e-50`); `1-step` vs `DDIM-10`: **+0.81 dB** (`p = 9.50e-32`).

### Complete Wave 2 Ablations (`DGFA-M (1-step)`, seed 0, 40k iters)

| Variant | UIEB-100 PSNR (Δ) | SSIM | MSE100 | EUVP-491 PSNR (Δ) |
|---|---:|---:|---:|---:|
| **DGFA-M (1-step) (Full)** | **23.69** (—) | 0.9103 | 0.748 | 24.89 (—) |
| `− FiLM` | 22.01 (**−1.68**) | 0.8954 | 1.049 | 24.60 (−0.29) |
| `− Physics stem (M8)` | 23.16 (**−0.53**) | 0.9076 | 0.859 | **24.98 (+0.09)** |
| `− Spatial attention (SA)` | 23.20 (**−0.49**) | 0.9041 | 0.828 | 24.63 (−0.26) |
| `− Gated skip fusion` | 23.42 (−0.27) | 0.9100 | 0.805 | 24.82 (−0.07) |
| `− Frequency branch` | 23.46 (−0.23) | 0.9108 | 0.764 | 24.94 (+0.04) |
| `− Cross-attention (CA)` | 23.64 (−0.05) | 0.9113 | 0.773 | 24.73 (−0.16) |
| `+ Global hist. FiLM (M9)` | 23.26 (−0.43) | **0.9118** | **0.737** | 24.86 (−0.03) |

---

## Repository Structure

```text
DGFA-SeaDiff/
├── configs/
│   ├── ablation/               # Variant ladder configs (A0–A6)
│   ├── experiments/            # Wave 1 core runs + auto_generated/ (Waves 2–3)
│   └── legacy_runs/            # Pre-audit reference configs
├── data/                       # PyTorch Dataset loader (data.py; raw images gitignored)
├── depth_anything/             # Monocular depth estimator (Depth-Anything-Small)
├── docs/                       # Architecture notes, PROJECT_GUIDE.md, REVISION_PLAN.md
├── loss/                       # MSE, VGG perceptual, and color losses
├── models/                     # DGFA U-Net, DPE, conditioning blocks, diffusion & DPM-Solver++
├── results/revisions/          # Reproducible benchmark, ablation, and audit metrics (CSV/JSON)
├── src/                        # Config loader, trainer (blind val + cosine LR + resume), checkpointing
├── tests/                      # Unit & robustness test suite (pytest)
├── tools/                      # Master GPU queue, blind eval, latency benchmark, figure builders
├── utils/                      # Unified metrics (PSNR, SSIM, MSE100, UCIQE, UIQM), I/O helpers
├── train.py                    # Single-config training entry point
├── evaluate.py                 # Blind evaluation entry point (DDIM & 1-step)
├── conf.yml                    # Default configuration
├── requirements.txt            # Python dependencies
├── CITATION.cff                # Citation metadata
└── LICENSE                     # MIT License
```

*(Large local folders—`checkpoints/`, `dataset/`, `staged/`, `results/`, `venv/`, `export_packages/`, and `delete/`—are excluded via `.gitignore`.)*

---

## Installation

```bash
python -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Quick sanity check:

```bash
python -c "import models, loss, dataset; print('Imports OK')"
pytest tests/test_checkpoint_robustness.py tests/test_stage1.py tests/test_stage5.py tests/test_stage6.py
```

---

## Datasets

Experiments use **UIEB** (`700` train / `90` val / `100` test / `60` challenging), **EUVP** (`Scenes`, `Dark`, `ImageNet` — note: all three paired EUVP subsets are CycleGAN-synthesized), and **U45** (`45` no-reference images). Overlap auditing via SHA-256 and 64-bit dHash (`≤ 2`) defines deduplicated **EUVP-491**, **UIEB-98**, and **U45-32**.

See [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md) for staging layout (`staged/` / `data/`).

---

## Training & Blind Evaluation

```bash
# Train a single experiment (supports automatic resume from last.pt)
python train.py --config configs/experiments/run3_DGFA_M_supervised_1step.yml

# Run the automated 2-slot parallel Wave 1 -> 2 -> 3 queue + health monitor
python -u tools/run_gpu_master_queue.py

# Blind evaluation (example: DGFA-M 1-step or DDIM-10)
python evaluate.py --config configs/experiments/run3_DGFA_M_supervised_1step.yml \
  --checkpoint checkpoints/active/run3_DGFA_M_supervised_1step/best_macro.pt
```

---

## Pretrained Checkpoints

Weights are excluded from Git tracking. Publish `best_macro.pt` checkpoints (e.g., `run1_A0_seadiff_multidomain_ddim10`, `run2_DGFA_M_multidomain_ddim10`, `run3_DGFA_M_supervised_1step`, ~69–97 MB each) via **GitHub Releases** or **Zenodo** with a DOI.

---

## Citation

```bibtex
@article{chauhan2026dgfa,
  title={Degradation-Guided Frequency-Adaptive Restoration for Underwater Image Enhancement: Diffusion vs. Single-Step Conditioning},
  author={Chauhan, Shaili and Bajpai, Abhishek},
  year={2026}
}
```

## License

Released under the [MIT License](LICENSE).
