# Project Guide — DGFA-SeaDiff

A clean map of every folder, naming convention, configuration, and checkpoint.

## Naming Convention (Zero Ambiguity)

### Ablation Ladder (`configs/ablation/`)
| ID | Filename | Active Modules | Params |
|---|---|---|---:|
| **A0** | `A0_seadiff_baseline.yml` | Pure SeaDiff baseline (no DGFA modules) | 5,981,234 |
| **A1** | `A1_plus_dpe.yml` | A0 + Degradation Prior Encoder (DPE) | 6,957,458 |
| **A2** | `A2_plus_dpe_film.yml` | A1 + FiLM modulation | 7,605,466 |
| **A3** | `A3_plus_dpe_film_crossattn.yml` | A2 + Prior-guided cross-attention (`H/4, H/8`) | 7,735,484 |
| **A4** | `A4_plus_dpe_film_crossattn_freq.yml` | A3 + Bottleneck frequency branch | 7,753,214 |
| **A5** | `A5_plus_dpe_film_crossattn_freq_spatialattn.yml` | A4 + Joint depth-degradation spatial attention | 7,892,498 |
| **A6** | `A6_full_dgfa.yml` | A5 + Gated skip fusion (full DGFA architecture) | 8,358,994 |

### Main Experiments (`configs/experiments/` & `checkpoints/active/`)
All 3 Tier 2 experiments share the exact same **10,634-pair multi-domain split**, `bf16`, `batch_size=16`, `60,000 iters` (~90 epochs), `SAVE_LAST_EVERY=1000`, and **strictly blind validation** (no `gt_b` leakage):

| Folder / Config Name | Model | Training Mode | Val Selection Mode | Status |
|---|---|---|---|---|
| `run1_A0_seadiff_multidomain_ddim10` | A0 SeaDiff (5.98M) | Diffusion | Blind `DDIM-10` | Paused @ **24,000 / 60,000** (`best.pt` = 21.94 dB @ 10k) |
| `run2_DGFA_M_multidomain_ddim10` | Full DGFA (8.36M) | Diffusion | Blind `DDIM-10` | Queued next |
| `run3_DGFA_M_supervised_1step` | Full DGFA (8.36M) | Non-diffusion 1-step (`x_t = I, t = 0`) | Blind 1-step | Queued after Run 2 |

*(To resume Tier 2 from iter 24,000: `./venv/bin/python -u tools/run_tier2_core.py`.)*

### Legacy Pre-Audit Checkpoints (`checkpoints/legacy_pre_audit/`)
Kept only for audit reproducibility — all legacy validation metrics had `gt_b` target leakage in `x_t`:
- `DGFA_S_scenes_only_60k/` *(formerly `a6_improved`, trained on 2,685 scenes-only pairs)*
- `DGFA_M_multidomain_135k/` *(formerly `a7_all_euvp`, trained on 10,634 multi-domain pairs)*
- `DGFA_S_400k_val_leaked/` *(formerly `baseline/last.pt` — **NOT A0!** It is 8.36M DGFA `run_A6_final`, validated on `UIEB_test100`)*

## Folder Layout
- `configs/` — `ablation/` (A0–A6), `experiments/` (active Tier 2 Runs 1–3), `legacy_runs/`
- `checkpoints/` — `active/` (clean Tier 2), `legacy_pre_audit/`
- `results/` — `revisions/` (clean blind Tier 1 & Tier 2 outputs), `legacy_pre_audit/`
- `paper/` — Active IEEE TCSVT manuscript (`main.tex`, `references.bib`, `figures/`, `tables/`)
- `models/`, `loss/`, `data/`, `src/`, `utils/`, `depth_anything/` — Core PyTorch code
- `dataset/`, `staged/` — Raw and preprocessed 336×336 splits (**do not move**)
- `tools/`, `tests/` — Evaluation/orchestration scripts and pytest suite
- `docs/` — `PROJECT_GUIDE.md`, `REVISION_PLAN.md`, `DGFA_ARCHITECTURE.md`
- `delete/` — **All waste, duplicates, old zips, temp diagnostics, and pre-revision archives (~21.4 GB).** Safe to permanently delete (`rm -rf delete/`) once you confirm you no longer need the old backups.
