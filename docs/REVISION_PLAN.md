# TCSVT Revision Plan — DGFA-SeaDiff

**Generated:** 2026-12-27  
**Status:** Planning & audit complete; **no GPU jobs launched and no manuscript edits applied yet.**  
**Active Manuscript Source of Truth:** `paper_writing_folder/` (`main.tex`, `references.bib`, `figures/`, `tables/`, `results_audit/`)  
> *Note on Overleaf sync:* Your pasted LaTeX is a slightly newer Overleaf edit of `paper_writing_folder/main.tex` (uses `figures_overleaf/`, labels models `DGFA-Scenes (A6)` / `Proposed DGFA (A7)`, adds color loss to Algorithm 1). Reconcile into one canonical `.tex` before applying Tier 3 edits.

---

## Executive Summary of Codebase Audit (Critical Findings)

| # | Severity | Finding | Exact Evidence |
|---|----------|---------|----------------|
| **C1** | **CRITICAL (NEW — beyond review)** | **Ground-truth target leakage (`gt_b` fed into `x_t` at `t=0`) in evaluation AND validation!** Both `evaluate.py`, `tools/evaluate.py`, `tools/evaluate_A7_final.py`, and `Trainer._validate_loader` pass `gt_b` as `x` to `network(gt_b, img_b, hist_b, depth_b, t=0, diffusion)`. At `t=0`, `beta[0]=1e-6` gives `sqrt(alpha_bar_0) = 0.99999946` and `sqrt(1 - alpha_bar_0) = 0.00100662`, so `noisy_image` is literally `0.99999946 * GT + 0.001 * noise`. Only `run_full_paper_metrics.py:67` uses blind `in_img` (and U45 has no GT). All reported paired FR metrics (`24.82`, `29.89`, `32.72`, `35.47`, `36.28`, `34.97`, `34.30`) came from `tools/evaluate.py` (`metrics_summary.json` schema match). **Every existing checkpoint MUST be re-evaluated blindly (`x = I`) BEFORE any claims are made!** | [evaluate.py](file:///home/user1/FINAL_YEAR_27/SHAILI/DGFA-SeaDiff/evaluate.py#L209-L225), [tools/evaluate.py](file:///home/user1/FINAL_YEAR_27/SHAILI/DGFA-SeaDiff/tools/evaluate.py#L199-L215), [src/trainer.py](file:///home/user1/FINAL_YEAR_27/SHAILI/DGFA-SeaDiff/src/trainer.py#L783-L789), [models/dgfa/docdiff.py](file:///home/user1/FINAL_YEAR_27/SHAILI/DGFA-SeaDiff/models/dgfa/docdiff.py#L113-L115), [run_full_paper_metrics.py](file:///home/user1/FINAL_YEAR_27/SHAILI/DGFA-SeaDiff/run_full_paper_metrics.py#L67) |
| **C2** | **CRITICAL (M6)** | **`checkpoints/baseline/last.pt` is NOT A0 (5.98M)!** It is `run_A6_final` (`model_type: dgfa`, **8,359,003 params**, 414 tensors, **400,000 iters**, `USE_COLOR_LOSS: False`), trained on `UIEB_train790 + EUVP_scenes_train` and validated on **`UIEB_test100`** (selection leakage). No converged 5.98M A0 checkpoint exists anywhere in `checkpoints/`. | `checkpoints/baseline/last.pt`, [results/baseline_provenance.md](file:///home/user1/FINAL_YEAR_27/SHAILI/DGFA-SeaDiff/results/baseline_provenance.md) |
| **C3** | **HIGH (M6)** | **Fig. 4 Sample 837 identical metric bug is a hardcoded copy-paste in the plotting script.** In `results/baseline/eval_test/selected_samples/metrics_per_image.csv`, Baseline on `837_img_.png` is **25.4241 dB / 0.9619 SSIM** (NOT 24.48 / 0.969). Pixel diff confirms `max|base - a6| = 0.117647`. On `865_img_.png`, the 400k-iter `run_A6_final` checkpoint actually scored **37.68 dB / 0.9868** (beating A6-improved 34.15 dB and A7 33.49 dB). | [tools/build_all_paper_figures.py](file:///home/user1/FINAL_YEAR_27/SHAILI/DGFA-SeaDiff/tools/build_all_paper_figures.py#L286), `results/baseline/eval_test/selected_samples/metrics_per_image.csv` |
| **C4** | **HIGH (M8)** | **`BETA_LOSS : 50` is completely dead code.** `src/trainer.py:321` assigns `self.beta_loss = config.BETA_LOSS` and **never uses it**; `DGFA_DocDiff.forward()` doesn't even return `pred_beta`. `Beta_UNet` is trained purely end-to-end (no direct attenuation supervision). | [src/trainer.py](file:///home/user1/FINAL_YEAR_27/SHAILI/DGFA-SeaDiff/src/trainer.py#L321), [models/dgfa/docdiff.py](file:///home/user1/FINAL_YEAR_27/SHAILI/DGFA-SeaDiff/models/dgfa/docdiff.py#L118-L124) |
| **C5** | **HIGH (M2 / Table VI)** | **A7 checkpoint iterations mismatch Table VI.** `checkpoints/a7_all_euvp/best.pt` is at **iteration 135,000** (`last.pt` at **400,000**), NOT 60k/75k. Only `a6_improved/best.pt` is at 60k (`last.pt` at 75k). Also Table VII labels EUVP as `N = 515`, whereas A7's deduplicated counts in Table IX / `results/leakage_check.md` sum to `242 + 158 + 99 = 499` (16 near-duplicates removed; U45 also removed 4 near-duplicates: 45 → 41). | `checkpoints/a7_all_euvp/best.pt`, [results/leakage_check.md](file:///home/user1/FINAL_YEAR_27/SHAILI/DGFA-SeaDiff/results/leakage_check.md) |
| **C6** | **MEDIUM (M1)** | **Multi-step sampling already exists in the repo** (`GaussianDiffusion.forward(..., steps=N)` and `Trainer._dpm_sample` using `DPM_Solver` with `algorithm_type="dpmsolver++"`, `model_type="x_start"`, `order=1` ≡ DDIM), but is **not wired into `evaluate.py` or `tools/evaluate.py`**. | [models/diffusion/gaussian_diffusion.py](file:///home/user1/FINAL_YEAR_27/SHAILI/DGFA-SeaDiff/models/diffusion/gaussian_diffusion.py#L106-L166), [src/trainer.py](file:///home/user1/FINAL_YEAR_27/SHAILI/DGFA-SeaDiff/src/trainer.py#L525-L549) |
| **C7** | **MEDIUM (M7)** | **UIEB Challenging-60 (`staged/UIEB_chall60`) is already staged** (60 images, `input/`, `depth/`, `histo/`) and wired in `run_evaluation.sh` and `run_batch_eval.py`, but was never executed for A6/A7. Also note `utils/metrics.py` divides `sigma_c`/`con_l` by 100 while leaving `mu_s` unscaled in `uciqe`, uses finite differences in `_uism`, and omits 10% alpha-trimming in `_uicm`. | [utils/metrics.py](file:///home/user1/FINAL_YEAR_27/SHAILI/DGFA-SeaDiff/utils/metrics.py#L204-L345), [run_evaluation.sh](file:///home/user1/FINAL_YEAR_27/SHAILI/DGFA-SeaDiff/run_evaluation.sh#L81-L88) |
| **C8** | **MEDIUM (M9)** | **Histogram `[I ∥ H]` is spatially convolved in two places:** `build_degradation_stacks()` (`color = cat([underwater, hh], dim=1)`) → `color_stem = Conv2d(6, 32, 3, 1, 1)` and `x_cat = cat([noisy, cond_det, J, hist], dim=1)`. | [models/dgfa/degradation_encoder.py](file:///home/user1/FINAL_YEAR_27/SHAILI/DGFA-SeaDiff/models/dgfa/degradation_encoder.py#L160), [models/dgfa/docdiff.py](file:///home/user1/FINAL_YEAR_27/SHAILI/DGFA-SeaDiff/models/dgfa/docdiff.py#L115) |

---

## Inventory Snapshot (Phase 1 & Phase 2 Verification)

### Repository Cleanup Completed
- **Git status:** Directory is **not a git repository** (no `.git/` found). **No `git init` was run automatically** because `_archive/` is **21 GB** and is not yet in `.gitignore`. Recommendation: add `_archive/` to `.gitignore` and run `git init && git checkout -b revision/tcsvt-fixes` if you want version control going forward. (Note: full tarball backups already exist in `../`.)
- **Archived clutter:**
  - `_archive/zips/`: `paper_figures_only.zip`, `paper_writing_folder.zip`, `paper_writing_package.zip`, `results_tables_only.zip`
  - `_archive/pre_revision_paper/`: `paper/`, `paper_final_build/`, `FINAL_REPORT.md`, `FINAL_REPORT_3.md`
- **Kept in place (active runtime dependencies):**
  - `staged/` — **NOT clutter**; actively referenced by `configs/runs/run_A6_*.yml` and `configs/runs/run_A7_all_EUVP.yml`.
  - `paper_writing_folder/` — complete latest local manuscript (strict superset of `paper_final_build/`).
- **Created output folders:** `results/revisions/{m1_sampling,m2_baselines,m3_ablations,m6_audit,m7_noref}`
- **Sanity check:**
  - `./venv/bin/python -c "import models, loss, dataset"` → **PASS**
  - `pytest tests/` → **9 passed, 5 failed** (pre-existing stale paths in `tests/test_checkpoint_robustness.py`, looking for `configs/ablation_A0.yml` and `configs/run_A6_balanced.yml` instead of `configs/ablation/` and `configs/runs/`).
- **Stale script paths to note:** `tools/{build_all_paper_figures,build_all_paper_tables,measure_model_params_and_latency,compute_robust_stats_and_sample_table,build_paper_writing_packages}.py` still write to `paper/new_assets/...`. Repoint to `results/revisions/` or `paper_writing_folder/` when regenerating.

### Hardware & Measured Training Speed
- **GPU:** `NVIDIA H100 NVL` (95,830 MiB VRAM)
- **CPU:** `Intel(R) Xeon(R) Gold 6430` (128 logical CPUs / 2 threads per core; benchmark script sets `torch.set_num_threads(4)`)
- **Measured H100 throughput (FP32, `BATCH_SIZE=5`, `336×336`):** median **`0.204 s/iter`** (p10 `0.185`, p90 `0.535`) from `results/run_A6_improved/metrics/training_history.csv`:
  - `75,000 iters` ≈ **4.25 h** (FP32 `bs=5`) or **~1.5–2.0 h** (bf16 `USE_AMP=True, bs=16`)
  - `135,000 iters` ≈ **7.65 h** (FP32 `bs=5`) or **~2.7–3.5 h** (bf16 `bs=16`)
  - `400,000 iters` ≈ **22.7 h** (FP32 `bs=5`) or **~8–10 h** (bf16 `bs=16`)

### Saved Checkpoints (`checkpoints/`)
| Path | Actual Model | Params | Iter | Best Val PSNR | `USE_COLOR_LOSS` | Notes |
|------|-------------|--------|------|---------------|------------------|-------|
| `checkpoints/a6_improved/best.pt` | DGFA (A6) | 8,359,003 | 60,000 | 29.48 dB* | `True` | Disjoint `UIEB_train700 + Scenes_1985` |
| `checkpoints/a6_improved/last.pt` | DGFA (A6) | 8,359,003 | 75,000 | 29.48 dB* | `True` | `last_true.pt` is identical copy |
| `checkpoints/a7_all_euvp/best.pt` | DGFA (A7) | 8,359,003 | 135,000 | 35.01 dB* | `True` | Multi-domain 10,634 pairs (Table VI wrongly says 60k/75k) |
| `checkpoints/a7_all_euvp/last.pt` | DGFA (A7) | 8,359,003 | 400,000 | 35.01 dB* | `True` | `last_true.pt` is identical copy |
| `checkpoints/baseline/last.pt` | **DGFA (`run_A6_final`)** | 8,359,003 | 400,000 | 25.27 dB* | `False` | **NOT A0!** Validated on `UIEB_test100` (leaked!) |

*\*All validation PSNRs above were computed with `_validate_loader` passing `gt_d` into `x_t` at `t=0` (Finding C1).*

### Dataset Splits (`staged/`)
- **Training:** `UIEB_train700` (700), `EUVP_scenes_train1985` (1,985), `EUVP_dark_train_A7` (4,768), `EUVP_imagenet_train_A7` (3,181) → **Total A7 = 10,634**; **Total A6 = 2,685**
- **Validation:** `UIEB_val90` (90), `EUVP_scenes_val100` (100), `EUVP_dark_val_A7` (530), `EUVP_imagenet_val_A7` (354) → **Total A7 = 1,074**; **Total A6 = 190**
- **Full-Reference Test:** `UIEB_test100` (100), `EUVP_dark_test` (250; 242 clean), `EUVP_imagenet_test` (165; 158 clean), `EUVP_scenes_test` (100; 99 clean), `EUVP_test515` (515; 499 clean)
- **No-Reference Test:** `U45_eval` (45; 41 clean), `UIEB_chall60` (60; never evaluated yet)
- **SUIM-E (`dataset/SUIM-E`):** Local extract contains only raw JPGs (`train_val`: 1,525, `test`: 110) with no paired GT references (`m10`).

---

## Tier 1 — Immediate Fixes & Inference-Only Audits (Low Compute: ~15–60 min on H100)

These require **no retraining** and must run **first** so you know the true blind performance of your existing checkpoints before committing GPU hours to Tier 2.

1. **Fix the `gt_b` target leakage bug (Finding C1) — Code patch (~15 lines):**
   - `evaluate.py:222`: replace `gt_b` with `img_b` in `network(img_b, img_b, ...)`.
   - `tools/evaluate.py:212`: replace `gt_b` with `img_b` in `network(img_b, img_b, ...)`.
   - `src/trainer.py:785` (`_validate_loader`): replace `gt_d` with `img_d` (or add a proper DDIM validation option).
   - Add `--inference_mode {blind_t0, ddim}` and `--ddim_steps {10,25,50}` flags to `evaluate.py` / `tools/evaluate.py` calling `DPM_Solver` (`algorithm_type="dpmsolver++"`, `model_type="x_start"`, `order=1` ≡ DDIM) starting from pure Gaussian noise `x_T ~ N(0, I)`.
   - Save outputs to `results/revisions/m1_sampling/` and `results/revisions/m6_audit/`.

2. **Re-evaluate existing checkpoints (`a6_improved/best.pt`, `a7_all_euvp/best.pt`, `baseline/last.pt`) under TRUE blind `x = I` AND DDIM (10 / 25 / 50 steps) (M1a, M1c, C1):**
   - Benchmarks: `UIEB_test100`, `EUVP_dark_test`, `EUVP_imagenet_test`, `EUVP_scenes_test`, `EUVP_test515` (report both `N=515` and deduplicated `N=499`).
   - Also compute **native-resolution** metrics (`m6`) by bilinearly upsampling the `336×336` enhanced output (or running tiled inference) back to each image's original `(H, W)` and comparing against native-res GT.
   - **Est. H100 runtime:** `blind_t0` ≈ **~2 min** total for all 3 checkpoints × 615 images; `DDIM-10/25/50` ≈ **~15–40 min** total (615 images × 85 NFE × ~14.6 ms ≈ 12.7 min per checkpoint).
   - **Go/No-Go gate:** Inspect true blind `t=0` vs `DDIM-10/25/50` PSNR/SSIM immediately! If `blind_t0` collapses (because training never saw `t=0, x_t=I`), DDIM sampling is the **true** model performance and you must train a clean `x_t=I` / regression baseline in Tier 2.

3. **Fix M6 Fig. 4 & audit script bugs:**
   - Remove hardcoded `"Baseline": "PSNR: 24.48 dB | SSIM: 0.969"` in `tools/build_all_paper_figures.py:286`; read all displayed PSNR/SSIM dynamically from `metrics_per_image.csv`.
   - Fix stale config paths in `tests/test_checkpoint_robustness.py` (`configs/ablation/` and `configs/runs/`) and repoint `tools/build_all_paper_*.py` away from archived `paper/new_assets/`.
   - Write per-image metrics for **both** A6 and A7 (and later true A0) into Table VIII (`m3`).

4. **Run No-Reference evaluation (`U45_eval` + `UIEB_chall60`) with unified metrics (M7):**
   - Run `a6_improved/best.pt`, `a7_all_euvp/best.pt`, and `baseline/last.pt` on `staged/UIEB_chall60` (60 images) and `staged/U45_eval` (45 / 41 clean) using `results/revisions/m7_noref/`.
   - Re-verify `utils/metrics.py` `uciqe` and `uiqm` implementations against the canonical Yang & Sowmya (2015) / Panetta et al. (2016) formulas (or switch to a standard reference implementation and re-run **all** methods, including unprocessed inputs).
   - Add **URanker** / **MUSIQ** (via `pyiqa`, after dependency check) if weights are obtainable.
   - **Est. H100 runtime:** **< 2 min** (`blind_t0`), **~5 min** (`DDIM-25`).

5. **Fair CPU/GPU latency benchmark (M1c, m7):**
   - Re-run latency on the **same NVIDIA H100 NVL** (and `Intel(R) Xeon(R) Gold 6430`, 4 threads) for:
     - `A0 (5.98M)` at `NFE = 1, 10, 25, 50, 1000`
     - `DGFA (8.36M)` at `NFE = 1, 10, 25, 50, 1000`
   - **Est. H100 runtime:** **~3 min**.

6. **Prepare standard external benchmarks (M2, M5):**
   - Obtain **UIEB T90** split (standard 800 train / 90 test) and **LSUI** (real-paired underwater benchmark, Peng et al. TIP 2023) to replace CycleGAN-only EUVP as primary real-paired evidence.
   - Optionally obtain official **SUIM-E** GT references (or drop SUIM-E mention from paper per `m10`).

---

## Tier 2 — Required GPU Training Runs (High Compute on H100 NVL)

> **Important:** Do NOT reuse `best.pt` selected via the leaked `_validate_loader` (Finding C1). After patching `src/trainer.py`, re-run cleanly with `SEED` control. Existing configs `configs/baseline_noDGFA_A6recipe.yml` and `configs/baseline_noDGFA_A7recipe.yml` are already present for pure 5.98M SeaDiff (`MODEL_TYPE: 'seadiff'`).
>
> *Speedup tip:* Enabling `USE_AMP: True` (`bf16`) and `BATCH_SIZE: 16` on H100 reduces runtimes by ~2–2.5× compared to the FP32 `bs=5` estimates below (verify parity on 1 short run first).

| # | Experiment | Addresses | Config / Action | Est. H100 Time (FP32 bs=5 / bf16 bs=16) |
|---|------------|-----------|-----------------|-----------------------------------------|
| **2.1** | **Converged A0 (SeaDiff 5.98M) on A7 multi-domain (10,634 pairs)** | **M2, M3, M4** *(single most important missing run!)* | `configs/baseline_noDGFA_A7recipe.yml` (fix `_validate_loader` first; 135k–150k iters) | ~7.7–8.5 h / **~3–3.5 h** |
| **2.2** | **Converged A0 (SeaDiff 5.98M) on A6 scenes-only (2,685 pairs)** | **M2, M4** | `configs/baseline_noDGFA_A6recipe.yml` (75k iters, match A6) | ~4.3 h / **~1.7 h** |
| **2.3** | **Plain non-diffusion supervised DGFA U-Net** (no noise, no `t`, `x_t = I`, MSE + 0.1 VGG + 0.05 Color) | **M1b** *(proves whether diffusion training helps at all!)* | New flag `SUPERVISED_REGRESSION: True` in `src/trainer.py` + copy of `run_A7_all_EUVP.yml` (135k iters) | ~7.7 h / **~3 h** |
| **2.4** | **Retrained DGFA (A7 & A6) with clean blind validation** (optionally also train with explicit `t=0, x_t=I` mixture per M1d) | **C1, M1d** | `run_A7_all_EUVP.yml` (135k iters) & `run_A6_improved.yml` (75k iters) | ~12 h / **~4.8 h** |
| **2.5** | **Converged Ablation Ladder (same 10,634 pairs, 75k–135k iters):** add-one from A0 (`+DPE`, `+FiLM`, `+CA`, `+Freq`, `+SA`, `+Gate`) + leave-one-out from full DGFA | **M3, M8, M9** | `configs/ablation/ablation_A1..A5.yml` updated to A7 data + 2 extra prior ablations: (i) drop/replace `J, T, d` (physical stem, M8), (ii) global MLP/FiLM encoder for `H` vs spatial `[I ∥ H]` (M9) | ~8 runs × ~4.3 h = ~34 h / **~14 h** *(or ~7 h at 75k iters w/ bf16)* |
| **2.6** | **3-seed statistical runs (seeds `0, 1, 2`)** for headline models (`A0`, `DGFA-M`, regression baseline) + Wilcoxon signed-rank test on per-image PSNR | **M10** | 2 extra seeds × 3 models | ~46 h / **~18 h** |
| **2.7** | **External competitor baselines retrained on identical splits** (e.g., U-shape Transformer, PA-Diff, plus SeaDiff = 2.1/2.2) at both data levels + **UIEB T90** & **LSUI** evaluation | **M2, M5** | Official repos trained on exact `staged/` splits (+ UIEB T90) | ~15–25 h depending on baselines |

**Total Tier 2 Budget (recommended core subset: 2.1–2.4 + leave-one-out 2.5 + 3 seeds 2.6):** ~100–120 h FP32 `bs=5`, or **~40–48 h with `bf16 + bs=16` on H100 NVL**.

---

## Tier 3 — Pure LaTeX, Factual & Citation Fixes (Zero Compute)

Wait until Tier 1 & Tier 2 numbers are finalized before updating numeric tables, **but** apply these factual/structural fixes to the canonical `.tex` and `references.bib`:

### Factual & Technical Corrections
- **M5 (EUVP Dataset Description — Table V, Sec. V-A, Sec. VI-C, Table IX):**
  - Replace `"Synchronized dual-camera rig ocean trials"` for EUVP-Scenes with CycleGAN-synthesized paired generation matching Islam et al. (RAL 2020) across **all three** EUVP subsets (`Scenes`, `Dark`, `ImageNet`).
  - Rewrite Sec. VI-C: remove the claim that Dark/ImageNet artifacts "natural ocean imagery does not contain"; explicitly note that high EUVP-Dark PSNR (e.g., 40.23 dB median) largely reflects inverting the CycleGAN mapping when trained on the same generator's outputs. Make **UIEB T90** and **LSUI** the primary real-paired benchmarks.
- **M8 (`lambda_beta = 50` — Sec. IV-B):** Remove the false claim of "direct attenuation supervision ($\lambda_\beta = 50$)" unless you actually add a target/loss in code. Document accurately that `Beta-UNet` is optimized end-to-end only via the downstream restoration loss (`self.beta_loss` is unused). Also explicitly discuss the scale ambiguity of relative Depth-Anything depth in `T = exp(-β·d)`.
- **M9 (Histogram conditioning — Sec. III-A, IV-C):** Either justify why 2D `[I ∥ H]` spatial convolution is inherited from SeaDiff and note its lack of spatial correspondence, or replace with the ablated global histogram encoder.
- **M2 (Test set count — Table VII, Abstract):** Clearly state **`N = 499` deduplicated** (242 + 158 + 99) wherever near-duplicates are excluded, and also report **`N = 515` full** in a paired row/footnote so readers can compare apples-to-apples. Fix A7 checkpoint iteration in Table VI (`135k` best / `400k` total, not `60k / 75k` — or re-update after Tier 2 runs).
- **M7 (Table X bolding & metrics):** Fix bolding so **highest** (not lowest!) UCIQE/UIQM is bolded; add `UIEB Challenging-60`; compute baseline UCIQE/UIQM with the **exact same** implementation (do not list SeaDiff's incompatible `0.609 / 0.752` in the same numeric comparison block without clear separation).
- **M1 & M4 (Framing — Abstract, Sec. I, III-B, Algorithm 2, Sec. VI-A, VI-F, VII):** Separate **architecture gain** (DGFA vs A0 on identical data) from **data gain** (multi-domain 10,634 vs scenes-only 2,685). State inference mode honestly (deterministic single-step `t=0` vs DDIM `10/25/50`). Update runtime table (`Table XI`) to matched hardware (`H100 NVL`) and matched NFE.

### Minor & Editorial Fixes (`m2`–`m12`, `c1`–`c5`)
- **m2:** Unify stage indexing to **1–4** everywhere (replace `"Stage 0"` in Sec. IV-I with `"Stage 1"`).
- **m3:** Include per-image metrics for **both** A6 and A7 (and converged A0) in Table VIII.
- **m4:** Reconcile `fig1_architecture.png` labels (`"Baseline Conditioning Formulation"` and `H/2, H/4`) with text (`H/4, H/8` cross-attention).
- **m5:** State explicitly in Sec. V-B / Table VI that fixed `lr=1e-4` (no schedule) is used and that checkpoint selection on mixed UIEB + EUVP validation biases toward those domains.
- **m6:** Add native-resolution metrics alongside `336×336` bilinear metrics.
- **m7:** Specify exact CPU model & thread count: `Intel(R) Xeon(R) Gold 6430`, `torch.set_num_threads(4)`.
- **m8:** Remove `"IEEE Transactions on Circuits and Systems for Video Technology, 2026"` from `\markboth` (use submission placeholder / omit publication year).
- **m9:** Drop `"Dr."` from `Abhishek Bajpai` and add corresponding author email.
- **m10:** Clarify SUIM-E omission as `"paired enhancement references are absent in our local copy"` (or remove sentence / add official SUIM-E).
- **m11:** Remove `Fig. 3` (duplicates Table VII) or replace with a non-redundant visual (e.g., DDIM steps vs PSNR curve or architecture-vs-data scatter).
- **m12:** Add a **Code & Checkpoint Availability** section (GitHub URL + Zenodo DOI).
- **c1:** Rewrite Abstract after Tier 2 to separate architecture vs data gains and describe inference accurately.
- **c2:** Expand Table I to add `DACA-Net`, `AquaDiff`, `UW-DiffPhys`, `UIEDP`, plus columns for **Training Data** and **Inference Steps (NFE)**.
- **c3:** Shorten Sec. IV-I attention memory analysis to two sentences + a compact table row.
- **c4:** Add competitor visual columns (SeaDiff + ≥1 transformer, e.g., U-shape Transformer) to Figs. 4–6.
- **c5:** Standardize naming across the entire paper: e.g., **`DGFA-S`** (scenes-only, 2,685 pairs) and **`DGFA-M`** (multi-domain, 10,634 pairs), reserving `A0–A6` strictly for the ablation ladder.

### Missing Citations to Verify & Add to `references.bib` (`D`)
1. C. Huang et al., *"DACA-Net: A Degradation-Aware Conditional Diffusion Network for Underwater Image Enhancement,"* ACM MM 2025 (`arXiv:2507.22501`).
2. A. Shaahid and M. Behzad, *"AquaDiff: Diffusion-Based Underwater Image Enhancement for Addressing Color Distortion,"* `arXiv:2512.14760`.
3. *UW-DiffPhys*: *"Underwater Image Enhancement with Physical-based Denoising Diffusion Implicit Models,"* `arXiv:2409.18476` *(verify exact author list & venue before citing)*.
4. *UIEDP*: Underwater image enhancement with a diffusion prior *(cited inside PA-Diff, `arXiv:2403.01497`; verify exact title, authors, venue)*.
5. **LSUI / U-shape Transformer:** L. Peng, C. Zhu, and L. Bian, IEEE TIP 2023 *(already in `references.bib`; cite for LSUI real-paired evaluation)*.
6. *PG-TIE*: *"Physics-Guided Temporal Underwater Image Enhancement Using Implicit Neural Representations and Diffusion Models,"* J. Mar. Sci. Eng. 2026 *(future-work citation)*.
7. **Consistency Models:** Y. Song, P. Dhariwal, M. Chen, and I. Sutskever, *"Consistency Models,"* ICML 2023 *(verify exact pages/proceedings; positions single-step inference properly)*.

---

## Recommended Next Action (Waiting for Approval)
Please confirm:
1. Whether to run **Tier 1 immediately** (patch the `gt_b` target leakage bug in `evaluate.py` / `tools/evaluate.py` / `src/trainer.py`, wire `DDIM 10/25/50`, re-evaluate existing `a6_improved`, `a7_all_euvp`, and `baseline` checkpoints blindly on UIEB-100 / EUVP / Chall-60 / U45 + native-res + matched H100 latency).
2. Which **canonical `.tex`** file to treat as master (`paper_writing_folder/main.tex` vs pasting your Overleaf version over it).
3. Which **Tier 2** compute budget you approve (`bf16 bs=16` vs `FP32 bs=5`, 1 seed vs 3 seeds, which ablations/competitors).
