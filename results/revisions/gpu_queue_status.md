# GPU Master Queue Dashboard

**Updated:** `2026-12-31T05:37:27Z` | **Active Wave:** `COMPLETE` | **Wave 2 Mode:** `supervised_1step`

| Wave | Job | Status | Iter | Loss | Macro PSNR | UIEB-90 | Scenes | Best Macro | Verdict / Note |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| W1 | `run1_A0_seadiff_multidomain_ddim10` | **DONE** | 60200/60000 | 0.1028 | 23.34 | 21.83 | 27.19 | 23.54@55000 | PLATEAUING  |
| W1 | `run2_DGFA_M_multidomain_ddim10` | **DONE** | 50000/60000 | 0.0863 | 23.84 | 24.42 | 27.72 | 24.53@30000 | CONVERGED (EARLY_STOP)  |
| W1 | `run3_DGFA_M_supervised_1step` | **DONE** | 55100/60000 | 0.1072 | 24.99 | 24.48 | 28.07 | 25.00@45000 | CONVERGED (EARLY_STOP)  |
| W2 | `abl_minus_FiLM` | **DONE** | 40000/40000 | 0.0971 | 24.21 | 22.32 | 27.56 | 24.49@25000 | CONVERGED (EARLY_STOP)  |
| W2 | `abl_minus_CA` | **DONE** | 40500/40000 | 0.1075 | 24.80 | 24.22 | 27.87 | 24.93@35000 | PLATEAUING  |
| W2 | `abl_minus_Freq` | **DONE** | 40500/40000 | 0.1075 | 24.98 | 24.77 | 27.91 | 25.03@35000 | PLATEAUING  |
| W2 | `abl_minus_SA` | **DONE** | 40600/40000 | 0.1033 | 24.85 | 24.38 | 27.78 | 24.91@30000 | PLATEAUING  |
| W2 | `abl_minus_Gate` | **DONE** | 40500/40000 | 0.0940 | 24.82 | 24.28 | 27.89 | 24.93@30000 | PLATEAUING  |
| W2 | `abl_no_physics_stem` | **DONE** | 40200/40000 | 0.0898 | 24.81 | 23.94 | 27.92 | 24.96@30000 | PLATEAUING  |
| W2 | `abl_global_hist_film` | **DONE** | 40300/40000 | 0.1003 | 24.94 | 24.38 | 27.82 | 24.97@30000 | IMPROVING  |
| W3 | `seed1_A0_multidomain` | **DONE** | 40500/40000 | 0.0933 | 23.48 | 22.08 | 26.92 | 23.48@40000 | IMPROVING  |
| W3 | `seed2_A0_multidomain` | **DONE** | 40500/40000 | 0.1048 | 23.68 | 21.23 | 27.53 | 23.68@40000 | IMPROVING  |
| W3 | `seed1_DGFA_M_ddim10` | **DONE** | 40500/40000 | 0.0878 | 24.14 | 23.70 | 27.27 | 24.14@40000 | IMPROVING  |
| W3 | `seed2_DGFA_M_ddim10` | **DONE** | 40500/40000 | 0.0982 | 24.24 | 24.02 | 27.32 | 24.24@40000 | IMPROVING  |
| W3 | `seed1_DGFA_M_supervised` | **DONE** | 40500/40000 | 0.0896 | 24.79 | 24.08 | 27.84 | 24.82@35000 | PLATEAUING  |
| W3 | `seed2_DGFA_M_supervised` | **DONE** | 40500/40000 | 0.1011 | 24.78 | 23.79 | 28.01 | 24.89@20000 | PLATEAUING  |

## Wave 1 Final Blind Comparison

| Model | UIEB-100 (nat) | EUVP-515 | EUVP-491 Dedup | Chall-60 (UCIQE/UIQM) | U45 Full (UCIQE/UIQM) |
|---|---:|---:|---:|---:|---:|
| `run1_A0_seadiff_multidomain_ddim10` | 21.06 (19.95) | 23.46 / 0.8857 | 23.51 / 0.8861 | 0.3935/3.0012 | 0.4452/3.0453 |
| `run2_DGFA_M_multidomain_ddim10` | 23.50 (21.80) | 24.19 / 0.8853 | 24.24 / 0.8856 | 0.3961/3.0400 | 0.4188/3.0487 |
| `run3_DGFA_M_supervised_1step` | 23.69 (22.02) | 24.85 / 0.8934 | 24.89 / 0.8935 | 0.4153/3.1818 | 0.4426/3.0564 |
- Wilcoxon `UIEB_test100` `run1_A0_seadiff_multidomain_ddim10` vs `run2_DGFA_M_multidomain_ddim10`: Δ=+2.441 dB, p=2.089e-08
- Wilcoxon `UIEB_test100` `run1_A0_seadiff_multidomain_ddim10` vs `run3_DGFA_M_supervised_1step`: Δ=+2.632 dB, p=3.906e-10
- Wilcoxon `UIEB_test100` `run2_DGFA_M_multidomain_ddim10` vs `run3_DGFA_M_supervised_1step`: Δ=+0.191 dB, p=4.473e-01
- Wilcoxon `EUVP_491_dedup` `run1_A0_seadiff_multidomain_ddim10` vs `run2_DGFA_M_multidomain_ddim10`: Δ=+0.727 dB, p=9.888e-10
- Wilcoxon `EUVP_491_dedup` `run1_A0_seadiff_multidomain_ddim10` vs `run3_DGFA_M_supervised_1step`: Δ=+1.377 dB, p=6.659e-28
- Wilcoxon `EUVP_491_dedup` `run2_DGFA_M_multidomain_ddim10` vs `run3_DGFA_M_supervised_1step`: Δ=+0.651 dB, p=2.359e-11
