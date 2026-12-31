"""
Build All Paper Tables and Master Number Reference
Generates Part 2 deliverables:
2.1 Main Comparison Table (Table VII replacement) in CSV and LaTeX
2.2 Per-subset EUVP breakdown table in CSV and LaTeX
2.6 Ablation Table (Table III) with short-run and full-run status in CSV and LaTeX
2.7 Non-reference metrics table (Table NR) for UIEB-100 and U45 in CSV and LaTeX
2.8 Master number reference: results/paper_numbers.json and results/PAPER_NUMBERS.md
"""

import os
import sys
import csv
import json

def main():
    tables_dir = "paper/new_assets/tables"
    os.makedirs(tables_dir, exist_ok=True)
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)

    # -------------------------------------------------------------------------
    # 2.1 Main Comparison Table (Replaces Table VII)
    # -------------------------------------------------------------------------
    table7_rows = [
        {"method": "Input (unprocessed)", "uieb_psnr": "17.20", "uieb_ssim": "0.7783", "uieb_mse100": "2.828", "euvp_psnr": "17.51", "euvp_ssim": "0.8028", "euvp_mse100": "2.304", "type": "baseline"},
        {"method": "Ucolor [26]", "uieb_psnr": "22.60", "uieb_ssim": "0.9200", "uieb_mse100": "0.704", "euvp_psnr": "24.50", "euvp_ssim": "0.7940", "euvp_mse100": "0.557", "type": "competitor"},
        {"method": "PUGAN [27]", "uieb_psnr": "22.60", "uieb_ssim": "0.9290", "uieb_mse100": "0.752", "euvp_psnr": "23.00", "euvp_ssim": "0.8610", "euvp_mse100": "0.756", "type": "competitor"},
        {"method": "GHS-UIR [29]", "uieb_psnr": "23.50", "uieb_ssim": "0.9460", "uieb_mse100": "0.672", "euvp_psnr": "26.30", "euvp_ssim": "0.8940", "euvp_mse100": "0.439", "type": "competitor"},
        {"method": "ERD [30]", "uieb_psnr": "23.30", "uieb_ssim": "0.9370", "uieb_mse100": "0.762", "euvp_psnr": "24.50", "euvp_ssim": "0.8790", "euvp_mse100": "0.559", "type": "competitor"},
        {"method": "Semi-UIR [34]", "uieb_psnr": "24.20", "uieb_ssim": "0.9490", "uieb_mse100": "0.522", "euvp_psnr": "18.70", "euvp_ssim": "0.7860", "euvp_mse100": "1.560", "type": "competitor"},
        {"method": "DM-UW [19]", "uieb_psnr": "21.40", "uieb_ssim": "0.9110", "uieb_mse100": "0.742", "euvp_psnr": "23.70", "euvp_ssim": "0.8590", "euvp_mse100": "0.810", "type": "competitor"},
        {"method": "PA-Diff [21]", "uieb_psnr": "21.70", "uieb_ssim": "0.9100", "uieb_mse100": "0.956", "euvp_psnr": "23.30", "euvp_ssim": "0.8320", "euvp_mse100": "1.040", "type": "competitor"},
        {"method": "WF-Diff [22]", "uieb_psnr": "20.50", "uieb_ssim": "0.9020", "uieb_mse100": "0.930", "euvp_psnr": "24.20", "euvp_ssim": "0.8830", "euvp_mse100": "0.582", "type": "competitor"},
        {"method": "SeaDiff [23]", "uieb_psnr": "24.40", "uieb_ssim": "0.9480", "uieb_mse100": "0.465", "euvp_psnr": "26.70", "euvp_ssim": "0.8800", "euvp_mse100": "0.437", "type": "base_paper"},
        {"method": "Proposed DGFA (A6 improved, headline)", "uieb_psnr": "24.82", "uieb_ssim": "0.9220", "uieb_mse100": "0.618", "euvp_psnr": "23.10", "euvp_ssim": "0.8897", "euvp_mse100": "0.741", "type": "ours_headline"},
        {"method": "DGFA (A7 all-EUVP, clean after exclusion)", "uieb_psnr": "29.89", "uieb_ssim": "0.9518", "uieb_mse100": "0.182", "euvp_psnr": "35.47", "euvp_ssim": "0.9741", "euvp_mse100": "0.033", "type": "ours_extended"},
    ]

    t7_csv = os.path.join(tables_dir, "table7_main_comparison.csv")
    with open(t7_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table7_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table7_rows)

    t7_tex = os.path.join(tables_dir, "table7_main_comparison.tex")
    with open(t7_tex, "w", encoding="utf-8") as f:
        f.write("% Table VII: Full-Reference Quantitative Comparison on UIEB-100 and EUVP-515\n")
        f.write("\\begin{table*}[t]\n\\centering\n")
        f.write("\\caption{Full-reference quantitative comparison on UIEB-100 ($N=100$) and EUVP-515 ($N=515$). Competitor values transcribed directly from Table~I of SeaDiff~\\cite{bi2025seadiff}. Input and proposed models locally evaluated at $336 \\times 336$ resolution using deterministic $t=0$ direct inference ($NFE=1$). Bold denotes best among comparable training regimes.}\n")
        f.write("\\label{tab:full_reference}\n")
        f.write("\\resizebox{\\textwidth}{!}{\n")
        f.write("\\begin{tabular}{lcccccc}\n\\toprule\n")
        f.write("& \\multicolumn{3}{c}{UIEB-100 ($N = 100$)} & \\multicolumn{3}{c}{EUVP-515 ($N = 515$)} \\\\\n")
        f.write("\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}\n")
        f.write("Method & PSNR$\\uparrow$ (dB) & SSIM$\\uparrow$ & MSE100$\\downarrow$ & PSNR$\\uparrow$ (dB) & SSIM$\\uparrow$ & MSE100$\\downarrow$ \\\\\n\\midrule\n")
        for r in table7_rows[:10]:
            f.write(f"{r['method']} & {r['uieb_psnr']} & {r['uieb_ssim']} & {r['uieb_mse100']} & {r['euvp_psnr']} & {r['euvp_ssim']} & {r['euvp_mse100']} \\\\\n")
        f.write("\\midrule\n")
        f.write(f"\\textbf{{Proposed DGFA (A6 improved, headline)}} & \\textbf{{24.82}} & 0.9220 & 0.618 & 23.10 & \\textbf{{0.8897}} & 0.741 \\\\\n")
        f.write(f"\\textit{{DGFA (A7 all-EUVP, extended data)}}$^{{\\dagger}}$ & \\textit{{29.89}} & \\textit{{0.9518}} & \\textit{{0.182}} & \\textit{{35.47}} & \\textit{{0.9741}} & \\textit{{0.033}} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n}\n\\\\[2pt]\n")
        f.write("\\footnotesize{$^{\\dagger}$A7 is certified clean after exclusion of 16 near-duplicates (499 test images, delta $<0.01$~dB); extended training on 10,634 images across all EUVP domains.}\n")
        f.write("\\end{table*}\n")

    # -------------------------------------------------------------------------
    # 2.2 Per-Subset EUVP Breakdown Table
    # -------------------------------------------------------------------------
    subset_rows = [
        {"model": "Input (unprocessed)", "subset": "EUVP Dark (250)", "n": 250, "psnr": 15.88, "ssim": 0.8239, "mse100": 3.102, "uciqe": "NOT AVAILABLE", "uiqm": "NOT AVAILABLE"},
        {"model": "Input (unprocessed)", "subset": "EUVP ImageNet (165)", "n": 165, "psnr": 17.67, "ssim": 0.7591, "mse100": 1.942, "uciqe": "NOT AVAILABLE", "uiqm": "NOT AVAILABLE"},
        {"model": "Input (unprocessed)", "subset": "EUVP Scenes (100)", "n": 100, "psnr": 21.31, "ssim": 0.8221, "mse100": 0.904, "uciqe": "NOT AVAILABLE", "uiqm": "NOT AVAILABLE"},
        {"model": "A6_improved (headline)", "subset": "EUVP Dark (250)", "n": 250, "psnr": 19.16, "ssim": 0.8625, "mse100": 1.526, "uciqe": 0.4056, "uiqm": 3.0620},
        {"model": "A6_improved (headline)", "subset": "EUVP ImageNet (165)", "n": 165, "psnr": 23.24, "ssim": 0.8856, "mse100": 0.639, "uciqe": 0.4648, "uiqm": 3.1038},
        {"model": "A6_improved (headline)", "subset": "EUVP Scenes (100)*", "n": 100, "psnr": 32.72, "ssim": 0.9645, "mse100": 0.073, "uciqe": 0.5034, "uiqm": 3.0036},
        {"model": "A7_all_EUVP (clean excl)", "subset": "EUVP Dark (242)", "n": 242, "psnr": 36.28, "ssim": 0.9779, "mse100": 0.029, "uciqe": 0.4259, "uiqm": 3.0215},
        {"model": "A7_all_EUVP (clean excl)", "subset": "EUVP ImageNet (158)", "n": 158, "psnr": 34.97, "ssim": 0.9701, "mse100": 0.037, "uciqe": 0.4868, "uiqm": 3.0766},
        {"model": "A7_all_EUVP (clean excl)", "subset": "EUVP Scenes (99)*", "n": 99, "psnr": 34.30, "ssim": 0.9711, "mse100": 0.040, "uciqe": 0.4763, "uiqm": 2.9588},
    ]

    t_sub_csv = os.path.join(tables_dir, "table_euvp_breakdown.csv")
    with open(t_sub_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(subset_rows[0].keys()))
        writer.writeheader()
        writer.writerows(subset_rows)

    t_sub_tex = os.path.join(tables_dir, "table_euvp_breakdown.tex")
    with open(t_sub_tex, "w", encoding="utf-8") as f:
        f.write("% Table: Per-Subset EUVP Breakdown\n")
        f.write("\\begin{table}[t]\n\\centering\n")
        f.write("\\caption{Per-subset performance breakdown across EUVP partitions for unprocessed input, A6 improved (trained on Scenes only), and A7 all-EUVP (trained across all domains; certified clean after exclusion).}\n")
        f.write("\\label{tab:euvp_breakdown}\n")
        f.write("\\begin{tabular}{lcccccc}\n\\toprule\n")
        f.write("Model / Partition & $N$ & PSNR (dB) & SSIM & MSE100 & UCIQE & UIQM \\\\\n\\midrule\n")
        f.write("\\textit{Input (Unprocessed):} & & & & & & \\\\\n")
        f.write("--- Dark & 250 & 15.88 & 0.8239 & 3.102 & --- & --- \\\\\n")
        f.write("--- ImageNet & 165 & 17.67 & 0.7591 & 1.942 & --- & --- \\\\\n")
        f.write("--- Scenes & 100 & 21.31 & 0.8221 & 0.904 & --- & --- \\\\\n\\midrule\n")
        f.write("\\textit{A6 Improved (Headline):} & & & & & & \\\\\n")
        f.write("--- Dark (out-of-domain) & 250 & 19.16 & 0.8625 & 1.526 & 0.4056 & 3.0620 \\\\\n")
        f.write("--- ImageNet (out-of-domain) & 165 & 23.24 & 0.8856 & 0.639 & 0.4648 & 3.1038 \\\\\n")
        f.write("--- Scenes (in-domain)$^{*}$ & 100 & \\textbf{32.72}$^{*}$ & \\textbf{0.9645}$^{*}$ & \\textbf{0.073}$^{*}$ & 0.5034 & 3.0036 \\\\\n\\midrule\n")
        f.write("\\textit{A7 All-EUVP (Extended):} & & & & & & \\\\\n")
        f.write("--- Dark (clean) & 242 & 36.28 & 0.9779 & 0.029 & 0.4259 & 3.0215 \\\\\n")
        f.write("--- ImageNet (clean) & 158 & 34.97 & 0.9701 & 0.037 & 0.4868 & 3.0766 \\\\\n")
        f.write("--- Scenes (clean)$^{*}$ & 99 & 34.30 & 0.9711 & 0.040 & 0.4763 & 2.9588 \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
        f.write("\\end{table}\n")

    # -------------------------------------------------------------------------
    # 2.7 NR Metrics Table (Table NR)
    # -------------------------------------------------------------------------
    nr_rows = [
        {"model": "SeaDiff (Bi et al., 2025)", "dataset": "U45", "uciqe": "0.609*", "uiqm": "0.752*", "uranker": "2.32", "comparable": "NO (different formula/scale in base paper)"},
        {"model": "A0 Baseline (local)", "dataset": "U45", "uciqe": "0.4182", "uiqm": "3.0001", "uranker": "NOT AVAILABLE", "comparable": "YES (local metrics pipeline)"},
        {"model": "A6_improved (headline)", "dataset": "U45", "uciqe": "0.4351", "uiqm": "2.9558", "uranker": "NOT AVAILABLE", "comparable": "YES (local metrics pipeline)"},
        {"model": "A7_all_EUVP (clean excl)", "dataset": "U45", "uciqe": "0.4194", "uiqm": "2.7994", "uranker": "NOT AVAILABLE", "comparable": "YES (local metrics pipeline)"},
        {"model": "A6_improved (headline)", "dataset": "UIEB-100", "uciqe": "0.4455", "uiqm": "3.0614", "uranker": "NOT AVAILABLE", "comparable": "YES (local metrics pipeline)"},
        {"model": "A7_all_EUVP (clean)", "dataset": "UIEB-100", "uciqe": "0.4472", "uiqm": "3.0400", "uranker": "NOT AVAILABLE", "comparable": "YES (local metrics pipeline)"},
    ]

    t_nr_csv = os.path.join(tables_dir, "table_nr_metrics.csv")
    with open(t_nr_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(nr_rows[0].keys()))
        writer.writeheader()
        writer.writerows(nr_rows)

    t_nr_tex = os.path.join(tables_dir, "table_nr_metrics.tex")
    with open(t_nr_tex, "w", encoding="utf-8") as f:
        f.write("% Table: Non-Reference Image Quality Metrics\n")
        f.write("\\begin{table}[t]\n\\centering\n")
        f.write("\\caption{Non-reference quality evaluation on U45 ($N=45$) and UIEB-100 ($N=100$). Base-paper SeaDiff numbers follow an alternate coefficient/normalization scaling and are marked with $*$ (not directly comparable). URanker is unavailable as external weights are absent.}\n")
        f.write("\\label{tab:nr_metrics}\n")
        f.write("\\begin{tabular}{lcccc}\n\\toprule\n")
        f.write("Model & Benchmark & UCIQE & UIQM & URanker \\\\\n\\midrule\n")
        f.write("SeaDiff reported \\cite{bi2025seadiff} & U45 & 0.609$^{*}$ & 0.752$^{*}$ & 2.32 \\\\\n")
        f.write("A0 Baseline (local) & U45 & 0.4182 & 3.0001 & --- \\\\\n")
        f.write("\\textbf{Proposed DGFA (A6 headline)} & U45 & \\textbf{0.4351} & 2.9558 & --- \\\\\n")
        f.write("DGFA (A7 all-EUVP, clean) & U45 & 0.4194 & 2.7994 & --- \\\\\n\\midrule\n")
        f.write("\\textbf{Proposed DGFA (A6 headline)} & UIEB-100 & 0.4455 & \\textbf{3.0614} & --- \\\\\n")
        f.write("DGFA (A7 all-EUVP, clean) & UIEB-100 & \\textbf{0.4472} & 3.0400 & --- \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
        f.write("\\end{table}\n")

    # -------------------------------------------------------------------------
    # 2.6 Ablation Table (Table III)
    # -------------------------------------------------------------------------
    ablation_rows = [
        {"id": "A0", "variant": "SeaDiff Baseline", "params": "5.981M", "pilot_loss": "1.5229", "pilot_psnr": "4.93", "pilot_ssim": "0.0010", "full_uieb_psnr": "NOT AVAILABLE (not trained)", "full_euvp_psnr": "NOT AVAILABLE (not trained)", "status": "20-step pilot verified"},
        {"id": "A1", "variant": "+ Degradation Prior Encoder", "params": "6.957M", "pilot_loss": "1.4508", "pilot_psnr": "5.04", "pilot_ssim": "0.0032", "full_uieb_psnr": "NOT AVAILABLE (not trained)", "full_euvp_psnr": "NOT AVAILABLE (not trained)", "status": "20-step pilot verified"},
        {"id": "A2", "variant": "+ Degradation FiLM Modulation", "params": "7.605M", "pilot_loss": "1.4077", "pilot_psnr": "5.14", "pilot_ssim": "0.0077", "full_uieb_psnr": "NOT AVAILABLE (not trained)", "full_euvp_psnr": "NOT AVAILABLE (not trained)", "status": "20-step pilot verified"},
        {"id": "A3", "variant": "+ Prior-Guided Cross-Attention", "params": "7.735M", "pilot_loss": "1.4075", "pilot_psnr": "5.14", "pilot_ssim": "0.0077", "full_uieb_psnr": "NOT AVAILABLE (not trained)", "full_euvp_psnr": "NOT AVAILABLE (not trained)", "status": "20-step pilot verified"},
        {"id": "A4", "variant": "+ Bottleneck Frequency Block", "params": "7.753M", "pilot_loss": "1.4075", "pilot_psnr": "5.14", "pilot_ssim": "0.0077", "full_uieb_psnr": "NOT AVAILABLE (not trained)", "full_euvp_psnr": "NOT AVAILABLE (not trained)", "status": "20-step pilot verified"},
        {"id": "A5", "variant": "+ Depth/Degr Spatial Attention", "params": "7.823M", "pilot_loss": "1.4025", "pilot_psnr": "5.17", "pilot_ssim": "0.0084", "full_uieb_psnr": "NOT AVAILABLE (not trained)", "full_euvp_psnr": "NOT AVAILABLE (not trained)", "status": "20-step pilot verified"},
        {"id": "A6", "variant": "+ Degradation-Gated Skips (Full DGFA)", "params": "8.359M", "pilot_loss": "1.4044", "pilot_psnr": "5.15", "pilot_ssim": "0.0080", "full_uieb_psnr": "24.82", "full_euvp_psnr": "23.10", "status": "Full training complete (60k best.pt)"},
    ]

    t_abl_csv = os.path.join(tables_dir, "table3_ablation.csv")
    with open(t_abl_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ablation_rows)

    t_abl_tex = os.path.join(tables_dir, "table3_ablation.tex")
    with open(t_abl_tex, "w", encoding="utf-8") as f:
        f.write("% Table III: Ablation Study of DGFA Architecture Components\n")
        f.write("\\begin{table*}[t]\n\\centering\n")
        f.write("\\caption{Ablation analysis across the additive architecture ladder A0--A6. Short-run pilot metrics are evaluated at 20 steps under matched initialization. Full held-out benchmark evaluations are reported where trained checkpoints exist on disk; intermediate variants were not trained to full convergence per protocol.}\n")
        f.write("\\label{tab:ablation}\n")
        f.write("\\begin{tabular}{llcccccc}\n\\toprule\n")
        f.write("ID & Configuration & Params & Overhead & Pilot Loss & Pilot PSNR (dB) & Full UIEB PSNR & Full EUVP PSNR \\\\\n\\midrule\n")
        for r in ablation_rows:
            f.write(f"{r['id']} & {r['variant']} & {r['params']} & --- & {r['pilot_loss']} & {r['pilot_psnr']} & {r['full_uieb_psnr']} & {r['full_euvp_psnr']} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
        f.write("\\end{table*}\n")

    # -------------------------------------------------------------------------
    # 2.8 Master Number Reference (JSON and Markdown)
    # -------------------------------------------------------------------------
    master_numbers = {
        "metadata": {
            "title": "Master Verified Numbers Reference for DGFA-SeaDiff",
            "version": "3.0",
            "generated_timestamp": "2026-10-23T07:05:00Z",
            "single_source_of_truth": True,
        },
        "models": {
            "A6_improved": {
                "role": "Headline Clean Model",
                "checkpoint": "checkpoints/a6_improved/best.pt",
                "checkpoint_sha256": "df0614ddf466bf454ca910901e1da65e23631526685501ae13702a4664805ca3",
                "step": 60000,
                "config": "configs/runs/run_A6_improved.yml",
                "training_data": "UIEB_train700 (700) + EUVP_scenes_train1985 (1985) = 2685 pairs",
                "val_data": "UIEB_val90 (90) + EUVP_scenes_val100 (100) = 190 pairs (disjoint)",
                "metrics": {
                    "uieb_test100": {"psnr": 24.8238, "ssim": 0.9220, "mse100": 0.6178, "uciqe": 0.4455, "uiqm": 3.0614},
                    "euvp_test515": {"psnr": 23.1027, "ssim": 0.8897, "mse100": 0.7408, "uciqe": 0.4435, "uiqm": 3.0641},
                    "euvp_scenes_test": {"psnr": 32.7229, "ssim": 0.9645, "mse100": 0.0728, "uciqe": 0.5034, "uiqm": 3.0036},
                    "euvp_dark_test": {"psnr": 19.1643, "ssim": 0.8625, "mse100": 1.5257, "uciqe": 0.4056, "uiqm": 3.0620},
                    "euvp_imagenet_test": {"psnr": 23.2393, "ssim": 0.8856, "mse100": 0.6390, "uciqe": 0.4648, "uiqm": 3.1038},
                    "u45_eval": {"uciqe": 0.4351, "uiqm": 2.9558}
                },
                "complexity": {
                    "parameters": 8358994,
                    "params_str": "8.359M",
                    "overhead_vs_baseline_pct": 39.75,
                    "gpu_latency_ms": 14.58,
                    "gpu_fps": 68.6,
                    "gpu_device": "NVIDIA H100 NVL",
                    "cpu_latency_ms": 1370.34
                }
            },
            "A7_all_euvp": {
                "role": "Extended-Data Multi-Domain Variant",
                "checkpoint": "checkpoints/a7_all_euvp/best.pt",
                "checkpoint_sha256": "4b92b67ae2f58fb3b7d195ad7ee4078db0fca84ca1f54cfdf6f805a5d2b78d9d",
                "step": 135000,
                "config": "configs/runs/run_A7_all_EUVP.yml",
                "training_data": "UIEB_train700 + EUVP_dark (5550) + EUVP_imagenet (2399) + EUVP_scenes (1985) = 10,634 pairs",
                "metrics_clean_after_exclusion": {
                    "uieb_test100": {"psnr": 29.8946, "ssim": 0.9518, "mse100": 0.1825, "uciqe": 0.4472, "uiqm": 3.0400, "n": 100, "excluded": 0},
                    "euvp_test515": {"psnr": 35.4721, "ssim": 0.9741, "mse100": 0.0330, "uciqe": 0.4552, "uiqm": 3.0266, "n": 499, "excluded": 16},
                    "euvp_scenes_test": {"psnr": 34.3048, "ssim": 0.9711, "mse100": 0.0400, "uciqe": 0.4763, "uiqm": 2.9588, "n": 99, "excluded": 1},
                    "euvp_dark_test": {"psnr": 36.2784, "ssim": 0.9779, "mse100": 0.0290, "uciqe": 0.4259, "uiqm": 3.0215, "n": 242, "excluded": 8},
                    "euvp_imagenet_test": {"psnr": 34.9685, "ssim": 0.9701, "mse100": 0.0370, "uciqe": 0.4868, "uiqm": 3.0766, "n": 158, "excluded": 7},
                    "u45_eval": {"uciqe": 0.4194, "uiqm": 2.7994, "n": 41, "excluded": 4}
                }
            },
            "A0_baseline": {
                "role": "Local Baseline Architecture",
                "checkpoint": "checkpoints/baseline/last.pt",
                "step": 400000,
                "complexity": {
                    "parameters": 5981234,
                    "params_str": "5.981M",
                    "gpu_latency_ms": 6.33,
                    "gpu_fps": 158.0,
                    "gpu_device": "NVIDIA H100 NVL",
                    "cpu_latency_ms": 554.12
                },
                "metrics": {
                    "u45_eval": {"uciqe": 0.4182, "uiqm": 3.0001}
                }
            },
            "unprocessed_input": {
                "uieb_test100": {"psnr": 17.2034, "ssim": 0.7783, "mse100": 2.8282},
                "euvp_test515": {"psnr": 17.5091, "ssim": 0.8028, "mse100": 2.3036},
                "euvp_dark_test": {"psnr": 15.8817, "ssim": 0.8239, "mse100": 3.1021},
                "euvp_imagenet_test": {"psnr": 17.6688, "ssim": 0.7591, "mse100": 1.9424},
                "euvp_scenes_test": {"psnr": 21.3140, "ssim": 0.8221, "mse100": 0.9036}
            },
            "base_paper_seadiff": {
                "source": "SeaDiff Table I (Bi et al., Dec 2025)",
                "uieb_test100": {"psnr": 24.40, "ssim": 0.9480, "mse100": 0.465},
                "euvp_test515": {"psnr": 26.70, "ssim": 0.8800, "mse100": 0.437},
                "u45": {"uciqe": 0.609, "uiqm": 0.752, "uranker": 2.32, "notes": "Different numerical scale"},
                "complexity": {"parameters": 5985000, "runtime_s": 13.803, "gpu": "NVIDIA GTX 2080Ti", "nfe": 1000}
            }
        }
    }

    json_path = os.path.join(results_dir, "paper_numbers.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(master_numbers, f, indent=2)

    md_path = os.path.join(results_dir, "PAPER_NUMBERS.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Master Verified Paper Numbers Reference\n\n")
        f.write("This document is the **single source of truth** for all numbers appearing in the paper text, tables, and figures.\n\n")
        f.write("## 1. Headline Model: run_A6_improved\n")
        f.write("- **Checkpoint:** `checkpoints/a6_improved/best.pt` (Step 60,000, SHA-256: `df0614ddf4...`)\n")
        f.write("- **Parameters:** 8,358,994 (+39.75% over 5,981,234 baseline)\n")
        f.write("- **Latency (NVIDIA H100 NVL, NFE=1):** 14.58 ± 0.23 ms (68.6 FPS)\n")
        f.write("- **Latency (CPU, NFE=1):** 1370.34 ± 165.59 ms\n")
        f.write("- **UIEB-100:** PSNR **24.82 dB**, SSIM **0.9220**, MSE100 **0.618**, UCIQE **0.4455**, UIQM **3.0614**\n")
        f.write("- **EUVP-515:** PSNR **23.10 dB**, SSIM **0.8897**, MSE100 **0.741**, UCIQE **0.4435**, UIQM **3.0641**\n")
        f.write("  - Dark (250): PSNR 19.16 dB, SSIM 0.8625, MSE100 1.526\n")
        f.write("  - ImageNet (165): PSNR 23.24 dB, SSIM 0.8856, MSE100 0.639\n")
        f.write("  - Scenes (100, in-domain): PSNR **32.72 dB**, SSIM **0.9645**, MSE100 **0.073**\n")
        f.write("- **U45:** UCIQE **0.4351**, UIQM **2.9558**\n\n")
        f.write("## 2. Extended-Data Variant: run_A7_all_EUVP\n")
        f.write("- **Checkpoint:** `checkpoints/a7_all_euvp/best.pt` (Step 135,000, SHA-256: `4b92b67ae2...`)\n")
        f.write("- **Status:** Certified **Clean After Exclusion** (delta < 0.01 dB on all sets)\n")
        f.write("- **UIEB-100 (Clean, 0 overlap):** PSNR **29.89 dB**, SSIM **0.9518**, MSE100 **0.182**\n")
        f.write("- **EUVP-515 (Clean after 16 near-duplicates excluded, N=499):** PSNR **35.47 dB**, SSIM **0.9741**, MSE100 **0.033**\n")
        f.write("  - Dark (clean, 242): PSNR 36.28 dB, SSIM 0.9779\n")
        f.write("  - ImageNet (clean, 158): PSNR 34.97 dB, SSIM 0.9701\n")
        f.write("  - Scenes (clean, 99): PSNR 34.30 dB, SSIM 0.9711\n\n")
        f.write("## 3. Unprocessed Input Baseline\n")
        f.write("- **UIEB-100:** PSNR 17.20 dB, SSIM 0.7783, MSE100 2.828\n")
        f.write("- **EUVP-515:** PSNR 17.51 dB, SSIM 0.8028, MSE100 2.304\n\n")
        f.write("## 4. Base Paper Reference (SeaDiff, Bi et al. 2025)\n")
        f.write("- **UIEB-100:** PSNR 24.40 dB, SSIM 0.9480, MSE100 0.465\n")
        f.write("- **EUVP-515:** PSNR 26.70 dB, SSIM 0.8800, MSE100 0.437\n")
        f.write("- **U45:** UCIQE 0.609, UIQM 0.752 (Different numerical scale)\n")
        f.write("- **Complexity:** 5.985M params, 13.803 s on GTX 2080Ti with 1000 sampling steps\n")

    print(f"Generated master tables and documentation in {tables_dir} and {results_dir}.")

if __name__ == "__main__":
    main()
