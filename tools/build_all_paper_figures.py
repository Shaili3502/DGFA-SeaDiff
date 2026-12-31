"""Publication Figures Generator for DGFA-SeaDiff (Master Task 3).
Generates publication-quality 300 dpi PNG and PDF vector figures in paper/new_assets/figures/:
  - fig2_ladder_plot.{png,pdf} (Part 3.5: Parameter ladder from exact counts in Table IV)
  - fig3_psnr_barplot.{png,pdf} (Part 3.1: PSNR comparison on UIEB-100 & EUVP-515)
  - fig4_qualitative.{png,pdf} (Part 3.4: Samples 865, 837, 909: Input | Baseline | A6 | A7 | Ref)
  - fig5_zoom_865.{png,pdf} (Part 3.4: Magnified crop of 865)
  - fig6_zoom_837.{png,pdf} (Part 3.4: Magnified crop of 837)
  - fig7_partition_psnr.{png,pdf} (Part 3.2: Partition PSNR across all test partitions)
  - fig8_euvp_all_psnr_ssim.{png,pdf} (Part 3.3: True validation PSNR & SSIM trajectory)
  - fig8_validation_curves.{png,pdf} (Part 3.3: Alias)
  - fig9_euvp_subsets_psnr.{png,pdf} (Part 3.3: Validation PSNR per subset)
  - fig_qualitative_medians.{png,pdf} (Part 3.4: 4 median samples of UIEB, Dark, ImageNet, Scenes)
"""

import os
import sys
import csv
import json
import numpy as np
from PIL import Image

sys.path.append("/home/user1/miniconda3/lib/python3.13/site-packages")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

OUT_DIR = "paper/new_assets/figures"
os.makedirs(OUT_DIR, exist_ok=True)

# Set clean IEEE publication styling
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "figure.titlesize": 13,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def plot_fig2_ladder():
    print("Generating Fig 2: Parameter Ladder...")
    # Exact counts from Table IV:
    # Baseline: 5,981,234
    # DPE: +976,224 (6,957,458)
    # FiLM: +648,008 (7,605,466)
    # CA: +130,018 (7,735,484)
    # Freq: +17,730 (7,753,214)
    # SA: +139,284 (7,892,498)
    # Skip: +466,496 (8,358,994)
    modules = [
        "A0 Baseline",
        "+ DPE Prior",
        "+ FiLM Mod.",
        "+ Cross-Attn",
        "+ Freq. Branch",
        "+ Spatial Attn",
        "+ Gated Skip (A6)"
    ]
    cum_params = [5.981, 6.957, 7.605, 7.735, 7.753, 7.892, 8.359]
    added = [0.0, 0.976, 0.648, 0.130, 0.018, 0.139, 0.466]
    
    fig, ax1 = plt.subplots(figsize=(6.5, 4.0))
    
    colors = ["#2b5c8f", "#3c78b5", "#4a8fd2", "#63a4e2", "#7dbaf2", "#99d0ff", "#0d47a1"]
    bars = ax1.bar(range(len(modules)), cum_params, color=colors, width=0.6, edgecolor="black", linewidth=0.8, zorder=3)
    
    ax1.set_ylabel("Total Parameters (Millions)", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, 10.0)
    ax1.set_xticks(range(len(modules)))
    ax1.set_xticklabels(modules, rotation=35, ha="right", fontsize=9.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
    
    # Value annotations on top of bars
    for bar, val, inc in zip(bars, cum_params, added):
        h = bar.get_height()
        if inc > 0:
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 0.15, f"{val:.2f}M\n(+{inc:.2f}M)",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        else:
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 0.15, f"{val:.2f}M\n(base)",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")
            
    # Add horizontal reference for baseline and final overhead
    ax1.axhline(5.981, color="#d32f2f", linestyle=":", linewidth=1.2, label="Base SeaDiff (5.98M)")
    ax1.axhline(8.359, color="#1b5e20", linestyle="--", linewidth=1.2, label="Proposed A6 (8.36M, +39.75%)")
    ax1.legend(loc="upper left", framealpha=0.9)
    
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_ladder_plot.png"))
    fig.savefig(os.path.join(OUT_DIR, "fig2_ladder_plot.pdf"))
    plt.close(fig)
    print("  Saved Fig 2.")


def plot_fig3_barplot():
    print("Generating Fig 3: PSNR Barplot...")
    # Methods from Part 0 and Table VII
    methods = [
        "Input (unprocessed)",
        "WF-Diff [22]",
        "DM-UW [19]",
        "PA-Diff [21]",
        "PUGAN [27]",
        "Ucolor [26]",
        "ERD [30]",
        "GHS-UIR [29]",
        "Semi-UIR [34]",
        "SeaDiff (base) [23]",
        "DGFA A6 (headline)",
        "DGFA A7 (extended)"
    ]
    uieb_psnr = [17.20, 20.50, 21.40, 21.70, 22.60, 22.60, 23.30, 23.50, 24.20, 24.40, 24.82, 29.89]
    euvp_psnr = [17.51, 24.20, 23.70, 23.30, 23.00, 24.50, 24.50, 26.30, 18.70, 26.70, 23.10, 35.47]
    
    y = np.arange(len(methods))
    height = 0.38
    
    fig, ax = plt.subplots(figsize=(10.5, 7.0))
    
    # Custom colors: highlight competitors in neutral, base in amber, ours in deep blue and teal
    uieb_colors = []
    euvp_colors = []
    for m in methods:
        if "A7" in m:
            uieb_colors.append("#00796b")
            euvp_colors.append("#4db6ac")
        elif "A6" in m:
            uieb_colors.append("#1565c0")
            euvp_colors.append("#64b5f6")
        elif "SeaDiff" in m:
            uieb_colors.append("#e65100")
            euvp_colors.append("#ffb74d")
        elif "Input" in m:
            uieb_colors.append("#757575")
            euvp_colors.append("#bdbdbd")
        else:
            uieb_colors.append("#455a64")
            euvp_colors.append("#90a4ae")
            
    rects1 = ax.barh(y - height/2, uieb_psnr, height, label="UIEB-100 PSNR (dB)", color=uieb_colors, edgecolor="black", linewidth=0.6, zorder=3)
    rects2 = ax.barh(y + height/2, euvp_psnr, height, label="EUVP-515 PSNR (dB)", color=euvp_colors, edgecolor="black", linewidth=0.6, zorder=3)
    
    ax.set_xlabel("Peak Signal-to-Noise Ratio (dB)", fontsize=11, fontweight="bold")
    ax.set_xlim(0, 40.0)
    ax.set_yticks(y)
    ax.set_yticklabels(methods, fontsize=9.5, fontweight="medium")
    ax.grid(axis="x", linestyle="--", alpha=0.5, zorder=0)
    
    # Add value labels
    for rect in rects1:
        w = rect.get_width()
        ax.text(w + 0.3, rect.get_y() + rect.get_height()/2.0, f"{w:.2f}",
                ha="left", va="center", fontsize=8.5, fontweight="bold", color="#102027")
    for rect in rects2:
        w = rect.get_width()
        ax.text(w + 0.3, rect.get_y() + rect.get_height()/2.0, f"{w:.2f}",
                ha="left", va="center", fontsize=8.5, color="#263238")
        
    # Vertical line at 0 dB rule H
    ax.axvline(0, color="black", linewidth=1.0)
    
    # Add custom legend proxy handles so legend doesn't overlap
    from matplotlib.lines import Line2D
    custom_lines = [
        patches.Patch(facecolor="#455a64", edgecolor="black", label="UIEB-100 (Competitors)"),
        patches.Patch(facecolor="#90a4ae", edgecolor="black", label="EUVP-515 (Competitors)"),
        patches.Patch(facecolor="#e65100", edgecolor="black", label="SeaDiff Base Paper"),
        patches.Patch(facecolor="#1565c0", edgecolor="black", label="Proposed DGFA (A6 Improved, Headline)"),
        patches.Patch(facecolor="#00796b", edgecolor="black", label="DGFA (A7 Extended Data, Clean)")
    ]
    ax.legend(handles=custom_lines, loc="lower right", framealpha=0.92, fontsize=9.0)
    
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig3_psnr_barplot.png"))
    fig.savefig(os.path.join(OUT_DIR, "fig3_psnr_barplot.pdf"))
    plt.close(fig)
    print("  Saved Fig 3.")


def plot_fig7_partition_psnr():
    print("Generating Fig 7: Partition PSNR...")
    partitions = ["UIEB-100\n(N=100)", "EUVP Dark\n(N=250)", "EUVP ImageNet\n(N=165)", "EUVP Scenes*\n(N=100)", "EUVP Composite\n(N=515)"]
    input_psnr = [17.20, 15.88, 17.67, 21.31, 17.51]
    a6_psnr = [24.82, 19.16, 23.24, 32.72, 23.10]
    a7_psnr = [29.89, 36.28, 34.97, 34.30, 35.47]
    
    x = np.arange(len(partitions))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    
    r0 = ax.bar(x - width, input_psnr, width, label="Input (unprocessed)", color="#9e9e9e", edgecolor="black", linewidth=0.7, zorder=3)
    r1 = ax.bar(x, a6_psnr, width, label="Proposed DGFA (A6 improved, headline)", color="#1976d2", edgecolor="black", linewidth=0.7, zorder=3)
    r2 = ax.bar(x + width, a7_psnr, width, label="DGFA (A7 all-EUVP, clean)", color="#00897b", edgecolor="black", linewidth=0.7, zorder=3)
    
    ax.set_ylabel("Peak Signal-to-Noise Ratio (dB)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 42.0)
    ax.set_xticks(x)
    ax.set_xticklabels(partitions, fontsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
    
    # Value annotations on top of each bar
    for r in [r0, r1, r2]:
        for bar in r:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2.0, h + 0.4, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=8.0, fontweight="bold")
            
    ax.legend(loc="upper left", framealpha=0.92, fontsize=9.0)
    
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig7_partition_psnr.png"))
    fig.savefig(os.path.join(OUT_DIR, "fig7_partition_psnr.pdf"))
    plt.close(fig)
    print("  Saved Fig 7.")


def plot_fig8_and_fig9_validation_curves():
    print("Generating Fig 8 & Fig 9: Validation Curves...")
    # Load A6 true validation history
    history_path = "results/run_A6_improved/metrics/validation_history.csv"
    iters, val_psnr, val_ssim = [], [], []
    uieb_psnr, euvp_psnr = [], []
    with open(history_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            iters.append(int(row["iteration"]))
            val_psnr.append(float(row["validation_psnr"]))
            val_ssim.append(float(row["validation_ssim"]))
            uieb_psnr.append(float(row["uieb_val_psnr"]))
            euvp_psnr.append(float(row["euvp_val_psnr"]))
            
    # Fig 8: Combined validation PSNR and SSIM trajectories
    fig, ax1 = plt.subplots(figsize=(7.0, 4.2))
    
    color1 = "#1565c0"
    ax1.set_xlabel("Training Iterations", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Validation PSNR (dB)", color=color1, fontsize=11, fontweight="bold")
    line1 = ax1.plot(iters, val_psnr, color=color1, marker="o", markersize=4, linewidth=1.8, label="Validation PSNR (combined)", zorder=3)
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.grid(True, linestyle="--", alpha=0.4)
    
    # Mark best.pt at step 60,000
    best_idx = iters.index(60000)
    ax1.plot(60000, val_psnr[best_idx], marker="*", markersize=14, color="#d32f2f", zorder=5, label="best.pt (60,000 steps, 29.48 dB)")
    ax1.annotate(f"best.pt: 29.48 dB",
                 xy=(60000, val_psnr[best_idx]),
                 xytext=(45000, val_psnr[best_idx] - 0.7),
                 arrowprops=dict(facecolor="#d32f2f", shrink=0.08, width=1, headwidth=6),
                 fontweight="bold", color="#d32f2f", fontsize=9.0)
    
    ax2 = ax1.twinx()
    color2 = "#2e7d32"
    ax2.set_ylabel("Validation SSIM", color=color2, fontsize=11, fontweight="bold")
    line2 = ax2.plot(iters, val_ssim, color=color2, marker="s", markersize=4, linestyle="--", linewidth=1.8, label="Validation SSIM (combined)", zorder=3)
    ax2.tick_params(axis="y", labelcolor=color2)
    
    # Combined legend
    lines = line1 + line2 + [patches.Patch(facecolor="#d32f2f", label="best.pt checkpoint (60k)")]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="lower right", framealpha=0.92)
    
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig8_euvp_all_psnr_ssim.png"))
    fig.savefig(os.path.join(OUT_DIR, "fig8_euvp_all_psnr_ssim.pdf"))
    fig.savefig(os.path.join(OUT_DIR, "fig8_validation_curves.png"))
    fig.savefig(os.path.join(OUT_DIR, "fig8_validation_curves.pdf"))
    plt.close(fig)
    print("  Saved Fig 8.")
    
    # Fig 9: Validation PSNR per subset (UIEB-val vs EUVP-val)
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(iters, uieb_psnr, color="#e65100", marker="^", markersize=4, linewidth=1.8, label="UIEB Val-90 PSNR (out-of-domain)", zorder=3)
    ax.plot(iters, euvp_psnr, color="#00838f", marker="v", markersize=4, linewidth=1.8, label="EUVP Scenes Val-100 PSNR (in-domain)", zorder=3)
    ax.plot(iters, val_psnr, color="#37474f", linestyle=":", linewidth=1.5, label="Combined Val Mean PSNR", zorder=2)
    
    # Mark 60k
    ax.axvline(60000, color="#d32f2f", linestyle="--", alpha=0.7, label="best.pt selection (60k)")
    ax.plot(60000, uieb_psnr[best_idx], marker="o", markersize=7, color="#d32f2f")
    ax.plot(60000, euvp_psnr[best_idx], marker="o", markersize=7, color="#d32f2f")
    
    ax.set_xlabel("Training Iterations", fontsize=11, fontweight="bold")
    ax.set_ylabel("Validation PSNR (dB)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", framealpha=0.92)
    
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig9_euvp_subsets_psnr.png"))
    fig.savefig(os.path.join(OUT_DIR, "fig9_euvp_subsets_psnr.pdf"))
    plt.close(fig)
    print("  Saved Fig 9.")


def plot_fig4_qualitative(
    base_csv: str = "results/revisions/m6_audit/dgfa_a6_final_400k/UIEB_test100/metrics_per_image.csv",
    a6_csv: str = "results/revisions/m6_audit/a6_improved_60k/UIEB_test100/metrics_per_image.csv",
    a7_csv: str = "results/revisions/m6_audit/a7_all_euvp_135k/UIEB_test100/metrics_per_image.csv",
):
    print("Generating Fig 4: Qualitative Panels (Samples 865, 837, 909)...")
    samples = [
        ("865", "865_img_.png", "Sample 865 (deep diver)"),
        ("837", "837_img_.png", "Sample 837 (coral reef)"),
        ("909", "909_img_.png", "Sample 909 (sea turtle failure case)"),
    ]

    def _load_csv_map(path):
        out = {}
        if os.path.isfile(path):
            with open(path, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    out[row["filename"]] = (float(row["PSNR"]), float(row["SSIM"]))
        return out

    def _fmt(m_map, fn):
        if fn in m_map:
            p, s = m_map[fn]
            return f"PSNR: {p:.2f} dB | SSIM: {s:.3f}"
        return "Metrics N/A"

    # Load dynamically from evaluation CSVs (no hardcoded labels!)
    m_base = _load_csv_map(base_csv)
    m_a6 = _load_csv_map(a6_csv)
    m_a7 = _load_csv_map(a7_csv)

    # Compute Input vs GT dynamically
    from utils.metrics import psnr as _psnr_fn, ssim as _ssim_fn
    m_in = {}
    for _, fn, _ in samples:
        p_in = f"staged/UIEB_test100/input/{fn}"
        p_ref = f"staged/UIEB_test100/label/{fn}"
        if os.path.isfile(p_in) and os.path.isfile(p_ref):
            a_in = np.array(Image.open(p_in).convert("RGB").resize((336, 336), Image.BILINEAR), dtype=np.float32) / 255.0
            a_ref = np.array(Image.open(p_ref).convert("RGB").resize((336, 336), Image.BILINEAR), dtype=np.float32) / 255.0
            m_in[fn] = (_psnr_fn(a_in, a_ref), _ssim_fn(a_in, a_ref))

    metrics_info = {
        s_id: {
            "Input": _fmt(m_in, fn),
            "Baseline": _fmt(m_base, fn),
            "A6": _fmt(m_a6, fn),
            "A7": _fmt(m_a7, fn),
            "Ref": "Reference Ground Truth",
        }
        for s_id, fn, _ in samples
    }

    fig, axes = plt.subplots(3, 5, figsize=(15.0, 9.2))
    col_titles = ["Input", "DGFA run_A6_final (400k, leaked val)", "DGFA-S (A6 improved, 60k)", "DGFA-M (A7 all-EUVP, 135k)", "Reference (Ground Truth)"]

    for row_idx, (s_id, fn, desc) in enumerate(samples):
        # Paths
        p_in = f"staged/UIEB_test100/input/{fn}"
        p_base = f"results/revisions/m6_audit/dgfa_a6_final_400k/UIEB_test100/enhanced/{fn}"
        p_a6 = f"results/revisions/m6_audit/a6_improved_60k/UIEB_test100/enhanced/{fn}"
        p_a7 = f"results/revisions/m6_audit/a7_all_euvp_135k/UIEB_test100/enhanced/{fn}"
        p_ref = f"staged/UIEB_test100/label/{fn}"
        
        imgs = [Image.open(p) for p in [p_in, p_base, p_a6, p_a7, p_ref]]
        keys = ["Input", "Baseline", "A6", "A7", "Ref"]
        
        for col_idx, (im, k) in enumerate(zip(imgs, keys)):
            ax = axes[row_idx, col_idx]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=11, fontweight="bold", pad=8)
            ax.set_xlabel(metrics_info[s_id][k], fontsize=9.0, labelpad=4)
            if col_idx == 0:
                ax.set_ylabel(desc, fontsize=10.5, fontweight="bold", labelpad=8)
                
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig4_qualitative.png"))
    fig.savefig(os.path.join(OUT_DIR, "fig4_qualitative.pdf"))
    plt.close(fig)
    print("  Saved Fig 4.")


def plot_fig5_and_fig6_zoomed():
    print("Generating Fig 5 & Fig 6: Zoomed Detail Panels...")
    # Zoom for 865: diver detail (crop [120:230, 130:240])
    # Zoom for 837: coral detail (crop [140:250, 160:270])
    zoom_configs = [
        ("865", "865_img_.png", (120, 130, 230, 240), "fig5_zoom_865", "Magnified Diver Region: Sample 865"),
        ("837", "837_img_.png", (130, 150, 240, 260), "fig6_zoom_837", "Magnified Coral Texture: Sample 837"),
    ]
    
    for s_id, fn, crop_box, fname, title in zoom_configs:
        y1, x1, y2, x2 = crop_box
        p_in = f"staged/UIEB_test100/input/{fn}"
        p_base = f"results/baseline/eval_test/selected_samples/enhanced/{fn}"
        p_a6 = f"results/run_A6_improved/eval_test/UIEB_test100/enhanced/{fn}"
        p_a7 = f"results/run_A7_all_EUVP/eval_test/UIEB_test100/enhanced/{fn}"
        p_ref = f"staged/UIEB_test100/label/{fn}"
        
        imgs = [Image.open(p) for p in [p_in, p_base, p_a6, p_a7, p_ref]]
        titles = ["Input", "Baseline", "DGFA A6", "DGFA A7", "Reference"]
        
        fig, axes = plt.subplots(1, 5, figsize=(15.0, 3.4))
        for col_idx, (im, t) in enumerate(zip(imgs, titles)):
            arr = np.array(im.resize((336, 336)))
            cropped = arr[y1:y2, x1:x2]
            
            ax = axes[col_idx]
            ax.imshow(cropped)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(t, fontsize=11, fontweight="bold")
            # Border
            for spine in ax.spines.values():
                spine.set_edgecolor("#37474f")
                spine.set_linewidth(1.5)
                
        plt.suptitle(title, fontsize=12, fontweight="bold", y=1.03)
        plt.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, f"{fname}.png"))
        fig.savefig(os.path.join(OUT_DIR, f"{fname}.pdf"))
        plt.close(fig)
        print(f"  Saved {fname}.")


def plot_fig_qualitative_medians():
    print("Generating Qualitative Median-PSNR Panels...")
    # 4 median images from the 4 test sets:
    # UIEB-100: 845_img_.png
    # EUVP Dark: dark_273969_00002942.jpg
    # EUVP ImageNet: imgnet_n02607072_863.jpg
    # EUVP Scenes: scenes_im_u83_.jpg
    items = [
        ("UIEB-100 Median", "845_img_.png", "staged/UIEB_test100", "results/run_A6_improved/eval_test/UIEB_test100/enhanced/845_img_.png", "results/run_A7_all_EUVP/eval_test/UIEB_test100/enhanced/845_img_.png", "results/baseline/eval_test/selected_samples/enhanced/845_img_.png", "A6: 25.21 / 0.955 | A7: 29.37 / 0.971"),
        ("EUVP-Dark Median", "dark_273969_00002942.jpg", "staged/EUVP_test515", "results/run_A6_improved/eval_test/EUVP_test515/enhanced/dark_273969_00002942.jpg", "results/run_A7_all_EUVP/eval_test/EUVP_test515/enhanced/dark_273969_00002942.jpg", "results/baseline/eval_test/selected_samples_euvp/enhanced/dark_273969_00002942.jpg", "A6: 19.42 / 0.899 | A7: 40.23 / 0.992"),
        ("EUVP-ImageNet Median", "imgnet_n02607072_863.jpg", "staged/EUVP_test515", "results/run_A6_improved/eval_test/EUVP_test515/enhanced/imgnet_n02607072_863.jpg", "results/run_A7_all_EUVP/eval_test/EUVP_test515/enhanced/imgnet_n02607072_863.jpg", "results/baseline/eval_test/selected_samples_euvp/enhanced/imgnet_n02607072_863.jpg", "A6: 23.11 / 0.839 | A7: 35.44 / 0.965"),
        ("EUVP-Scenes Median", "scenes_im_u83_.jpg", "staged/EUVP_test515", "results/run_A6_improved/eval_test/EUVP_test515/enhanced/scenes_im_u83_.jpg", "results/run_A7_all_EUVP/eval_test/EUVP_test515/enhanced/scenes_im_u83_.jpg", "results/baseline/eval_test/selected_samples_euvp/enhanced/scenes_im_u83_.jpg", "A6: 33.35 / 0.967 | A7: 34.28 / 0.970"),
    ]
    
    fig, axes = plt.subplots(4, 5, figsize=(15.0, 12.0))
    col_titles = ["Input", "Baseline", "Proposed DGFA (A6)", "DGFA (A7 all-EUVP)", "Reference (Ground Truth)"]
    
    for row_idx, (label, fn, base_dir, p_a6, p_a7, p_base, score_str) in enumerate(items):
        p_in = os.path.join(base_dir, "input", fn)
        p_ref = os.path.join(base_dir, "label", fn)
        
        imgs = [Image.open(p) for p in [p_in, p_base, p_a6, p_a7, p_ref]]
        
        for col_idx, im in enumerate(imgs):
            ax = axes[row_idx, col_idx]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=11, fontweight="bold", pad=8)
            if col_idx == 0:
                ax.set_ylabel(label, fontsize=10.5, fontweight="bold", labelpad=8)
            if col_idx == 2:
                ax.set_xlabel(score_str, fontsize=9.0, labelpad=4, fontweight="medium")
                
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_qualitative_medians.png"))
    fig.savefig(os.path.join(OUT_DIR, "fig_qualitative_medians.pdf"))
    plt.close(fig)
    print("  Saved Qualitative Medians.")


if __name__ == "__main__":
    plot_fig2_ladder()
    plot_fig3_barplot()
    plot_fig7_partition_psnr()
    plot_fig8_and_fig9_validation_curves()
    plot_fig4_qualitative()
    plot_fig5_and_fig6_zoomed()
    plot_fig_qualitative_medians()
    print("\nAll Part 3 figures successfully generated in 300 dpi PNG and PDF!")
