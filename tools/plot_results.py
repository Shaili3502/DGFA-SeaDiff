"""Publication plots from CSV data (Phase 7 + A7 extension) — stdlib SVG only.

Reads validation_history.csv, training_history.csv, checkpoint_metrics.csv
under results/<experiment>/metrics/ and final_test_summary.csv under
results/<experiment>/evaluation_final/ and writes SVG figures to
results/<experiment>/plots/:

Base (existing, unchanged):
  1. validation_psnr_vs_iteration.svg
  2. validation_ssim_vs_iteration.svg
  3. training_loss_vs_iteration.svg
  4. uieb_test_psnr_vs_checkpoint.svg
  5. euvp_test_psnr_vs_checkpoint.svg
  6. uieb_test_ssim_vs_checkpoint.svg
  7. euvp_test_ssim_vs_checkpoint.svg
  8. uieb_vs_euvp_psnr.svg
  9. uieb_vs_euvp_ssim.svg

A7 extension (additive; skipped with 'waiting for A7 final metrics' when
source CSVs lack rows — never fabricated):
  10. uieb_val_psnr_vs_iteration.svg (+ dark/imagenet/scenes variants)
  11. per_domain_val_ssim_vs_iteration.svg
  12. final_test_psnr_by_dataset.svg (mean values; std in source CSV)
  13. final_test_ssim_by_dataset.svg
  14. a6_vs_a7_validation_psnr.svg (overlay when both histories exist)
  15. a6_vs_a7_convergence_loss.svg (training-loss overlay)
  16. best_checkpoint_comparison.svg (best val PSNR markers A6 vs A7)

No smoothing, no fabrication: raw CSV points + axes. SVG is vector and
publication-usable. No third-party dependency (matplotlib is not installed).

Usage:
    python tools/plot_results.py --experiment_dir results/run_A6_balanced
    python tools/plot_results.py --experiment_dir results/run_A7_all_EUVP
    python tools/plot_results.py --experiment_dir results/run_A7_all_EUVP --compare_dir results/run_A6_improved
"""

import argparse
import csv
import html
import os


def read_csv_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _num(v):
    try:
        x = float(v)
        return x if x == x else None
    except (TypeError, ValueError):
        return None


def line_svg(path, title, xlabel, ylabel, series, width=760, height=460):
    """series: list of (label, color, [(x, y), ...]). Raw points + polyline."""
    margin = {"l": 70, "r": 20, "t": 46, "b": 56}
    iw, ih = width - margin["l"] - margin["r"], height - margin["t"] - margin["b"]
    pts = [(x, y) for _, _, s in series for x, y in s if x is not None and y is not None]
    if not pts:
        raise ValueError(f"No plottable points for {title}")
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmax == xmin:
        xmax = xmin + 1.0
    if ymax == ymin:
        ymax = ymin + 1e-6
        ymin = ymin - 1e-6
    xpad = (xmax - xmin) * 0.04
    ypad = (ymax - ymin) * 0.10
    xmin -= xpad
    xmax += xpad
    ymin -= ypad
    ymax += ypad

    def sx(x):
        return margin["l"] + (x - xmin) / (xmax - xmin) * iw

    def sy(y):
        return margin["t"] + ih - (y - ymin) / (ymax - ymin) * ih

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        f"<rect width='{width}' height='{height}' fill='white'/>",
        f"<text x='{width/2}' y='24' text-anchor='middle' font-size='16' "
        f"font-family='sans-serif'>{html.escape(title)}</text>",
        f"<text x='{width/2}' y='{height-8}' text-anchor='middle' font-size='12' "
        f"font-family='sans-serif'>{html.escape(xlabel)}</text>",
        f"<text x='14' y='{height/2}' text-anchor='middle' font-size='12' "
        f"font-family='sans-serif' transform='rotate(-90 14 {height/2})'>"
        f"{html.escape(ylabel)}</text>",
    ]
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yv = ymin + frac * (ymax - ymin)
        yy = sy(yv)
        parts.append(
            f"<line x1='{margin['l']}' y1='{yy:.1f}' x2='{width-margin['r']}' "
            f"y2='{yy:.1f}' stroke='#e0e0e0'/>"
            f"<text x='{margin['l']-6}' y='{yy+4:.1f}' text-anchor='end' "
            f"font-size='10' font-family='sans-serif'>{yv:.3g}</text>")
    n_ticks = min(6, max(2, len({p[0] for p in pts})))
    for i in range(n_ticks):
        xv = xmin + xpad * 0 + i * (xmax - xmin) / max(1, n_ticks - 1)
        xx = sx(xv)
        parts.append(
            f"<text x='{xx:.1f}' y='{height-margin['b']+18}' text-anchor='middle' "
            f"font-size='10' font-family='sans-serif'>{xv:.3g}</text>")
    for label, color, s in series:
        clean = [(x, y) for x, y in s if x is not None and y is not None]
        if not clean:
            continue
        pl = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in sorted(clean))
        parts.append(
            f"<polyline points='{pl}' fill='none' stroke='{color}' "
            f"stroke-width='2'/>")
        for x, y in sorted(clean):
            parts.append(
                f"<circle cx='{sx(x):.1f}' cy='{sy(y):.1f}' r='2.6' "
                f"fill='{color}'/>")
    lx = margin["l"] + 8
    ly = margin["t"] + 6
    for label, color, s in series:
        parts.append(
            f"<rect x='{lx}' y='{ly-10}' width='12' height='12' fill='{color}'/>"
            f"<text x='{lx+16}' y='{ly}' font-size='11' "
            f"font-family='sans-serif'>{html.escape(label)} (n={len(s)})</text>")
        ly += 18
    parts.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"[Plot] {path}")


def bar_svg(path, title, xlabel, ylabel, labels, means, stds=None,
          width=760, height=460):
    """Simple mean±std bar chart (std as error whiskers). No fabrication."""
    import html as _html
    margin = {"l": 70, "r": 20, "t": 46, "b": 90}
    iw, ih = width - margin["l"] - margin["r"], height - margin["t"] - margin["b"]
    clean = [(lb, m) for lb, m in zip(labels, means) if m is not None and m == m]
    if not clean:
        raise ValueError(f"No plottable bars for {title}")
    vals = [m for _, m in clean]
    ymin = min(vals + [0.0])
    ymax = max(vals)
    if ymax == ymin:
        ymax, ymin = ymax + 1e-6, ymin - 1e-6
    ypad = (ymax - ymin) * 0.12
    ymin -= ypad
    ymax += ypad

    def sy(y):
        return margin["t"] + ih - (y - ymin) / (ymax - ymin) * ih

    n = len(clean)
    slot = iw / n
    bw = min(64.0, slot * 0.55)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        f"<rect width='{width}' height='{height}' fill='white'/>",
        f"<text x='{width/2}' y='24' text-anchor='middle' font-size='16' "
        f"font-family='sans-serif'>{_html.escape(title)}</text>",
        f"<text x='{width/2}' y='{height-8}' text-anchor='middle' font-size='12' "
        f"font-family='sans-serif'>{_html.escape(xlabel)}</text>",
        f"<text x='14' y='{height/2}' text-anchor='middle' font-size='12' "
        f"font-family='sans-serif' transform='rotate(-90 14 {height/2})'>"
        f"{_html.escape(ylabel)}</text>",
    ]
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yv = ymin + frac * (ymax - ymin)
        yy = sy(yv)
        parts.append(
            f"<line x1='{margin['l']}' y1='{yy:.1f}' x2='{width-margin['r']}' "
            f"y2='{yy:.1f}' stroke='#e0e0e0'/>"
            f"<text x='{margin['l']-6}' y='{yy+4:.1f}' text-anchor='end' "
            f"font-size='10' font-family='sans-serif'>{yv:.3g}</text>")
    std_map = dict(zip(labels, stds)) if stds else {}
    for i, (lb, m) in enumerate(clean):
        cx = margin["l"] + slot * (i + 0.5)
        x0, x1 = cx - bw / 2, cx + bw / 2
        y0, y1 = sy(ymin if ymin > 0 else 0.0), sy(m)
        if y1 > y0:
            y0, y1 = y1, y0
        parts.append(f"<rect x='{x0:.1f}' y='{y1:.1f}' width='{bw:.1f}' "
                     f"height='{max(1.0, y0-y1):.1f}' fill='{colors[i % len(colors)]}'/>")
        s = std_map.get(lb)
        if s is not None and s == s:
            parts.append(
                f"<line x1='{cx:.1f}' y1='{sy(m-s):.1f}' x2='{cx:.1f}' "
                f"y2='{sy(m+s):.1f}' stroke='black' stroke-width='1.5'/>")
        parts.append(f"<text x='{cx:.1f}' y='{height-margin['b']+16}' text-anchor='middle' "
                     f"font-size='10' font-family='sans-serif'>{_html.escape(lb)}</text>")
        parts.append(f"<text x='{cx:.1f}' y='{y1-6:.1f}' text-anchor='middle' "
                     f"font-size='10' font-family='sans-serif'>{m:.2f}</text>")
    parts.append("</svg>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"[Plot] {path}")


def main():
    ap = argparse.ArgumentParser(description="Generate SVG plots from CSVs.")
    ap.add_argument("--experiment_dir", required=True)
    ap.add_argument("--compare_dir", default=None,
                    help="Optional second experiment (e.g. A6) for A6-vs-A7 overlays.")
    args = ap.parse_args()
    metrics_dir = os.path.join(args.experiment_dir, "metrics")
    plots_dir = os.path.join(args.experiment_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    val_csv = os.path.join(metrics_dir, "validation_history.csv")
    ckpt_csv = os.path.join(metrics_dir, "checkpoint_metrics.csv")
    train_csv = os.path.join(metrics_dir, "training_history.csv")

    made = []
    if os.path.isfile(val_csv):
        rows = read_csv_rows(val_csv)
        it = [_num(r.get("iteration")) for r in rows]
        line_svg(os.path.join(plots_dir, "validation_psnr_vs_iteration.svg"),
                 "Validation PSNR vs iteration", "iteration", "PSNR (dB)",
                 [("val PSNR", "#1f77b4",
                   [(a, _num(b.get("validation_psnr"))) for a, b in zip(it, rows)])])
        line_svg(os.path.join(plots_dir, "validation_ssim_vs_iteration.svg"),
                 "Validation SSIM vs iteration", "iteration", "SSIM",
                 [("val SSIM", "#2ca02c",
                   [(a, _num(b.get("validation_ssim"))) for a, b in zip(it, rows)])])
        made += ["validation_psnr", "validation_ssim"]
        if not os.path.isfile(train_csv):
            line_svg(os.path.join(plots_dir, "training_loss_vs_iteration.svg"),
                     "Training loss vs iteration", "iteration", "loss",
                     [("train loss", "#d62728",
                       [(a, _num(b.get("training_loss"))) for a, b in zip(it, rows)])])
            made += ["training_loss"]
    else:
        print(f"[Plot] missing {val_csv} (run training first)")

    if os.path.isfile(train_csv):
        trows = read_csv_rows(train_csv)
        tit = [_num(r.get("iteration")) for r in trows]
        line_svg(os.path.join(plots_dir, "training_loss_vs_iteration.svg"),
                 "Training loss vs iteration", "iteration", "loss",
                 [("train loss", "#d62728",
                   [(a, _num(b.get("loss"))) for a, b in zip(tit, trows)])])
        made += ["training_loss"]

    if os.path.isfile(ckpt_csv):
        rows = read_csv_rows(ckpt_csv)
        uieb = [(r) for r in rows if r.get("dataset") == "UIEB"]
        euvp = [(r) for r in rows if r.get("dataset") == "EUVP"]
        ui = [(_num(r.get("iteration")), _num(r.get("mean_psnr"))) for r in uieb]
        ei = [(_num(r.get("iteration")), _num(r.get("mean_psnr"))) for r in euvp]
        us = [(_num(r.get("iteration")), _num(r.get("mean_ssim"))) for r in uieb]
        es = [(_num(r.get("iteration")), _num(r.get("mean_ssim"))) for r in euvp]
        line_svg(os.path.join(plots_dir, "uieb_test_psnr_vs_checkpoint.svg"),
                 "UIEB test PSNR vs checkpoint (retrospective)", "iteration",
                 "PSNR (dB)", [("UIEB", "#1f77b4", ui)])
        line_svg(os.path.join(plots_dir, "euvp_test_psnr_vs_checkpoint.svg"),
                 "EUVP test PSNR vs checkpoint (retrospective)", "iteration",
                 "PSNR (dB)", [("EUVP", "#ff7f0e", ei)])
        line_svg(os.path.join(plots_dir, "uieb_test_ssim_vs_checkpoint.svg"),
                 "UIEB test SSIM vs checkpoint (retrospective)", "iteration",
                 "SSIM", [("UIEB", "#1f77b4", us)])
        line_svg(os.path.join(plots_dir, "euvp_test_ssim_vs_checkpoint.svg"),
                 "EUVP test SSIM vs checkpoint (retrospective)", "iteration",
                 "SSIM", [("EUVP", "#ff7f0e", es)])
        line_svg(os.path.join(plots_dir, "uieb_vs_euvp_psnr.svg"),
                 "UIEB vs EUVP test PSNR (retrospective)", "iteration",
                 "PSNR (dB)", [("UIEB", "#1f77b4", ui), ("EUVP", "#ff7f0e", ei)])
        line_svg(os.path.join(plots_dir, "uieb_vs_euvp_ssim.svg"),
                 "UIEB vs EUVP test SSIM (retrospective)", "iteration",
                 "SSIM", [("UIEB", "#1f77b4", us), ("EUVP", "#ff7f0e", es)])
        made += ["ckpt_psnr", "ckpt_ssim", "comparison"]
    else:
        print(f"[Plot] missing {ckpt_csv} (run evaluate_checkpoints.py first)")

    # ---- A7 extension: per-domain validation curves (from validation_history) ----
    if os.path.isfile(val_csv):
        rows = read_csv_rows(val_csv)
        it = [_num(r.get("iteration")) for r in rows]
        per_domain_psnr = [
            ("UIEB", "#1f77b4", "uieb_val_psnr"),
            ("Dark", "#ff7f0e", "euvp_dark_val_psnr"),
            ("ImageNet", "#2ca02c", "euvp_imagenet_val_psnr"),
            ("Scenes", "#d62728", "euvp_scenes_val_psnr"),
        ]
        for label, color, col in per_domain_psnr:
            pts = [(a, _num(b.get(col))) for a, b in zip(it, rows)]
            pts = [(x, y) for x, y in pts if x is not None and y is not None and y == y]
            if len(pts) >= 1:
                try:
                    line_svg(os.path.join(plots_dir, f"{label.lower()}_val_psnr_vs_iteration.svg"),
                             f"{label} validation PSNR vs iteration", "iteration", "PSNR (dB)",
                             [(f"{label} val PSNR", color, pts)])
                    made += [f"{label.lower()}_val_psnr"]
                except ValueError:
                    pass
        ssim_series = []
        for label, color, col in [("UIEB", "#1f77b4", "uieb_val_ssim"),
                                  ("Dark", "#ff7f0e", "euvp_dark_val_ssim"),
                                  ("ImageNet", "#2ca02c", "euvp_imagenet_val_ssim"),
                                  ("Scenes", "#d62728", "euvp_scenes_val_ssim")]:
            pts = [(a, _num(b.get(col))) for a, b in zip(it, rows)]
            pts = [(x, y) for x, y in pts if x is not None and y is not None and y == y]
            if pts:
                ssim_series.append((f"{label} val SSIM", color, pts))
        if ssim_series:
            try:
                line_svg(os.path.join(plots_dir, "per_domain_val_ssim_vs_iteration.svg"),
                         "Per-domain validation SSIM vs iteration", "iteration", "SSIM",
                         ssim_series)
                made += ["per_domain_val_ssim"]
            except ValueError:
                pass
    else:
        print("[Plot] waiting for A7 final metrics: no validation_history.csv yet")

    # ---- A7 extension: final test bars (from evaluation_final/final_test_summary.csv) ----
    final_csv = os.path.join(args.experiment_dir, "evaluation_final", "final_test_summary.csv")
    if os.path.isfile(final_csv):
        frows = [r for r in read_csv_rows(final_csv) if "aggregate" not in r.get("dataset", "")]
        labels = [r["dataset"] for r in frows]
        try:
            bar_svg(os.path.join(plots_dir, "final_test_psnr_by_dataset.svg"),
                    "Final test PSNR by dataset (mean±std)", "dataset", "PSNR (dB)",
                    labels, [_num(r.get("mean_psnr")) for r in frows],
                    [_num(r.get("std_psnr")) for r in frows])
            made += ["final_test_psnr"]
            bar_svg(os.path.join(plots_dir, "final_test_ssim_by_dataset.svg"),
                    "Final test SSIM by dataset (mean±std)", "dataset", "SSIM",
                    labels, [_num(r.get("mean_ssim")) for r in frows],
                    [_num(r.get("std_ssim")) for r in frows])
            made += ["final_test_ssim"]
        except ValueError as e:
            print(f"[Plot] final test bars skipped: {e}")
    else:
        print("[Plot] waiting for A7 final metrics: no evaluation_final/final_test_summary.csv yet")

    # ---- A7 extension: A6 vs A7 overlays (needs --compare_dir) ----
    if args.compare_dir:
        for fname, col, title, ylab, out in [
            ("validation_history.csv", "validation_psnr", "A6 vs A7 validation PSNR", "PSNR (dB)",
             "a6_vs_a7_validation_psnr.svg"),
            ("training_history.csv", None, "A6 vs A7 convergence (training loss)", "loss",
             "a6_vs_a7_convergence_loss.svg"),
        ]:
            p_main = os.path.join(args.experiment_dir, "metrics", fname)
            p_cmp = os.path.join(args.compare_dir, "metrics", fname)
            if os.path.isfile(p_main) and os.path.isfile(p_cmp):
                try:
                    r1, r2 = read_csv_rows(p_main), read_csv_rows(p_cmp)
                    if fname == "validation_history.csv":
                        s1 = [(a, _num(b.get("validation_psnr")))
                              for a, b in zip([_num(r.get("iteration")) for r in r1], r1)]
                        s2 = [(a, _num(b.get("validation_psnr")))
                              for a, b in zip([_num(r.get("iteration")) for r in r2], r2)]
                        nm1 = os.path.basename(os.path.normpath(args.experiment_dir))
                        nm2 = os.path.basename(os.path.normpath(args.compare_dir))
                    else:
                        s1 = [(a, _num(b.get("loss")))
                              for a, b in zip([_num(r.get("iteration")) for r in r1], r1)]
                        s2 = [(a, _num(b.get("loss")))
                              for a, b in zip([_num(r.get("iteration")) for r in r2], r2)]
                        nm1 = os.path.basename(os.path.normpath(args.experiment_dir)) + " loss"
                        nm2 = os.path.basename(os.path.normpath(args.compare_dir)) + " loss"
                    s1 = [(x, y) for x, y in s1 if x is not None and y is not None and y == y]
                    s2 = [(x, y) for x, y in s2 if x is not None and y is not None and y == y]
                    if s1 and s2:
                        line_svg(os.path.join(plots_dir, out), title, "iteration", ylab,
                                 [(nm1, "#1f77b4", s1), (nm2, "#ff7f0e", s2)])
                        made += [out.replace(".svg", "")]
                    # best-checkpoint marker plot (validation best_so_far)
                    if fname == "validation_history.csv":
                        b1 = [(a, _num(b.get("best_so_far")))
                              for a, b in zip([_num(r.get("iteration")) for r in r1], r1)]
                        b2 = [(a, _num(b.get("best_so_far")))
                              for a, b in zip([_num(r.get("iteration")) for r in r2], r2)]
                        b1 = [(x, y) for x, y in b1 if x is not None and y is not None and y == y]
                        b2 = [(x, y) for x, y in b2 if x is not None and y is not None and y == y]
                        if b1 and b2:
                            line_svg(os.path.join(plots_dir, "best_checkpoint_comparison.svg"),
                                     "Best-checkpoint comparison (val PSNR best-so-far)",
                                     "iteration", "best PSNR (dB)",
                                     [(nm1 + " best", "#1f77b4", b1),
                                      (nm2 + " best", "#ff7f0e", b2)])
                            made += ["best_checkpoint_comparison"]
                except ValueError as e:
                    print(f"[Plot] overlay {out} skipped: {e}")
            else:
                print(f"[Plot] waiting for A7 final metrics: overlay {out} needs both histories")
    print(f"[Plot] done: {made} -> {plots_dir}")


if __name__ == "__main__":
    main()
