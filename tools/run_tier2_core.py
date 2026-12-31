"""Tier 2 Core Orchestrator (Auto-resumable, Sequential, Blind-Evaluated).

Runs 3 experiments on the exact same 10,634-pair multi-domain split (bf16, bs=16, 60k iters = 90 epochs):
  1. a0_multidomain       — SeaDiff 5.98M baseline, blind DDIM-10 validation
  2. a7_clean_ddim10      — Full DGFA 8.36M, blind DDIM-10 validation
  3. dgfa_supervised_unet — Plain non-diffusion DGFA U-Net (x_t=I, t=0), blind 1-step val

After each run completes (resuming from last.pt if restarted), evaluates best.pt blindly
on UIEB-100, EUVP-515, EUVP-491 (dedup), UIEB_chall60, U45 (full & dedup), and native res.
Finally computes paired Wilcoxon signed-rank tests on per-image PSNR (UIEB-100 & EUVP-491).
"""

import csv
import json
import os
import sys
import time
from itertools import combinations

import numpy as np
from scipy.stats import wilcoxon
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.config import load_config
from src.trainer import Trainer
from models.dgfa.docdiff import build_model_from_config
from models.diffusion.schedule import Schedule
from src.checkpoint import load_checkpoint
from tools.run_tier1_revisions import build_overlap_manifest, eval_model_mode

RUNS = [
    ("run1_A0_seadiff_multidomain_ddim10", "configs/experiments/run1_A0_seadiff_multidomain_ddim10.yml", "ddim", 10),
    ("run2_DGFA_M_multidomain_ddim10", "configs/experiments/run2_DGFA_M_multidomain_ddim10.yml", "ddim", 10),
    ("run3_DGFA_M_supervised_1step", "configs/experiments/run3_DGFA_M_supervised_1step.yml", "blind_t0", 1),
]

OUT_M2 = "results/revisions/m2_baselines"


def train_one(name: str, cfg_path: str):
    cfg = load_config(cfg_path)
    out_dir = cfg.OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    last_ckpt = os.path.join(out_dir, "last.pt")
    done_flag = os.path.join(out_dir, "TRAINING_DONE")

    if os.path.isfile(done_flag):
        print(f"\n[Tier2] SKIP training {name} (TRAINING_DONE exists)", flush=True)
        return

    resume_path = last_ckpt if os.path.isfile(last_ckpt) else None
    if resume_path:
        ckpt_meta = torch.load(resume_path, map_location="cpu", weights_only=False)
        it = int(ckpt_meta.get("iteration", 0))
        if it >= int(cfg.ITERATION_MAX):
            print(f"\n[Tier2] {name} already at iteration {it}/{cfg.ITERATION_MAX}; marking done.", flush=True)
            with open(done_flag, "w") as f:
                f.write(f"iter={it}\n")
            return
        print(f"\n[Tier2] RESUMING {name} from {resume_path} (iter {it}/{cfg.ITERATION_MAX})", flush=True)
    else:
        print(f"\n[Tier2] STARTING {name} fresh ({cfg_path})", flush=True)

    t0 = time.time()
    trainer = Trainer(cfg, resume=resume_path)
    trainer.train()
    elapsed = (time.time() - t0) / 3600.0
    with open(done_flag, "w") as f:
        f.write(f"iter={cfg.ITERATION_MAX} elapsed_h={elapsed:.3f} best_metric={trainer.best_metric} best_iter={trainer.best_iteration}\n")
    print(f"[Tier2] FINISHED {name} in {elapsed:.2f} h (best={trainer.best_metric} @ {trainer.best_iteration})", flush=True)
    del trainer
    torch.cuda.empty_cache()


def evaluate_one(name: str, cfg_path: str, eval_mode: str, ddim_steps: int, manifest: dict):
    cfg = load_config(cfg_path)
    best_ckpt = os.path.join(cfg.OUTPUT_DIR, "best.pt")
    if not os.path.isfile(best_ckpt):
        best_ckpt = os.path.join(cfg.OUTPUT_DIR, "last.pt")
    out_dir = os.path.join(OUT_M2, name)
    os.makedirs(out_dir, exist_ok=True)
    summary_p = os.path.join(out_dir, "summary.json")
    if os.path.isfile(summary_p):
        print(f"[Tier2] SKIP eval {name} (cached {summary_p})", flush=True)
        with open(summary_p) as f:
            return json.load(f)

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    net = build_model_from_config(cfg).to(dev)
    info = load_checkpoint(best_ckpt, network=net, device=str(dev), strict=False)
    net.eval()
    sched = Schedule(cfg.SCHEDULE, cfg.TIMESTEPS)
    print(f"\n[Tier2] EVALUATING {name} ({best_ckpt}, iter={info.get('iteration')}) mode={eval_mode}/{ddim_steps}", flush=True)

    # Temporarily redirect eval_model_mode output to results/revisions/m2_baselines/<name>
    import tools.run_tier1_revisions as tr1
    orig_m1, orig_m6 = tr1.M1_DIR, tr1.M6_DIR
    tr1.M1_DIR = OUT_M2
    tr1.M6_DIR = OUT_M2
    try:
        res = eval_model_mode(
            name, net, sched, eval_mode, ddim_steps, dev, manifest,
            batch_size=16, save_uieb_pngs=True, compute_nr=True,
        )
    finally:
        tr1.M1_DIR, tr1.M6_DIR = orig_m1, orig_m6

    res["checkpoint"] = best_ckpt
    res["best_iteration"] = info.get("iteration")
    res["best_val_psnr"] = info.get("best_metric")
    with open(summary_p, "w") as f:
        json.dump(res, f, indent=2)
    del net
    torch.cuda.empty_cache()
    return res


def _load_per_image_psnr(model_name: str, eval_mode: str, ddim_steps: int, split_names: list, dedup_only: bool = False):
    sub = os.path.join(OUT_M2, model_name)
    vals = []
    for sp in split_names:
        p = os.path.join(sub, sp, "metrics_per_image.csv")
        if not os.path.isfile(p):
            return None
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if dedup_only and int(r.get("excluded", 0)) == 1:
                    continue
                vals.append(float(r["PSNR"]))
    return np.asarray(vals, dtype=np.float64)


def write_comparison_and_wilcoxon(results: dict):
    tests = {}
    names = [r[0] for r in RUNS]
    mode_map = {r[0]: (r[2], r[3]) for r in RUNS}
    for bench_label, splits, dedup in [
        ("UIEB_test100", ["UIEB_test100"], False),
        ("EUVP_491_dedup", ["EUVP_dark_test", "EUVP_imagenet_test", "EUVP_scenes_test"], True),
        ("EUVP_515_full", ["EUVP_dark_test", "EUVP_imagenet_test", "EUVP_scenes_test"], False),
    ]:
        tests[bench_label] = {}
        for a, b in combinations(names, 2):
            va = _load_per_image_psnr(a, *mode_map[a], splits, dedup)
            vb = _load_per_image_psnr(b, *mode_map[b], splits, dedup)
            if va is not None and vb is not None and len(va) == len(vb):
                stat, pval = wilcoxon(va, vb, zero_method="wilcox")
                tests[bench_label][f"{a}_vs_{b}"] = {
                    "n": int(len(va)),
                    "mean_a": float(va.mean()),
                    "mean_b": float(vb.mean()),
                    "delta_b_minus_a": float((vb - va).mean()),
                    "wilcoxon_stat": float(stat),
                    "p_value": float(pval),
                }

    out = {"runs": results, "wilcoxon_tests": tests}
    with open(os.path.join(OUT_M2, "comparison_table.json"), "w") as f:
        json.dump(out, f, indent=2)

    lines = [
        "# Tier 2 Core Comparison (10,634 Multi-Domain Split, Strict Blind Validation)\n",
        "| Model | Best Iter | Val PSNR | UIEB-100 (nat) | EUVP-515 | EUVP-491 Dedup | Chall-60 (UCIQE/UIQM) | U45 Full (UCIQE/UIQM) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in names:
        r = results[name]
        u = r["datasets"]["UIEB_test100"]["full"]
        c515 = r["EUVP_515_full"]
        c491 = r["EUVP_499_dedup"]
        ch = r["datasets"]["UIEB_chall60"]["full"]
        u45 = r["datasets"]["U45_eval"]["full"]
        lines.append(
            f"| `{name}` | {r['best_iteration']} | {r['best_val_psnr']:.2f} | "
            f"{u['PSNR']['mean']:.2f} ({u['PSNR_NATIVE']['mean']:.2f}) | "
            f"{c515['PSNR']:.2f} / {c515['SSIM']:.4f} | "
            f"{c491['PSNR']:.2f} / {c491['SSIM']:.4f} | "
            f"{ch['UCIQE']['mean']:.4f} / {ch['UIQM']['mean']:.4f} | "
            f"{u45['UCIQE']['mean']:.4f} / {u45['UIQM']['mean']:.4f} |"
        )
    lines.append("\n## Paired Wilcoxon Signed-Rank Tests (Per-Image PSNR)\n")
    for bl, pairs in tests.items():
        lines.append(f"### {bl}")
        for pk, pv in pairs.items():
            lines.append(f"- **{pk}** (n={pv['n']}): Δ={pv['delta_b_minus_a']:+.3f} dB, W={pv['wilcoxon_stat']:.1f}, p={pv['p_value']:.3e}")
    with open(os.path.join(OUT_M2, "comparison_table.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines), flush=True)


def main():
    os.makedirs(OUT_M2, exist_ok=True)
    manifest = build_overlap_manifest("results/revisions/m6_audit/overlap_manifest.json")
    results = {}
    for name, cfg_path, eval_mode, ddim_steps in RUNS:
        train_one(name, cfg_path)
        results[name] = evaluate_one(name, cfg_path, eval_mode, ddim_steps, manifest)
    write_comparison_and_wilcoxon(results)
    print("\n[Tier2] ALL 3 CORE EXPERIMENTS & EVALUATIONS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
