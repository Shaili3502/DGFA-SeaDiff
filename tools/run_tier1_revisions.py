"""Tier 1 Revision Audit Runner (strictly blind, leak-free).

Executes:
  1. Exact SHA-256 + 64-bit dHash (Hamming <= 2) overlap audit -> overlap_manifest.json
  2. Unprocessed input baselines (FR at 336x336 & native res + unified UCIQE/UIQM)
  3. Blind t=0 (x_t=I, t=0) and DPM-Solver++ order=1 (DDIM 10/25/50 from x_T~N(0,I))
     for all 3 existing checkpoints:
       - a6_improved_60k    (checkpoints/a6_improved/best.pt, 8.36M DGFA, 60k)
       - a7_all_euvp_135k   (checkpoints/a7_all_euvp/best.pt, 8.36M DGFA, 135k)
       - dgfa_a6_final_400k (checkpoints/baseline/last.pt, 8.36M DGFA, 400k, val-leaked)
  4. Native-resolution FR metrics alongside 336x336 metrics (m6)
  5. Deduplicated EUVP-499 & U45-41 reporting alongside full N=515 & N=45
  6. Matched H100 + CPU (Intel Xeon Gold 6430, 4 threads) latency benchmarks
     for A0 (5.98M) and DGFA (8.36M) across NFE=1, 10, 25, 50, (1000 GPU).

Saves all outputs under results/revisions/{m1_sampling,m6_audit,m7_noref}/.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision.utils import save_image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from data.data import resolve_dataset_subdirs
from models.dgfa.docdiff import build_model_from_config
from models.diffusion.inference import run_blind_inference
from models.diffusion.schedule import Schedule
from src.checkpoint import load_checkpoint
from src.config import load_config
from utils.metrics import compute_all_metrics, psnr as psnr_fn, ssim as ssim_fn, mse100 as mse100_fn

OUT_ROOT = "results/revisions"
M1_DIR = os.path.join(OUT_ROOT, "m1_sampling")
M6_DIR = os.path.join(OUT_ROOT, "m6_audit")
M7_DIR = os.path.join(OUT_ROOT, "m7_noref")

MODELS = [
    ("DGFA_S_scenes_only_60k", "configs/legacy_runs/DGFA_S_scenes_only_60k.yml", "checkpoints/legacy_pre_audit/DGFA_S_scenes_only_60k/best.pt"),
    ("DGFA_M_multidomain_135k", "configs/legacy_runs/DGFA_M_multidomain_135k.yml", "checkpoints/legacy_pre_audit/DGFA_M_multidomain_135k/best.pt"),
    ("DGFA_S_400k_val_leaked", "configs/legacy_runs/DGFA_S_400k_val_leaked.yml", "checkpoints/legacy_pre_audit/DGFA_S_400k_val_leaked/last.pt"),
]

FR_DATASETS = [
    ("UIEB_test100", "staged/UIEB_test100"),
    ("EUVP_dark_test", "staged/EUVP_dark_test"),
    ("EUVP_imagenet_test", "staged/EUVP_imagenet_test"),
    ("EUVP_scenes_test", "staged/EUVP_scenes_test"),
]

NR_DATASETS = [
    ("UIEB_chall60", "staged/UIEB_chall60"),
    ("U45_eval", "staged/U45_eval"),
]

TRAIN_ROOTS_A7 = [
    "staged/UIEB_train700",
    "staged/EUVP_dark_train_A7",
    "staged/EUVP_imagenet_train_A7",
    "staged/EUVP_scenes_train1985",
]


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _dhash_64(path: str) -> int:
    img = Image.open(path).convert("L").resize((9, 8), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.ravel():
        bits = (bits << 1) | int(bool(b))
    return bits


def build_overlap_manifest(out_path: str) -> Dict:
    if os.path.isfile(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            return json.load(f)
    print("[Overlap] Computing SHA-256 + 64-bit dHash against A7 training pool (10,634 images)...", flush=True)
    t0 = time.time()
    train_sha = set()
    train_hashes = []
    valid_exts = {".png", ".jpg", ".jpeg", ".bmp"}
    for root in TRAIN_ROOTS_A7:
        in_dir = os.path.join(root, "input")
        for fn in sorted(os.listdir(in_dir)):
            if os.path.splitext(fn)[1].lower() not in valid_exts:
                continue
            p = os.path.join(in_dir, fn)
            train_sha.add(_sha256_file(p))
            train_hashes.append(_dhash_64(p))
    train_arr = np.array(train_hashes, dtype=np.uint64)

    def _check_split(root: str) -> Tuple[List[str], List[str], List[str]]:
        in_dir = os.path.join(root, "input")
        exact, near, all_excluded = [], [], []
        for fn in sorted(os.listdir(in_dir)):
            if os.path.splitext(fn)[1].lower() not in valid_exts:
                continue
            p = os.path.join(in_dir, fn)
            is_ex = _sha256_file(p) in train_sha
            h = np.uint64(_dhash_64(p))
            xor = np.bitwise_xor(train_arr, h)
            # vectorized popcount via uint8 view
            pop = np.unpackbits(xor.view(np.uint8)).reshape(len(xor), 64).sum(axis=1)
            is_nd = bool(np.any(pop <= 2))
            if is_ex:
                exact.append(fn)
            if is_nd:
                near.append(fn)
            if is_ex or is_nd:
                all_excluded.append(fn)
        return exact, near, all_excluded

    manifest = {"train_count": len(train_hashes), "splits": {}}
    for name, root in FR_DATASETS + NR_DATASETS:
        exact, near, excl = _check_split(root)
        manifest["splits"][name] = {
            "exact_duplicates": exact,
            "near_duplicates_dhash_le2": near,
            "excluded_all": excl,
            "excluded_count": len(excl),
        }
        print(f"  {name:20s}: exact={len(exact)}, near(dHash<=2)={len(near)}, excluded={len(excl)}", flush=True)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[Overlap] Saved manifest in {time.time() - t0:.1f}s -> {out_path}", flush=True)
    return manifest


def _load_image_tensor_336(path: str, mode: str = "RGB") -> Tuple[torch.Tensor, Tuple[int, int]]:
    im = Image.open(path).convert(mode)
    orig_wh = im.size  # (W, H)
    resized = im.resize((336, 336), Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    if mode == "L":
        return torch.from_numpy(arr).unsqueeze(0), orig_wh
    return torch.from_numpy(arr).permute(2, 0, 1), orig_wh


def _summarize_rows(rows: List[Dict], keys: List[str]) -> Dict:
    out = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r and r[k] is not None and not math.isnan(float(r[k]))]
        if vals:
            a = np.asarray(vals, dtype=np.float64)
            out[k] = {
                "mean": float(np.mean(a)),
                "std": float(np.std(a)),
                "median": float(np.median(a)),
                "min": float(np.min(a)),
                "max": float(np.max(a)),
                "count": int(len(a)),
            }
    return out


def eval_unprocessed_inputs(manifest: Dict):
    out_dir = os.path.join(M7_DIR, "unprocessed_input")
    summary_p = os.path.join(out_dir, "summary.json")
    if os.path.isfile(summary_p):
        print(f"\n=== Skipping Unprocessed Inputs (already saved: {summary_p}) ===", flush=True)
        with open(summary_p, "r", encoding="utf-8") as f:
            return json.load(f)
    print("\n=== Evaluating Unprocessed Inputs (Unified Metrics) ===", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    summary_all = {}

    for dname, root in FR_DATASETS + NR_DATASETS:
        p_in, p_gt, _, _ = resolve_dataset_subdirs(root)
        has_gt = bool(p_gt and os.path.isdir(p_gt))
        excl = set(manifest["splits"].get(dname, {}).get("excluded_all", []))
        files = sorted([f for f in os.listdir(p_in) if os.path.splitext(f)[1].lower() in {".png", ".jpg", ".jpeg", ".bmp"}])
        rows = []
        for fn in files:
            in_t, orig_wh = _load_image_tensor_336(os.path.join(p_in, fn), "RGB")
            row = {"filename": fn, "excluded": int(fn in excl)}
            if has_gt and os.path.isfile(os.path.join(p_gt, fn)):
                gt_pil = Image.open(os.path.join(p_gt, fn)).convert("RGB")
                gt_336 = torch.from_numpy(np.asarray(gt_pil.resize((336, 336), Image.BILINEAR), dtype=np.float32) / 255.0).permute(2, 0, 1)
                m336 = compute_all_metrics(in_t, gt_336, ["psnr", "ssim", "mse100", "uciqe", "uiqm"])
                row.update(m336)
                # native res
                in_nat = torch.from_numpy(np.asarray(Image.open(os.path.join(p_in, fn)).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)
                gt_nat = torch.from_numpy(np.asarray(gt_pil, dtype=np.float32) / 255.0).permute(2, 0, 1)
                if in_nat.shape != gt_nat.shape:
                    gt_nat = torch.from_numpy(np.asarray(gt_pil.resize((in_nat.shape[2], in_nat.shape[1]), Image.BILINEAR), dtype=np.float32) / 255.0).permute(2, 0, 1)
                row["PSNR_NATIVE"] = psnr_fn(in_nat, gt_nat)
                row["SSIM_NATIVE"] = ssim_fn(in_nat, gt_nat)
                row["MSE100_NATIVE"] = mse100_fn(in_nat, gt_nat)
            else:
                m_nr = compute_all_metrics(in_t, None, ["uciqe", "uiqm"])
                row.update(m_nr)
            rows.append(row)

        csv_p = os.path.join(out_dir, f"{dname}_per_image.csv")
        with open(csv_p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        keys = [k for k in rows[0].keys() if k not in ("filename", "excluded")]
        clean_rows = [r for r in rows if not r["excluded"]]
        summary_all[dname] = {
            "full_n": len(rows),
            "full": _summarize_rows(rows, keys),
            "dedup_n": len(clean_rows),
            "dedup": _summarize_rows(clean_rows, keys),
        }
        if has_gt:
            s = summary_all[dname]["dedup"]
            print(f"  Input {dname:18s} (N={len(rows)}, dedup={len(clean_rows)}): "
                  f"PSNR={s['PSNR']['mean']:.2f} (nat {s['PSNR_NATIVE']['mean']:.2f}), "
                  f"SSIM={s['SSIM']['mean']:.4f}, MSE100={s['MSE100']['mean']:.3f}, "
                  f"UCIQE={s['UCIQE']['mean']:.4f}, UIQM={s['UIQM']['mean']:.4f}", flush=True)
        else:
            s = summary_all[dname]["full"]
            sc = summary_all[dname]["dedup"]
            print(f"  Input {dname:18s} (N={len(rows)}, dedup={len(clean_rows)}): "
                  f"UCIQE={s['UCIQE']['mean']:.4f} (dedup {sc['UCIQE']['mean']:.4f}), "
                  f"UIQM={s['UIQM']['mean']:.4f} (dedup {sc['UIQM']['mean']:.4f})", flush=True)

    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_all, f, indent=2)
    return summary_all


def eval_model_mode(
    model_tag: str,
    network,
    schedule,
    mode: str,
    ddim_steps: int,
    device: torch.device,
    manifest: Dict,
    batch_size: int = 8,
    save_uieb_pngs: bool = False,
    compute_nr: bool = True,
) -> Dict:
    mode_tag = "blind_t0" if mode == "blind_t0" else f"ddim_{ddim_steps}"
    out_dir = os.path.join(M6_DIR if mode == "blind_t0" else M1_DIR, model_tag, mode_tag)
    if save_uieb_pngs:
        out_dir = os.path.join(M6_DIR, model_tag)
    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, "summary.json")
    if os.path.isfile(summary_path):
        print(f"\n--- [{model_tag}] mode={mode_tag} (SKIP: cached {summary_path}) ---", flush=True)
        with open(summary_path, "r", encoding="utf-8") as f:
            return json.load(f)

    print(f"\n--- [{model_tag}] mode={mode_tag} (bs={batch_size}) ---", flush=True)
    t_mode = time.time()
    all_summary = {"model_tag": model_tag, "mode": mode_tag, "ddim_steps": ddim_steps if mode != "blind_t0" else 1, "datasets": {}}

    for dname, root in FR_DATASETS + NR_DATASETS:
        p_in, p_gt, p_depth, p_hist = resolve_dataset_subdirs(root)
        has_gt = bool(p_gt and os.path.isdir(p_gt))
        excl = set(manifest["splits"].get(dname, {}).get("excluded_all", []))
        files = sorted([f for f in os.listdir(p_in) if os.path.splitext(f)[1].lower() in {".png", ".jpg", ".jpeg", ".bmp"}])

        d_out = os.path.join(out_dir, dname)
        os.makedirs(d_out, exist_ok=True)
        d_summary_path = os.path.join(d_out, "dataset_summary.json")
        enh_dir = os.path.join(d_out, "enhanced") if (save_uieb_pngs and dname == "UIEB_test100") else None
        if os.path.isfile(d_summary_path) and (enh_dir is None or os.path.isdir(enh_dir) and len(os.listdir(enh_dir)) >= len(files)):
            with open(d_summary_path, "r", encoding="utf-8") as f:
                all_summary["datasets"][dname] = json.load(f)
            print(f"  {dname:18s} (SKIP: cached)", flush=True)
            continue
        if enh_dir:
            os.makedirs(enh_dir, exist_ok=True)

        rows = []
        t_ds = time.time()
        for start in range(0, len(files), batch_size):
            batch_files = files[start : start + batch_size]
            imgs, depths, hists = [], [], []
            for fn in batch_files:
                im_t, _ = _load_image_tensor_336(os.path.join(p_in, fn), "RGB")
                dp_p = os.path.join(p_depth, fn) if p_depth else ""
                hi_p = os.path.join(p_hist, fn) if p_hist else ""
                dp_t = _load_image_tensor_336(dp_p, "L")[0] if (dp_p and os.path.isfile(dp_p)) else torch.zeros(1, 336, 336)
                hi_t = _load_image_tensor_336(hi_p, "RGB")[0] if (hi_p and os.path.isfile(hi_p)) else im_t.clone()
                imgs.append(im_t)
                depths.append(dp_t)
                hists.append(hi_t)

            img_b = torch.stack(imgs, dim=0).to(device)
            dep_b = torch.stack(depths, dim=0).to(device)
            his_b = torch.stack(hists, dim=0).to(device)

            # Deterministic inference (per-batch seed matches reproducibility)
            with torch.no_grad():
                if mode == "blind_t0":
                    pred_b = run_blind_inference(network, schedule, img_b, his_b, dep_b, mode="blind_t0", use_fast_A=True)
                else:
                    # Per-image seeded noise stacked so results are identical across batch sizes
                    from models.diffusion.inference import compute_model_priors, _call_denoiser
                    from models.diffusion.dpm_solver import DPM_Solver, NoiseScheduleVP, model_wrapper
                    priors = compute_model_priors(network, img_b, his_b, dep_b, use_fast_A=True)
                    cond_full = torch.cat((img_b.detach(), priors["J"], his_b), dim=1)
                    noises = []
                    for bi in range(len(batch_files)):
                        g = torch.Generator(device=device)
                        g.manual_seed(42 + start + bi)
                        noises.append(torch.randn((3, 336, 336), generator=g, device=device, dtype=img_b.dtype))
                    x_T = torch.stack(noises, dim=0)

                    def _denoiser_fn(x, t_input, **kwargs):
                        x_cat = torch.cat((x, cond_full), dim=1)
                        return _call_denoiser(network, x_cat, t_input, priors)

                    betas = schedule.get_betas().to(device)
                    ns = NoiseScheduleVP(schedule="discrete", betas=betas)
                    mfn = model_wrapper(_denoiser_fn, ns, model_type="x_start", model_kwargs={})
                    solver = DPM_Solver(mfn, ns, algorithm_type="dpmsolver++")
                    pred_b = torch.clamp(
                        solver.sample(x_T, steps=ddim_steps, order=1, skip_type="time_uniform", method="singlestep"),
                        0.0,
                        1.0,
                    )
            pred_cpu = pred_b.float().cpu()

            for bi, fn in enumerate(batch_files):
                pr = pred_cpu[bi]
                if enh_dir:
                    save_image(pr, os.path.join(enh_dir, fn))
                row = {"filename": fn, "excluded": int(fn in excl)}
                if has_gt and os.path.isfile(os.path.join(p_gt, fn)):
                    gt_pil = Image.open(os.path.join(p_gt, fn)).convert("RGB")
                    gt_336 = torch.from_numpy(np.asarray(gt_pil.resize((336, 336), Image.BILINEAR), dtype=np.float32) / 255.0).permute(2, 0, 1)
                    m_list = ["psnr", "ssim", "mse100"] + (["uciqe", "uiqm"] if compute_nr else [])
                    row.update(compute_all_metrics(pr, gt_336, m_list))
                    # Native-resolution evaluation (upsample 336x336 pred to original GT WxH)
                    pr_pil = Image.fromarray((pr.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8))
                    pr_nat = torch.from_numpy(np.asarray(pr_pil.resize(gt_pil.size, Image.BILINEAR), dtype=np.float32) / 255.0).permute(2, 0, 1)
                    gt_nat = torch.from_numpy(np.asarray(gt_pil, dtype=np.float32) / 255.0).permute(2, 0, 1)
                    row["PSNR_NATIVE"] = psnr_fn(pr_nat, gt_nat)
                    row["SSIM_NATIVE"] = ssim_fn(pr_nat, gt_nat)
                    row["MSE100_NATIVE"] = mse100_fn(pr_nat, gt_nat)
                else:
                    row.update(compute_all_metrics(pr, None, ["uciqe", "uiqm"]))
                rows.append(row)

        csv_p = os.path.join(d_out, "metrics_per_image.csv")
        with open(csv_p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        keys = [k for k in rows[0].keys() if k not in ("filename", "excluded")]
        clean_rows = [r for r in rows if not r["excluded"]]
        all_summary["datasets"][dname] = {
            "full_n": len(rows),
            "full": _summarize_rows(rows, keys),
            "dedup_n": len(clean_rows),
            "dedup": _summarize_rows(clean_rows, keys),
            "elapsed_sec": round(time.time() - t_ds, 2),
        }
        with open(d_summary_path, "w", encoding="utf-8") as f:
            json.dump(all_summary["datasets"][dname], f, indent=2)
        if has_gt:
            sf = all_summary["datasets"][dname]["full"]
            sd = all_summary["datasets"][dname]["dedup"]
            nr_str = f" UCIQE={sd['UCIQE']['mean']:.4f} UIQM={sd['UIQM']['mean']:.4f}" if compute_nr else ""
            print(f"  {dname:18s} (N={len(rows)}/{len(clean_rows)} dedup, {time.time()-t_ds:.1f}s): "
                  f"PSNR={sf['PSNR']['mean']:.2f} (dedup {sd['PSNR']['mean']:.2f}, nat {sd['PSNR_NATIVE']['mean']:.2f}) "
                  f"SSIM={sd['SSIM']['mean']:.4f} MSE100={sd['MSE100']['mean']:.3f}{nr_str}", flush=True)
        else:
            sf = all_summary["datasets"][dname]["full"]
            sd = all_summary["datasets"][dname]["dedup"]
            print(f"  {dname:18s} (N={len(rows)}/{len(clean_rows)} dedup, {time.time()-t_ds:.1f}s): "
                  f"UCIQE={sf['UCIQE']['mean']:.4f} (dedup {sd['UCIQE']['mean']:.4f}) "
                  f"UIQM={sf['UIQM']['mean']:.4f} (dedup {sd['UIQM']['mean']:.4f})", flush=True)

    # Composite EUVP-515 (full) and EUVP-499 (deduplicated)
    for label, subkey in [("EUVP_515_full", "full"), ("EUVP_499_dedup", "dedup")]:
        parts = ["EUVP_dark_test", "EUVP_imagenet_test", "EUVP_scenes_test"]
        n_key = "full_n" if subkey == "full" else "dedup_n"
        tot = sum(all_summary["datasets"][p][n_key] for p in parts)
        comp = {"n": tot}
        for mk in ["PSNR", "SSIM", "MSE100", "PSNR_NATIVE", "SSIM_NATIVE", "MSE100_NATIVE"]:
            comp[mk] = sum(all_summary["datasets"][p][subkey][mk]["mean"] * all_summary["datasets"][p][n_key] for p in parts) / tot
        all_summary[label] = comp
    c515 = all_summary["EUVP_515_full"]
    c499 = all_summary["EUVP_499_dedup"]
    print(f"  >> EUVP-{c515['n']} full:  PSNR={c515['PSNR']:.2f} (nat {c515['PSNR_NATIVE']:.2f}) SSIM={c515['SSIM']:.4f} MSE100={c515['MSE100']:.3f}")
    print(f"  >> EUVP-{c499['n']} dedup: PSNR={c499['PSNR']:.2f} (nat {c499['PSNR_NATIVE']:.2f}) SSIM={c499['SSIM']:.4f} MSE100={c499['MSE100']:.3f}  [{time.time()-t_mode:.1f}s]", flush=True)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_summary, f, indent=2)
    return all_summary


def run_latency_benchmarks():
    print("\n=== Matched Hardware Latency Benchmarks (GPU & CPU) ===", flush=True)
    num_threads = 4
    torch.set_num_threads(num_threads)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"
    cpu_model = platform.processor()
    try:
        out = subprocess.check_output("lscpu | grep 'Model name' | head -n1 | cut -d: -f2", shell=True).decode().strip()
        if out:
            cpu_model = out
    except Exception:
        pass
    print(f"GPU: {gpu_name} | CPU: {cpu_model} | torch_threads: {num_threads}", flush=True)

    specs = [
        ("A0_SeaDiff_5.98M", "configs/baseline_noDGFA_A6recipe.yml"),
        ("DGFA_8.36M", "configs/runs/run_A6_improved.yml"),
    ]
    rows = []

    for label, cfg_path in specs:
        cfg = load_config(cfg_path)
        net = build_model_from_config(cfg).eval()
        n_params = sum(p.numel() for p in net.parameters())
        sched = Schedule(cfg.SCHEDULE, cfg.TIMESTEPS)

        # GPU timings (1, 10, 25, 50, 1000)
        if torch.cuda.is_available():
            dev = torch.device("cuda:0")
            net_g = net.to(dev).eval()
            img = torch.rand(1, 3, 336, 336, device=dev)
            his = torch.rand(1, 3, 336, 336, device=dev)
            dep = torch.rand(1, 1, 336, 336, device=dev)
            for mode, steps, warm, runs in [
                ("blind_t0", 1, 3, 20),
                ("ddim", 10, 3, 20),
                ("ddim", 25, 3, 20),
                ("ddim", 50, 3, 20),
                ("ddim", 1000, 1, 3),
            ]:
                with torch.no_grad():
                    for _ in range(warm):
                        _ = run_blind_inference(net_g, sched, img, his, dep, mode=mode, ddim_steps=steps, seed=42)
                        torch.cuda.synchronize()
                    times = []
                    for _ in range(runs):
                        ev0 = torch.cuda.Event(enable_timing=True)
                        ev1 = torch.cuda.Event(enable_timing=True)
                        ev0.record()
                        _ = run_blind_inference(net_g, sched, img, his, dep, mode=mode, ddim_steps=steps, seed=42)
                        ev1.record()
                        torch.cuda.synchronize()
                        times.append(ev0.elapsed_time(ev1) / 1000.0)
                mu, sd = float(np.mean(times)), float(np.std(times))
                rows.append({
                    "model": label, "params": n_params, "device": gpu_name,
                    "threads": "N/A", "mode": mode, "nfe": steps,
                    "mean_sec": round(mu, 5), "std_sec": round(sd, 5),
                    "mean_ms": round(mu * 1000.0, 2), "fps": round(1.0 / mu, 2),
                    "warmups": warm, "runs": runs,
                })
                print(f"  {label:18s} | GPU | {mode:8s} NFE={steps:4d} | {mu*1000:9.2f} +/- {sd*1000:6.2f} ms ({1.0/mu:6.2f} FPS)", flush=True)

        # CPU timings (1, 10, 25; skip 1000 on CPU)
        dev = torch.device("cpu")
        net_c = net.to(dev).eval()
        img = torch.rand(1, 3, 336, 336, device=dev)
        his = torch.rand(1, 3, 336, 336, device=dev)
        dep = torch.rand(1, 1, 336, 336, device=dev)
        for mode, steps, warm, runs in [
            ("blind_t0", 1, 2, 5),
            ("ddim", 10, 1, 3),
            ("ddim", 25, 1, 2),
        ]:
            with torch.no_grad():
                for _ in range(warm):
                    _ = run_blind_inference(net_c, sched, img, his, dep, mode=mode, ddim_steps=steps, seed=42)
                times = []
                for _ in range(runs):
                    t0 = time.perf_counter()
                    _ = run_blind_inference(net_c, sched, img, his, dep, mode=mode, ddim_steps=steps, seed=42)
                    times.append(time.perf_counter() - t0)
            mu, sd = float(np.mean(times)), float(np.std(times))
            rows.append({
                "model": label, "params": n_params, "device": cpu_model,
                "threads": num_threads, "mode": mode, "nfe": steps,
                "mean_sec": round(mu, 5), "std_sec": round(sd, 5),
                "mean_ms": round(mu * 1000.0, 2), "fps": round(1.0 / mu, 3),
                "warmups": warm, "runs": runs,
            })
            print(f"  {label:18s} | CPU | {mode:8s} NFE={steps:4d} | {mu:9.3f} +/- {sd:6.3f} s  ({1.0/mu:6.3f} FPS)", flush=True)

    os.makedirs(M1_DIR, exist_ok=True)
    with open(os.path.join(M1_DIR, "latency_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump({"gpu": gpu_name, "cpu": cpu_model, "cpu_threads": num_threads, "results": rows}, f, indent=2)
    with open(os.path.join(M1_DIR, "latency_benchmark.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--skip_ddim", action="store_true")
    ap.add_argument("--skip_latency", action="store_true")
    ap.add_argument("--only_latency", action="store_true")
    args = ap.parse_args()

    os.makedirs(M1_DIR, exist_ok=True)
    os.makedirs(M6_DIR, exist_ok=True)
    os.makedirs(M7_DIR, exist_ok=True)

    if args.only_latency:
        run_latency_benchmarks()
        return

    dev = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    manifest = build_overlap_manifest(os.path.join(M6_DIR, "overlap_manifest.json"))
    input_summary = eval_unprocessed_inputs(manifest)

    master = {"overlap_manifest": os.path.join(M6_DIR, "overlap_manifest.json"), "unprocessed_input": input_summary, "models": {}}
    modes = [("blind_t0", 1)]
    if not args.skip_ddim:
        modes += [("ddim", 10), ("ddim", 25), ("ddim", 50)]

    # Run mode-major so blind_t0 for ALL 3 models finishes first (~2 min), then latency, then DDIM sweeps!
    loaded = {}
    for model_tag, cfg_path, ckpt_path in MODELS:
        master["models"][model_tag] = {"checkpoint": ckpt_path, "iteration": None, "modes": {}}

    for mode, steps in modes:
        mkey = "blind_t0" if mode == "blind_t0" else f"ddim_{steps}"
        for model_tag, cfg_path, ckpt_path in MODELS:
            if model_tag not in loaded:
                print(f"\n============================================================")
                print(f"LOADING: {model_tag} ({ckpt_path}) on {dev}")
                print(f"============================================================", flush=True)
                cfg = load_config(cfg_path)
                net = build_model_from_config(cfg).to(dev)
                info = load_checkpoint(ckpt_path, network=net, device=str(dev), strict=False)
                net.eval()
                sched = Schedule(cfg.SCHEDULE, cfg.TIMESTEPS)
                print(f"Loaded iter={info.get('iteration')}, best_metric_legacy_leaked={info.get('best_metric')}", flush=True)
                loaded[model_tag] = (net, sched, info.get("iteration"))
                master["models"][model_tag]["iteration"] = info.get("iteration")
            net, sched, _ = loaded[model_tag]
            res = eval_model_mode(
                model_tag, net, sched, mode, steps, dev, manifest,
                batch_size=args.batch_size,
                save_uieb_pngs=(mode == "blind_t0"),
                compute_nr=True,
            )
            master["models"][model_tag]["modes"][mkey] = res
        # Run latency benchmark right after blind_t0 finishes for all 3 models (before long DDIM sweeps)
        if mode == "blind_t0" and not args.skip_latency and not os.path.isfile(os.path.join(M1_DIR, "latency_benchmark.json")):
            run_latency_benchmarks()

    with open(os.path.join(OUT_ROOT, "tier1_master_summary.json"), "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)

    if not args.skip_latency and not os.path.isfile(os.path.join(M1_DIR, "latency_benchmark.json")):
        run_latency_benchmarks()

    print("\n[DONE] All Tier 1 blind evaluations & benchmarks saved under results/revisions/!", flush=True)


if __name__ == "__main__":
    main()
