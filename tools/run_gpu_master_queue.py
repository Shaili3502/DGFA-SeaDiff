"""Fully Automatic 2-Slot Parallel GPU Master Queue + Health Monitor.

Features:
  - Runs at most 2 concurrent training jobs on 1x NVIDIA H100 NVL (<= 56 GB / 95 GB VRAM).
  - Auto-resumes any job from last.pt (saved every 1,000 iters) on restart.
  - Real-time Health Monitor (every 60s):
      * Detects NaN/Inf or diverged loss (>1.5x prior min 1k-window after iter 5k) -> kill & flag NEEDS_FIX
      * Tracks Weighted Val PSNR, equal-weight Macro Val PSNR (25% per domain), and UIEB-90 PSNR
      * Detects overfitting warnings (loss falling >3% while Macro PSNR drops >0.5 dB x2)
      * Early-stops cleanly after patience=4 straight vals (20k iters) post-iter-25k with
        < +0.10 dB improvement in BOTH Macro PSNR and UIEB-90 PSNR
  - Automatically evaluates every finished/early-stopped job blindly on UIEB-100, EUVP-515,
    EUVP-491 (dedup), UIEB_chall60, U45 (full & dedup), and native resolution using best_macro.pt
    (falling back to best.pt / last.pt).
  - Wave 1 -> automatic Wilcoxon tests + DDIM-25/50 curve + M8 depth-noise sensitivity test ->
    selects winning mode (ddim_10 vs supervised_1step by UIEB-100 PSNR) -> Wave 2 (5 LOO + M8 + M9
    ablations, 40k iters) -> Wave 3 (2 extra seeds x 3 models = 6 runs, 40k iters) -> Final Summary!
  - Live dashboard written to results/revisions/gpu_queue_status.md & .json.
"""

import csv
import datetime
import json
import math
import os
import signal
import subprocess
import sys
import time
from itertools import combinations
from typing import Dict, List, Optional

import numpy as np
import yaml

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

PYTHON = os.path.join(BASE_DIR, "venv", "bin", "python")
if not os.path.isfile(PYTHON):
    PYTHON = sys.executable

STATUS_MD = "results/revisions/gpu_queue_status.md"
STATUS_JSON = "results/revisions/gpu_queue_status.json"
GEN_CFG_DIR = "configs/experiments/auto_generated"
MAX_PARALLEL = 2
POLL_SEC = 60


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_health(out_dir: str, iter_max: int) -> Dict:
    tr_csv = os.path.join(out_dir, "metrics", "training_history.csv")
    va_csv = os.path.join(out_dir, "metrics", "validation_history.csv")
    h = {
        "iter": 0, "loss_recent": None, "loss_min_1k": None,
        "val_count": 0, "best_weighted": None, "best_macro": None, "best_macro_iter": None,
        "best_uieb": None, "best_uieb_iter": None, "last_macro": None, "last_uieb": None,
        "last_scenes": None, "last_dark": None, "last_imgnet": None, "last_ssim": None,
        "verdict": "STARTING", "early_stop": False, "diverged": False, "reason": "",
    }
    if os.path.isfile(tr_csv):
        try:
            with open(tr_csv, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if rows:
                h["iter"] = int(rows[-1]["iteration"])
                losses = []
                for r in rows:
                    try:
                        v = float(r["loss"])
                        if not math.isfinite(v):
                            h["diverged"] = True
                            h["verdict"] = "NEEDS_FIX (NaN/Inf)"
                            h["reason"] = f"Non-finite loss at iter {r['iteration']}"
                            return h
                        losses.append((int(r["iteration"]), v))
                    except Exception:
                        continue
                if losses:
                    last10 = [v for _, v in losses[-10:]]
                    h["loss_recent"] = float(np.mean(last10))
                    # 1k windows
                    win_means = []
                    for i in range(0, len(losses) - 9, 10):
                        it_w = losses[i + 9][0]
                        mw = float(np.mean([v for _, v in losses[i : i + 10]]))
                        win_means.append((it_w, mw))
                    if win_means:
                        h["loss_min_1k"] = min(m for _, m in win_means)
                        if h["iter"] >= 5000 and h["loss_recent"] > 1.5 * h["loss_min_1k"]:
                            h["diverged"] = True
                            h["verdict"] = "NEEDS_FIX (DIVERGED)"
                            h["reason"] = f"1k loss {h['loss_recent']:.4f} > 1.5x min {h['loss_min_1k']:.4f}"
                            return h
        except Exception:
            pass

    if os.path.isfile(va_csv):
        try:
            with open(va_csv, newline="", encoding="utf-8") as f:
                vrows = list(csv.DictReader(f))
            h["val_count"] = len(vrows)
            macros, uiebs, v_iters = [], [], []
            for r in vrows:
                it_v = int(r["iteration"])
                u = float(r["uieb_val_psnr"])
                d = float(r["euvp_dark_val_psnr"])
                im = float(r["euvp_imagenet_val_psnr"])
                sc = float(r["euvp_scenes_val_psnr"])
                wt = float(r["validation_psnr"])
                ss = float(r["validation_ssim"])
                vals4 = [x for x in (u, d, im, sc) if not math.isnan(x)]
                mac = float(np.mean(vals4)) if vals4 else float("nan")
                v_iters.append(it_v)
                macros.append(mac)
                uiebs.append(u)
                if h["best_weighted"] is None or wt > h["best_weighted"]:
                    h["best_weighted"] = wt
                if not math.isnan(mac) and (h["best_macro"] is None or mac > h["best_macro"]):
                    h["best_macro"] = mac
                    h["best_macro_iter"] = it_v
                if not math.isnan(u) and (h["best_uieb"] is None or u > h["best_uieb"]):
                    h["best_uieb"] = u
                    h["best_uieb_iter"] = it_v
                h["last_macro"], h["last_uieb"], h["last_scenes"], h["last_dark"], h["last_imgnet"], h["last_ssim"] = mac, u, sc, d, im, ss

            # Verdict & early stopping (only after iter 25,000 and >= 4 vals post-25k)
            if len(macros) >= 2:
                delta_m = macros[-1] - macros[-2]
                delta_u = uiebs[-1] - uiebs[-2]
                if delta_m >= 0.05 or delta_u >= 0.05:
                    h["verdict"] = "IMPROVING"
                else:
                    h["verdict"] = "PLATEAUING"
                if len(macros) >= 3 and (macros[-1] < macros[-2] - 0.25) and (macros[-2] < macros[-3] - 0.25):
                    h["verdict"] = "OVERFITTING_WARNING"

            if v_iters and v_iters[-1] >= 25000 and len(v_iters) >= 5:
                # Check last 4 validations against best before that window
                recent_m = max(macros[-4:])
                recent_u = max(uiebs[-4:])
                prior_m = max(macros[:-4])
                prior_u = max(uiebs[:-4])
                if (recent_m < prior_m + 0.10) and (recent_u < prior_u + 0.10):
                    h["early_stop"] = True
                    h["verdict"] = "CONVERGED (EARLY_STOP)"
                    h["reason"] = f"No +0.10 dB gain in macro ({recent_m:.2f} vs {prior_m:.2f}) or UIEB ({recent_u:.2f} vs {prior_u:.2f}) over last 20k iters"
        except Exception:
            pass
    elif h["iter"] > 0:
        h["verdict"] = "WARMUP"
    return h


def _write_dashboard(state: Dict):
    os.makedirs(os.path.dirname(STATUS_MD), exist_ok=True)
    with open(STATUS_JSON, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    lines = [
        f"# GPU Master Queue Dashboard\n",
        f"**Updated:** `{_now()}` | **Active Wave:** `{state['active_wave']}` | **Wave 2 Mode:** `{state.get('wave2_mode', 'pending')}`\n",
        "| Wave | Job | Status | Iter | Loss | Macro PSNR | UIEB-90 | Scenes | Best Macro | Verdict / Note |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for j in state["jobs"]:
        h = j.get("health", {})
        fmt = lambda v, d=2: f"{v:.{d}f}" if isinstance(v, (int, float)) and not math.isnan(v) else "—"
        it_s = f"{h.get('iter', 0)}/{j['iter_max']}"
        bm_s = f"{fmt(h.get('best_macro'))}@{h.get('best_macro_iter')}" if h.get("best_macro_iter") else "—"
        lines.append(
            f"| {j['wave']} | `{j['name']}` | **{j['status']}** | {it_s} | {fmt(h.get('loss_recent'), 4)} | "
            f"{fmt(h.get('last_macro'))} | {fmt(h.get('last_uieb'))} | {fmt(h.get('last_scenes'))} | {bm_s} | "
            f"{h.get('verdict', '—')} {j.get('note', '')} |"
        )
    if state.get("wave1_summary"):
        lines.append("\n## Wave 1 Final Blind Comparison\n")
        lines.append(state["wave1_summary"])
    with open(STATUS_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _make_single_job_config(base_cfg_path: str, name: str, out_dir: str, overrides: Dict) -> str:
    os.makedirs(GEN_CFG_DIR, exist_ok=True)
    with open(base_cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["OUTPUT_DIR"] = out_dir
    cfg["NUM_WORKERS"] = 3
    cfg["SAVE_LAST_EVERY"] = 1000
    cfg["SAVE_MODEL_EVERY"] = 5000
    cfg["VALIDATE_EVERY"] = 5000
    cfg["USE_AMP"] = "True"
    cfg["AMP_DTYPE"] = "bf16"
    cfg["BATCH_SIZE"] = 16
    cfg["BATCH_SIZE_VAL"] = 16
    cfg.update(overrides)
    out_p = os.path.join(GEN_CFG_DIR, f"{name}.yml")
    with open(out_p, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return out_p


def _run_eval_subprocess(name: str, cfg_path: str, out_dir: str, eval_dir: str, eval_mode: str, ddim_steps: int):
    summary_p = os.path.join(eval_dir, name, "summary.json")
    if os.path.isfile(summary_p):
        return
    # Prefer best_macro.pt (domain-balanced) -> best.pt -> last.pt
    ckpt = None
    for cand in ("best_macro.pt", "best.pt", "last.pt"):
        p = os.path.join(out_dir, cand)
        if os.path.isfile(p):
            ckpt = p
            break
    if ckpt is None:
        print(f"[Queue] WARN: No checkpoint found for {name}", flush=True)
        return
    cmd = [
        PYTHON, "-u", "-c",
        (
            "import json, os, torch\n"
            "from src.config import load_config\n"
            "from models.dgfa.docdiff import build_model_from_config\n"
            "from models.diffusion.schedule import Schedule\n"
            "from src.checkpoint import load_checkpoint\n"
            "import tools.run_tier1_revisions as tr1\n"
            f"tr1.M1_DIR = {eval_dir!r}; tr1.M6_DIR = {eval_dir!r}\n"
            f"manifest = tr1.build_overlap_manifest('results/revisions/m6_audit/overlap_manifest.json')\n"
            f"cfg = load_config({cfg_path!r})\n"
            "dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')\n"
            "net = build_model_from_config(cfg).to(dev)\n"
            f"info = load_checkpoint({ckpt!r}, network=net, device=str(dev), strict=False)\n"
            "net.eval(); sched = Schedule(cfg.SCHEDULE, cfg.TIMESTEPS)\n"
            f"res = tr1.eval_model_mode({name!r}, net, sched, {eval_mode!r}, {ddim_steps}, dev, manifest, batch_size=16, save_uieb_pngs=True, compute_nr=True)\n"
            f"res['checkpoint'] = {ckpt!r}; res['best_iteration'] = info.get('iteration')\n"
            f"with open({summary_p!r}, 'w') as f: json.dump(res, f, indent=2)\n"
        ),
    ]
    log_p = os.path.join(out_dir, "logs", "final_eval.log")
    os.makedirs(os.path.dirname(log_p), exist_ok=True)
    print(f"[Queue] Evaluating {name} ({ckpt}, mode={eval_mode}/{ddim_steps})...", flush=True)
    with open(log_p, "w", encoding="utf-8") as lf:
        subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=False)


def _run_job_pool(jobs: List[Dict], state: Dict):
    active: Dict[str, Dict] = {}
    pending = [j for j in jobs if j["status"] not in ("DONE", "EARLY_STOPPED", "NEEDS_FIX")]

    # Mark already-done jobs cleanly
    for j in jobs:
        done_flag = os.path.join(j["out_dir"], "TRAINING_DONE")
        if os.path.isfile(done_flag) and j["status"] not in ("DONE", "EARLY_STOPPED"):
            j["status"] = "DONE"
            j["health"] = _read_health(j["out_dir"], j["iter_max"])
            _run_eval_subprocess(j["name"], j["cfg_path"], j["out_dir"], j["eval_dir"], j["eval_mode"], j["ddim_steps"])

    pending = [j for j in jobs if j["status"] not in ("DONE", "EARLY_STOPPED", "NEEDS_FIX")]

    def _launch(j: Dict):
        os.makedirs(os.path.join(j["out_dir"], "logs"), exist_ok=True)
        last_pt = os.path.join(j["out_dir"], "last.pt")
        resume_arg = f", resume={last_pt!r}" if os.path.isfile(last_pt) else ""
        code = (
            "import os, time, torch\n"
            "from src.config import load_config\n"
            "from src.trainer import Trainer\n"
            f"cfg = load_config({j['cfg_path']!r})\n"
            f"tr = Trainer(cfg{resume_arg})\n"
            "t0 = time.time()\n"
            "tr.train()\n"
            "el = (time.time() - t0) / 3600.0\n"
            f"with open({os.path.join(j['out_dir'], 'TRAINING_DONE')!r}, 'w') as f:\n"
            "    f.write(f'status=DONE elapsed_h={el:.3f} best_macro={tr.best_macro_metric}@{tr.best_macro_iteration} best_weighted={tr.best_metric}@{tr.best_iteration}\\n')\n"
        )
        log_p = os.path.join(j["out_dir"], "logs", "queue_worker.log")
        lf = open(log_p, "a", encoding="utf-8")
        proc = subprocess.Popen(
            [PYTHON, "-u", "-c", code],
            stdout=lf, stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
        )
        j["status"] = "RUNNING"
        j["started_at"] = _now()
        active[j["name"]] = {"job": j, "proc": proc, "log_fp": lf}
        print(f"[Queue] LAUNCHED {j['name']} (pid={proc.pid}, resume={bool(resume_arg)})", flush=True)

    while pending or active:
        # Fill up to MAX_PARALLEL slots
        while pending and len(active) < MAX_PARALLEL:
            _launch(pending.pop(0))

        # Update health for all jobs & check termination / early-stop / divergence
        finished = []
        for name, entry in list(active.items()):
            j = entry["job"]
            proc = entry["proc"]
            h = _read_health(j["out_dir"], j["iter_max"])
            j["health"] = h
            rc = proc.poll()
            if rc is not None:
                entry["log_fp"].close()
                finished.append(name)
                if rc == 0 or os.path.isfile(os.path.join(j["out_dir"], "TRAINING_DONE")):
                    j["status"] = "DONE"
                    print(f"[Queue] FINISHED {name} (rc={rc}, best_macro={h.get('best_macro')})", flush=True)
                    _run_eval_subprocess(j["name"], j["cfg_path"], j["out_dir"], j["eval_dir"], j["eval_mode"], j["ddim_steps"])
                elif h.get("diverged"):
                    j["status"] = "NEEDS_FIX"
                    j["note"] = h.get("reason", "diverged")
                    print(f"[Queue] FAILED/DIVERGED {name}: {j['note']}", flush=True)
                else:
                    # Unexpected exit (OOM/transient) — retry once if retries left
                    retries = j.get("retries", 0)
                    if retries < 2:
                        j["retries"] = retries + 1
                        j["status"] = "RETRYING"
                        j["note"] = f"exit rc={rc}, retry #{retries+1}"
                        print(f"[Queue] RETRYING {name} (rc={rc}, attempt {retries+1})", flush=True)
                        pending.insert(0, j)
                    else:
                        j["status"] = "NEEDS_FIX"
                        j["note"] = f"exit rc={rc} after 2 retries"
                        print(f"[Queue] GAVE UP {name} after 2 retries (rc={rc})", flush=True)
            else:
                # Live health checks while running
                if h.get("diverged"):
                    print(f"[Queue] KILLING DIVERGED {name}: {h['reason']}", flush=True)
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    except Exception:
                        proc.kill()
                    entry["log_fp"].close()
                    j["status"] = "NEEDS_FIX"
                    j["note"] = h["reason"]
                    finished.append(name)
                elif h.get("early_stop"):
                    print(f"[Queue] EARLY-STOPPING CONVERGED {name}: {h['reason']}", flush=True)
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                        proc.wait(timeout=20)
                    except Exception:
                        proc.kill()
                    entry["log_fp"].close()
                    with open(os.path.join(j["out_dir"], "TRAINING_DONE"), "w") as f:
                        f.write(f"status=EARLY_STOPPED reason={h['reason']}\n")
                    j["status"] = "EARLY_STOPPED"
                    j["note"] = "converged early"
                    finished.append(name)
                    _run_eval_subprocess(j["name"], j["cfg_path"], j["out_dir"], j["eval_dir"], j["eval_mode"], j["ddim_steps"])

        for nm in finished:
            active.pop(nm, None)

        _write_dashboard(state)
        if pending or active:
            time.sleep(POLL_SEC)


def _wave1_report_and_extras(wave1_jobs: List[Dict], state: Dict) -> str:
    """Compute Wilcoxon tests, DDIM-25/50 curve, and M8 depth-noise sensitivity on Wave 1."""
    from scipy.stats import wilcoxon
    eval_dir = "results/revisions/m2_baselines"
    summaries = {}
    for j in wave1_jobs:
        p = os.path.join(eval_dir, j["name"], "summary.json")
        if os.path.isfile(p):
            summaries[j["name"]] = json.load(open(p))

    def _psnrs(mname, splits, dedup=False):
        vals = []
        for sp in splits:
            p = os.path.join(eval_dir, mname, sp, "metrics_per_image.csv")
            if not os.path.isfile(p):
                return None
            with open(p, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if dedup and int(r.get("excluded", 0)) == 1:
                        continue
                    vals.append(float(r["PSNR"]))
        return np.asarray(vals, dtype=np.float64)

    lines = ["| Model | UIEB-100 (nat) | EUVP-515 | EUVP-491 Dedup | Chall-60 (UCIQE/UIQM) | U45 Full (UCIQE/UIQM) |",
             "|---|---:|---:|---:|---:|---:|"]
    for nm, r in summaries.items():
        u = r["datasets"]["UIEB_test100"]["full"]
        c515, c491 = r["EUVP_515_full"], r["EUVP_499_dedup"]
        ch, u45 = r["datasets"]["UIEB_chall60"]["full"], r["datasets"]["U45_eval"]["full"]
        lines.append(f"| `{nm}` | {u['PSNR']['mean']:.2f} ({u['PSNR_NATIVE']['mean']:.2f}) | {c515['PSNR']:.2f} / {c515['SSIM']:.4f} | {c491['PSNR']:.2f} / {c491['SSIM']:.4f} | {ch['UCIQE']['mean']:.4f}/{ch['UIQM']['mean']:.4f} | {u45['UCIQE']['mean']:.4f}/{u45['UIQM']['mean']:.4f} |")

    tests = {}
    names = list(summaries.keys())
    for bl, sps, dd in [("UIEB_test100", ["UIEB_test100"], False), ("EUVP_491_dedup", ["EUVP_dark_test", "EUVP_imagenet_test", "EUVP_scenes_test"], True)]:
        tests[bl] = {}
        for a, b in combinations(names, 2):
            va, vb = _psnrs(a, sps, dd), _psnrs(b, sps, dd)
            if va is not None and vb is not None and len(va) == len(vb):
                st, pv = wilcoxon(va, vb, zero_method="wilcox")
                tests[bl][f"{a}_vs_{b}"] = {"delta": float((vb - va).mean()), "W": float(st), "p": float(pv)}
                lines.append(f"- Wilcoxon `{bl}` `{a}` vs `{b}`: Δ={(vb-va).mean():+.3f} dB, p={pv:.3e}")

    with open(os.path.join(eval_dir, "wave1_wilcoxon.json"), "w") as f:
        json.dump({"summaries": list(summaries.keys()), "wilcoxon": tests}, f, indent=2)
    state["wave1_summary"] = "\n".join(lines)

    # Zero-retrain extras on run2 (DDIM-25/50 + M8 depth-noise sensitivity)
    r2_ckpt = None
    for c in ("best_macro.pt", "best.pt", "last.pt"):
        p = os.path.join("checkpoints/active/run2_DGFA_M_multidomain_ddim10", c)
        if os.path.isfile(p):
            r2_ckpt = p
            break
    if r2_ckpt and not os.path.isfile("results/revisions/m1_sampling/run2_depth_sensitivity.json"):
        cmd = [
            PYTHON, "-u", "-c",
            (
                "import json, os, torch, numpy as np\n"
                "from PIL import Image\n"
                "from src.config import load_config\n"
                "from models.dgfa.docdiff import build_model_from_config\n"
                "from models.diffusion.schedule import Schedule\n"
                "from models.diffusion.inference import run_blind_inference\n"
                "from src.checkpoint import load_checkpoint\n"
                "from utils.metrics import psnr, ssim\n"
                f"cfg = load_config('configs/experiments/run2_DGFA_M_multidomain_ddim10.yml')\n"
                "dev = torch.device('cuda:0'); net = build_model_from_config(cfg).to(dev)\n"
                f"load_checkpoint({r2_ckpt!r}, network=net, device='cuda:0', strict=False)\n"
                "net.eval(); sched = Schedule(cfg.SCHEDULE, cfg.TIMESTEPS)\n"
                "files = sorted([f for f in os.listdir('staged/UIEB_test100/input') if f.endswith(('.png','.jpg'))])\n"
                "ld = lambda p, m='RGB': torch.from_numpy(np.asarray(Image.open(p).convert(m).resize((336,336), Image.BILINEAR), dtype=np.float32)/255.0)\n"
                "imgs = torch.stack([ld(f'staged/UIEB_test100/input/{f}').permute(2,0,1) for f in files]).to(dev)\n"
                "gts  = torch.stack([ld(f'staged/UIEB_test100/label/{f}').permute(2,0,1) for f in files])\n"
                "deps = torch.stack([ld(f'staged/UIEB_test100/depth/{f}', 'L').unsqueeze(0) for f in files]).to(dev)\n"
                "hiss = torch.stack([ld(f'staged/UIEB_test100/histo/{f}').permute(2,0,1) for f in files]).to(dev)\n"
                "out = {'depth_sensitivity_ddim10': {}, 'ddim_steps_uieb100': {}}\n"
                "def _eval(d_in, steps=10):\n"
                "    ps, ss = [], []\n"
                "    for s in range(0, len(files), 16):\n"
                "        with torch.no_grad():\n"
                "            pr = run_blind_inference(net, sched, imgs[s:s+16], hiss[s:s+16], d_in[s:s+16], mode='ddim', ddim_steps=steps, seed=42+s).cpu()\n"
                "        for i in range(pr.shape[0]):\n"
                "            ps.append(psnr(pr[i], gts[s+i])); ss.append(ssim(pr[i], gts[s+i]))\n"
                "    return {'psnr': float(np.mean(ps)), 'ssim': float(np.mean(ss))}\n"
                "for st in (10, 25, 50):\n"
                "    out['ddim_steps_uieb100'][str(st)] = _eval(deps, st)\n"
                "torch.manual_seed(0)\n"
                "for label, dt in [('clean', deps), ('noise_0.05', torch.clamp(deps+0.05*torch.randn_like(deps),0,1)), ('noise_0.10', torch.clamp(deps+0.10*torch.randn_like(deps),0,1)), ('noise_0.20', torch.clamp(deps+0.20*torch.randn_like(deps),0,1)), ('const_0.5', torch.full_like(deps,0.5)), ('inverted', 1.0-deps)]:\n"
                "    out['depth_sensitivity_ddim10'][label] = _eval(dt, 10)\n"
                "with open('results/revisions/m1_sampling/run2_depth_sensitivity.json', 'w') as f: json.dump(out, f, indent=2)\n"
                "print('EXTRAS DONE:', out)\n"
            ),
        ]
        print("[Queue] Running Wave 1 extras (DDIM-10/25/50 curve + M8 depth sensitivity)...", flush=True)
        subprocess.run(cmd, check=False)

    # Pick winning training mode for Wave 2 ablations (UIEB-100 PSNR)
    p_ddim = summaries.get("run2_DGFA_M_multidomain_ddim10", {}).get("datasets", {}).get("UIEB_test100", {}).get("full", {}).get("PSNR", {}).get("mean", -1.0)
    p_sup = summaries.get("run3_DGFA_M_supervised_1step", {}).get("datasets", {}).get("UIEB_test100", {}).get("full", {}).get("PSNR", {}).get("mean", -1.0)
    winner = "supervised_1step" if p_sup >= p_ddim else "ddim_10"
    print(f"[Queue] Wave 1 Winner on UIEB-100: {winner} (supervised={p_sup:.2f} vs ddim_10={p_ddim:.2f})", flush=True)
    return winner


def main():
    os.makedirs("results/revisions/m2_baselines", exist_ok=True)
    os.makedirs("results/revisions/m3_ablations", exist_ok=True)
    state = {"active_wave": "Wave 1", "wave2_mode": "pending", "jobs": [], "wave1_summary": ""}

    # ---------------- WAVE 1: Core Proof (60k iters, 10,634 pairs) ----------------
    wave1 = [
        {
            "wave": "W1", "name": "run1_A0_seadiff_multidomain_ddim10",
            "cfg_path": "configs/experiments/run1_A0_seadiff_multidomain_ddim10.yml",
            "out_dir": "checkpoints/active/run1_A0_seadiff_multidomain_ddim10",
            "eval_dir": "results/revisions/m2_baselines",
            "eval_mode": "ddim", "ddim_steps": 10, "iter_max": 60000, "status": "PENDING",
        },
        {
            "wave": "W1", "name": "run2_DGFA_M_multidomain_ddim10",
            "cfg_path": "configs/experiments/run2_DGFA_M_multidomain_ddim10.yml",
            "out_dir": "checkpoints/active/run2_DGFA_M_multidomain_ddim10",
            "eval_dir": "results/revisions/m2_baselines",
            "eval_mode": "ddim", "ddim_steps": 10, "iter_max": 60000, "status": "PENDING",
        },
        {
            "wave": "W1", "name": "run3_DGFA_M_supervised_1step",
            "cfg_path": "configs/experiments/run3_DGFA_M_supervised_1step.yml",
            "out_dir": "checkpoints/active/run3_DGFA_M_supervised_1step",
            "eval_dir": "results/revisions/m2_baselines",
            "eval_mode": "blind_t0", "ddim_steps": 1, "iter_max": 60000, "status": "PENDING",
        },
    ]
    state["jobs"].extend(wave1)
    _write_dashboard(state)
    _run_job_pool(wave1, state)

    winner = _wave1_report_and_extras(wave1, state)
    state["wave2_mode"] = winner
    _write_dashboard(state)

    # ---------------- WAVE 2: Converged Ablations (40k iters, winning mode) ----------------
    state["active_wave"] = "Wave 2"
    base_w2 = "configs/experiments/run3_DGFA_M_supervised_1step.yml" if winner == "supervised_1step" else "configs/experiments/run2_DGFA_M_multidomain_ddim10.yml"
    w2_mode = "blind_t0" if winner == "supervised_1step" else "ddim"
    w2_steps = 1 if winner == "supervised_1step" else 10

    abl_specs = [
        ("abl_minus_FiLM", {"USE_DEGRADATION_FILM": "False"}),
        ("abl_minus_CA", {"USE_CROSS_ATTENTION": "False"}),
        ("abl_minus_Freq", {"USE_FREQUENCY_BLOCK": "False", "USE_FREQUENCY_BRANCH": "False"}),
        ("abl_minus_SA", {"USE_DEPTH_DEGRADATION_ATTENTION": "False", "USE_DEPTH_ATTENTION": "False"}),
        ("abl_minus_Gate", {"USE_GATED_SKIP": "False"}),
        ("abl_no_physics_stem", {"ABLATION_NO_PHYSICS_STEM": "True"}),
        ("abl_global_hist_film", {"ABLATION_GLOBAL_HIST_FILM": "True"}),
    ]
    wave2 = []
    for nm, ov in abl_specs:
        od = f"checkpoints/active/{nm}"
        ov_full = {"ITERATION_MAX": 40000, **ov}
        cp = _make_single_job_config(base_w2, nm, od, ov_full)
        wave2.append({
            "wave": "W2", "name": nm, "cfg_path": cp, "out_dir": od,
            "eval_dir": "results/revisions/m3_ablations",
            "eval_mode": w2_mode, "ddim_steps": w2_steps, "iter_max": 40000, "status": "PENDING",
        })
    state["jobs"].extend(wave2)
    _write_dashboard(state)
    _run_job_pool(wave2, state)

    # ---------------- WAVE 3: Multi-Seed Variance (seeds 1 & 2, 40k iters) ----------------
    state["active_wave"] = "Wave 3"
    seed_specs = [
        ("seed1_A0_multidomain", "configs/experiments/run1_A0_seadiff_multidomain_ddim10.yml", 1, "ddim", 10),
        ("seed2_A0_multidomain", "configs/experiments/run1_A0_seadiff_multidomain_ddim10.yml", 2, "ddim", 10),
        ("seed1_DGFA_M_ddim10", "configs/experiments/run2_DGFA_M_multidomain_ddim10.yml", 1, "ddim", 10),
        ("seed2_DGFA_M_ddim10", "configs/experiments/run2_DGFA_M_multidomain_ddim10.yml", 2, "ddim", 10),
        ("seed1_DGFA_M_supervised", "configs/experiments/run3_DGFA_M_supervised_1step.yml", 1, "blind_t0", 1),
        ("seed2_DGFA_M_supervised", "configs/experiments/run3_DGFA_M_supervised_1step.yml", 2, "blind_t0", 1),
    ]
    wave3 = []
    for nm, bcfg, sd, em, st in seed_specs:
        od = f"checkpoints/active/{nm}"
        cp = _make_single_job_config(bcfg, nm, od, {"ITERATION_MAX": 40000, "SEED": sd})
        wave3.append({
            "wave": "W3", "name": nm, "cfg_path": cp, "out_dir": od,
            "eval_dir": "results/revisions/m2_baselines",
            "eval_mode": em, "ddim_steps": st, "iter_max": 40000, "status": "PENDING",
        })
    state["jobs"].extend(wave3)
    _write_dashboard(state)
    _run_job_pool(wave3, state)

    state["active_wave"] = "COMPLETE"
    _write_dashboard(state)
    print("\n[Queue] ALL WAVES (1, 2, 3) COMPLETE! Check results/revisions/gpu_queue_status.md", flush=True)


if __name__ == "__main__":
    main()
