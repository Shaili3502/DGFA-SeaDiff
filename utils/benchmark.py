"""Benchmark: params / FLOPs(MACs) / inference time / peak VRAM, SeaDiff vs DGFA.

Compares the *denoiser single-step* cost (the unit repeated by sampling) plus
the one-time PPEM+encoder overhead, so sampling-step scaling is transparent:
total ≈ D_precompute + steps * D_denoiser.

Usage:
    python utils/benchmark.py --hw 336 --steps 20
Needs torch; thop/fvcore optional for MACs (skipped with warning if absent).
"""

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def try_macs(m, args):
    try:
        from thop import profile

        macs, _ = profile(m, inputs=args, verbose=False)
        return macs
    except Exception as e:
        return f"n/a ({e})"


def bench_denoiser(den, x_cat, t, degr=None, depth=None, iters=20, device="cpu"):
    den.eval()
    with torch.no_grad():
        # warmup
        for _ in range(3):
            if degr is None:
                den(x_cat, t)
            else:
                den(x_cat, t, degr, depth)
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            if degr is None:
                den(x_cat, t)
            else:
                den(x_cat, t, degr, depth)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters
        peak = torch.cuda.max_memory_allocated() / 1e6 if device.startswith("cuda") else 0.0
    return dt * 1000, peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hw", type=int, default=336)
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    hw = args.hw
    print(f"device={device} hw={hw}")

    from models.baseline.docdiff import DocDiff
    from models.dgfa.docdiff import DGFA_DocDiff

    base = DocDiff(6, 3, 32, [1, 2, 3, 4], 1).to(device).eval()
    dgfa = DGFA_DocDiff(32, [1, 2, 3, 4], 1).to(device).eval()
    print(f"SeaDiff params: {count_params(base)/1e6:.3f}M "
          f"(denoiser {count_params(base.denoiser)/1e6:.3f}M)")
    print(f"DGFA params:    {count_params(dgfa)/1e6:.3f}M "
          f"(denoiser {count_params(dgfa.denoiser)/1e6:.3f}M, "
          f"encoder {count_params(dgfa.degr_encoder)/1e6:.3f}M)")

    x_cat = torch.randn(1, 12, hw, hw, device=device)
    t = torch.zeros(1, dtype=torch.long, device=device)
    print("SeaDiff MACs:", try_macs(base.denoiser, (x_cat, t)))
    with torch.no_grad():
        pr = dgfa.compute_priors(torch.rand(1, 3, hw, hw, device=device),
                                 torch.rand(1, 3, hw, hw, device=device),
                                 torch.rand(1, 1, hw, hw, device=device))
    print("DGFA MACs:", try_macs(dgfa.denoiser, (x_cat, t, pr["degr_list"], pr["depth01"])))

    ms0, peak0 = bench_denoiser(base.denoiser, x_cat, t, device=device, iters=args.iters)
    ms1, peak1 = bench_denoiser(dgfa.denoiser, x_cat, t, pr["degr_list"], pr["depth01"],
                                device=device, iters=args.iters)
    print(f"SeaDiff denoiser step: {ms0:.2f} ms  peak {peak0:.1f} MB")
    print(f"DGFA denoiser step:    {ms1:.2f} ms  peak {peak1:.1f} MB")
    print("NOTE: full-image sampling cost = precompute(J/T/D) + steps * step-cost; "
          "measure with --hw 336 and your SAMPLE_STEPS (1000/50/20/10).")


if __name__ == "__main__":
    main()
