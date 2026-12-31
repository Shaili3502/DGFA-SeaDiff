import json

with open("diagnostics/stage8_ablation/ablation_summary.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print("=== DETAILED ABLATION TRAJECTORIES ===")
for m in data["models"]:
    print(f"{m['code']} ({m['name']}): Params={m['parameters']:,} | InitLoss={m['initial_loss']:.4f} -> FinalLoss={m['final_loss']:.4f} (Delta={m['loss_delta_pct']:+.2f}%) | Time={m['runtime_sec']:.2f}s")
    for v in m["val_trajectory"]:
        print(f"    Step {v['iteration']:>2}: PSNR={float(v['psnr']):.2f}dB | SSIM={float(v['ssim']):.4f} | MSE*100={float(v['mse100']):.3f} | UCIQE={float(v['uciqe']):.2f} | UIQM={float(v['uiqm']):.2f}")
    print("    Active Group Norms:")
    for k, v in m["group_norms"].items():
        if v > 0:
            print(f"      - {k:<28}: {v:.6f}")
        else:
            print(f"      - {k:<28}: 0.000000 (INACTIVE/OFF)")
    print("-" * 80)
