import json

with open("diagnostics/stage8_ablation/ablation_summary.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print("MODEL LOSS AND METRIC TRAJECTORIES:")
for m in data["models"]:
    code = m["code"]
    name = m["name"]
    print(f"\n### {code}: {name}")
    print("Training Losses:")
    step_losses = {int(t["iteration"]): float(t["total_loss"]) for t in m["train_trajectory"]}
    for step in [1, 5, 10, 15, 20]:
        print(f"  - Step {step:02d}: Loss = {step_losses.get(step, 0.0):.4f}")
    print("Validation Progression:")
    for v in m["val_trajectory"]:
        print(f"  - Step {int(v['iteration']):02d}: PSNR={float(v['psnr']):.4f} dB | SSIM={float(v['ssim']):.4f} | MSE*100={float(v['mse100']):.4f} | UCIQE={float(v['uciqe']):.4f} | UIQM={float(v['uiqm']):.4f}")
