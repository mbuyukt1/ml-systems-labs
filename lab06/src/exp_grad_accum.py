import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt
import yaml

from src.train import run_training


def run_step6_grad_accum(base_cfg: dict, epochs: int = 5, out_dir: Path = Path("runs/step6_grad_accum")):
    out_dir.mkdir(parents=True, exist_ok=True)
    base_cfg["data"]["num_workers"] = 0
    base_cfg["training"]["epochs"] = epochs
    base_cfg["training"]["optimizer"] = "adam"
    base_cfg["training"]["lr"] = 0.001
    base_cfg["training"]["scheduler"] = "none"

    # 1) Gerçek Batch 256 (accum=1)
    cfg_bs256 = json.loads(json.dumps(base_cfg))
    cfg_bs256["run_name"] = "step6_direct_bs256"
    cfg_bs256["data"]["batch_size"] = 256
    cfg_bs256["training"]["grad_accum_steps"] = 1

    print("\n--- Çalıştırılıyor: Direct Batch 256 (grad_accum_steps=1) ---")
    hist_256, _ = run_training(cfg_bs256)

    # 2) Emüle Batch 256 -> Batch 64 + grad_accum_steps=4
    cfg_accum = json.loads(json.dumps(base_cfg))
    cfg_accum["run_name"] = "step6_emulated_bs64_x4"
    cfg_accum["data"]["batch_size"] = 64
    cfg_accum["training"]["grad_accum_steps"] = 4

    print("\n--- Çalıştırılıyor: Emulated Batch 256 via BS=64 & grad_accum_steps=4 ---")
    hist_accum, _ = run_training(cfg_accum)

    comp_rows = []
    for h256, hacc in zip(hist_256, hist_accum):
        ep = h256["epoch"]
        diff_train_loss = abs(h256["train_loss"] - hacc["train_loss"])
        diff_val_loss = abs(h256["val_loss"] - hacc["val_loss"])
        diff_val_acc = abs(h256["val_acc"] - hacc["val_acc"])
        comp_rows.append({
            "epoch": ep,
            "direct256_train_loss": round(h256["train_loss"], 4),
            "accum64x4_train_loss": round(hacc["train_loss"], 4),
            "diff_train_loss": round(diff_train_loss, 4),
            "direct256_val_acc": round(h256["val_acc"], 4),
            "accum64x4_val_acc": round(hacc["val_acc"], 4),
            "diff_val_acc": round(diff_val_acc, 4),
            "diff_val_loss": round(diff_val_loss, 4),
        })
        print(
            f"Epoch {ep:02d} | "
            f"Direct256 Val Acc: {h256['val_acc']:.4f} vs Accum(64x4) Val Acc: {hacc['val_acc']:.4f} "
            f"(|ΔValAcc|={diff_val_acc:.4f}, |ΔTrainLoss|={diff_train_loss:.4f})"
        )

    csv_path = out_dir / "grad_accum_comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comp_rows)

    json_path = out_dir / "grad_accum_comparison.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "comparison": comp_rows,
                "direct_bs256": hist_256,
                "emulated_bs64_accum4": hist_accum,
            },
            f,
            indent=2,
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    epochs_x = [r["epoch"] for r in comp_rows]

    ax1.plot(epochs_x, [h["train_loss"] for h in hist_256], marker="o", label="Direct BS=256")
    ax1.plot(epochs_x, [h["train_loss"] for h in hist_accum], marker="s", linestyle="--", label="BS=64 + Accum=4")
    ax1.set_title("Train Loss: Direct BS=256 vs. BS=64 x 4")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train Loss")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.plot(epochs_x, [h["val_acc"] * 100.0 for h in hist_256], marker="o", label="Direct BS=256")
    ax2.plot(epochs_x, [h["val_acc"] * 100.0 for h in hist_accum], marker="s", linestyle="--", label="BS=64 + Accum=4")
    ax2.set_title("Validation Accuracy: Direct BS=256 vs. BS=64 x 4")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Val Accuracy (%)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    plot_path = out_dir / "grad_accum_comparison.png"
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\n[SAVED] {csv_path}, {json_path}, {plot_path}")


if __name__ == "__main__":
    with open("configs/train.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    run_step6_grad_accum(config, epochs=5)
    