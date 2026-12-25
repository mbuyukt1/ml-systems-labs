import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt
import yaml

from src.train import run_training


def run_step7_resume(base_cfg: dict, total_epochs: int = 6, stop_epoch: int = 3, out_dir: Path = Path("runs/step7_resume")):
    out_dir.mkdir(parents=True, exist_ok=True)
    base_cfg["data"]["num_workers"] = 0
    base_cfg["training"]["epochs"] = total_epochs
    base_cfg["training"]["optimizer"] = "adam"
    base_cfg["training"]["lr"] = 0.001
    base_cfg["training"]["scheduler"] = "none"

    # 1) Epoch 3'te durdurulan eğitim
    cfg_part1 = json.loads(json.dumps(base_cfg))
    cfg_part1["run_name"] = "step7_part1_stop_ep3"
    cfg_part1["training"]["stop_after_epoch"] = stop_epoch
    cfg_part1["training"]["resume_from"] = None

    print(f"\n--- 1. Aşama: Epoch {stop_epoch}'te durdurularak çalıştırılıyor ---")
    hist_part1, _ = run_training(cfg_part1)

    ckpt_ep3 = Path(cfg_part1["checkpoint"]["dir"]) / cfg_part1["run_name"] / f"epoch_{stop_epoch}.pt"
    if not ckpt_ep3.exists():
        raise FileNotFoundError(f"Beklenen checkpoint bulunamadı: {ckpt_ep3}")

    # 2) Checkpoint'ten devam eden eğitim (Epoch 4 -> total_epochs)
    cfg_part2 = json.loads(json.dumps(base_cfg))
    cfg_part2["run_name"] = "step7_part2_resumed_from_ep3"
    cfg_part2["training"]["stop_after_epoch"] = None
    cfg_part2["training"]["resume_from"] = str(ckpt_ep3)

    print(f"\n--- 2. Aşama: {ckpt_ep3} üzerinden devam ettiriliyor ---")
    hist_part2, _ = run_training(cfg_part2)

    combined = hist_part1 + hist_part2

    print("\n=== Adım 7: Birleştirilmiş Eğitim Eğrisi (Kesinti + Devam) ===")
    for r in combined:
        phase = "BEFORE_STOP" if r["epoch"] <= stop_epoch else "RESUMED"
        print(
            f"Epoch {r['epoch']:02d} [{phase:<11}] | "
            f"Train Loss: {r['train_loss']:.4f}, Acc: {r['train_acc']:.4f} | "
            f"Val Loss: {r['val_loss']:.4f}, Acc: {r['val_acc']:.4f}"
        )

    csv_path = out_dir / "resume_curve.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(combined[0].keys()))
        writer.writeheader()
        writer.writerows(combined)

    json_path = out_dir / "resume_curve.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "stop_epoch": stop_epoch,
                "checkpoint_used": str(ckpt_ep3),
                "part1": hist_part1,
                "part2": hist_part2,
                "combined": combined,
            },
            f,
            indent=2,
        )

    # Süreklilik grafiği
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ep_all = [r["epoch"] for r in combined]
    ep_1 = [r["epoch"] for r in hist_part1]
    ep_2 = [r["epoch"] for r in hist_part2]

    ax1.plot(ep_1, [r["train_loss"] for r in hist_part1], marker="o", label="Before Stop (Ep 1-3)")
    ax1.plot(ep_2, [r["train_loss"] for r in hist_part2], marker="s", linestyle="--", label="Resumed (Ep 4-6)")
    ax1.axvline(stop_epoch, color="red", linestyle=":", label=f"Interrupt @ Ep {stop_epoch}")
    ax1.set_title("Train Loss Continuity Across Checkpoint Resume")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train Loss")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    ax2.plot(ep_1, [r["val_acc"] * 100.0 for r in hist_part1], marker="o", label="Before Stop (Ep 1-3)")
    ax2.plot(ep_2, [r["val_acc"] * 100.0 for r in hist_part2], marker="s", linestyle="--", label="Resumed (Ep 4-6)")
    ax2.axvline(stop_epoch, color="red", linestyle=":", label=f"Interrupt @ Ep {stop_epoch}")
    ax2.set_title("Validation Accuracy Continuity Across Checkpoint Resume")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Val Accuracy (%)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    plot_path = out_dir / "resume_continuity.png"
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\n[SAVED] {csv_path}, {json_path}, {plot_path}")


if __name__ == "__main__":
    with open("configs/train.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    run_step7_resume(config, total_epochs=6, stop_epoch=3)