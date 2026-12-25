import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt
import yaml

from src.train import run_training


def run_step5_experiments(base_cfg: dict, epochs: int = 10, out_dir: Path = Path("runs/step5_sched_optim")):
    out_dir.mkdir(parents=True, exist_ok=True)
    base_cfg["data"]["num_workers"] = 0
    base_cfg["training"]["epochs"] = epochs

    # Karşılaştırılacak senaryolar (hepsi eşit 10 epoch bütçesiyle)
    scenarios = [
        {"label": "Adam_None", "optimizer": "adam", "lr": 0.001, "momentum": 0.9, "scheduler": "none"},
        {"label": "Adam_StepLR", "optimizer": "adam", "lr": 0.001, "momentum": 0.9, "scheduler": "step"},
        {"label": "Adam_CosineAnnealingLR", "optimizer": "adam", "lr": 0.001, "momentum": 0.9, "scheduler": "cosine"},
        {"label": "Adam_ReduceLROnPlateau", "optimizer": "adam", "lr": 0.001, "momentum": 0.9, "scheduler": "plateau"},
        {"label": "SGD_Momentum_None", "optimizer": "sgd", "lr": 0.01, "momentum": 0.9, "scheduler": "none"},
        {"label": "SGD_Momentum_Cosine", "optimizer": "sgd", "lr": 0.01, "momentum": 0.9, "scheduler": "cosine"},
    ]

    summary_rows = []
    curves = {}

    for sc in scenarios:
        cfg = json.loads(json.dumps(base_cfg))
        cfg["run_name"] = f"step5_{sc['label']}"
        cfg["training"]["optimizer"] = sc["optimizer"]
        cfg["training"]["lr"] = sc["lr"]
        cfg["training"]["momentum"] = sc["momentum"]
        cfg["training"]["scheduler"] = sc["scheduler"]

        print(f"\n--- Çalıştırılıyor: {sc['label']} ({epochs} epochs) ---")
        history, _ = run_training(cfg)
        curves[sc["label"]] = history

        last = history[-1]
        best_val = max(h["val_acc"] for h in history)
        row = {
            "scenario": sc["label"],
            "optimizer": sc["optimizer"],
            "scheduler": sc["scheduler"],
            "lr": sc["lr"],
            "momentum": sc["momentum"] if sc["optimizer"] == "sgd" else 0.0,
            "epochs": epochs,
            "final_train_acc": round(last["train_acc"], 4),
            "final_val_acc": round(last["val_acc"], 4),
            "best_val_acc": round(best_val, 4),
            "final_val_loss": round(last["val_loss"], 4),
            "final_lr": round(last["lr"], 6),
        }
        summary_rows.append(row)
        print(
            f"[RESULT] {sc['label']:<24} | Final Val Acc: {last['val_acc']:.4f} | "
            f"Best Val Acc: {best_val:.4f} | Final Val Loss: {last['val_loss']:.4f}"
        )

    csv_path = out_dir / "sched_optim_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    json_path = out_dir / "sched_optim_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary_rows, "curves": curves}, f, indent=2)

    # Grafik: Sol panel Scheduler'lar (Adam), Sağ panel SGD+Momentum vs Adam
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    sched_labels = ["Adam_None", "Adam_StepLR", "Adam_CosineAnnealingLR", "Adam_ReduceLROnPlateau"]
    for lbl in sched_labels:
        hist = curves[lbl]
        ax1.plot(
            [h["epoch"] for h in hist],
            [h["val_acc"] * 100.0 for h in hist],
            marker="o",
            label=lbl,
        )
    ax1.set_title("LR Schedulers under Adam (10 Epochs)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation Accuracy (%)")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    opt_labels = ["Adam_None", "SGD_Momentum_None", "SGD_Momentum_Cosine"]
    for lbl in opt_labels:
        hist = curves[lbl]
        ax2.plot(
            [h["epoch"] for h in hist],
            [h["val_acc"] * 100.0 for h in hist],
            marker="s",
            label=lbl,
        )
    ax2.set_title("Adam vs. SGD+Momentum (10 Epochs)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Accuracy (%)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    plot_path = out_dir / "scheduler_and_optimizer_comparison.png"
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\n[SAVED] {csv_path}, {json_path}, {plot_path}")


if __name__ == "__main__":
    with open("configs/train.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    run_step5_experiments(config, epochs=10)