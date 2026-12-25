import csv
import json
import time
from pathlib import Path
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import yaml

from src.model import SpatialConvolutionalModel
from src.train import build_optimizer, get_dataloaders, get_device, set_seed


def benchmark_workers(base_cfg: dict, workers_list: list[int], out_dir: Path = Path("runs/step3_workers")):
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for nw in workers_list:
        cfg = json.loads(json.dumps(base_cfg))
        cfg["data"]["num_workers"] = nw
        set_seed(cfg["seed"])
        device = get_device(cfg["training"]["device"])

        train_loader, _ = get_dataloaders(cfg)
        model = SpatialConvolutionalModel(num_classes=cfg["model"]["num_classes"]).to(device)
        optimizer = build_optimizer(model, cfg)
        criterion = nn.CrossEntropyLoss()

       
        model.train()
        warmup_x, warmup_y = next(iter(train_loader))
        warmup_x = warmup_x.to(device, non_blocking=True)
        warmup_y = warmup_y.to(device, non_blocking=True)
        optimizer.zero_grad()
        loss_w = criterion(model(warmup_x), warmup_y)
        loss_w.backward()
        optimizer.step()

        # 1 tam epoch ölçümü
        t0 = time.perf_counter()
        total_samples = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_samples += y.size(0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t0
        throughput = total_samples / elapsed_s if elapsed_s > 0 else 0.0

        row = {
            "num_workers": nw,
            "epoch_time_s": round(elapsed_s, 4),
            "throughput_samples_per_s": round(throughput, 2),
            "samples": total_samples,
        }
        results.append(row)
        print(
            f"num_workers={nw:2d} | Epoch Time: {elapsed_s:6.3f} s | "
            f"Throughput: {throughput:8.2f} samples/s"
        )

    best_row = max(results, key=lambda r: r["throughput_samples_per_s"])
    print(
        f"\n[BOTTLENECK / BEST] En yüksek throughput: num_workers={best_row['num_workers']} "
        f"({best_row['throughput_samples_per_s']} samples/s, {best_row['epoch_time_s']} s)."
    )

    csv_path = out_dir / "num_workers_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    json_path = out_dir / "num_workers_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"results": results, "best": best_row}, f, indent=2)

    # Grafik çizimi
    xs = [r["num_workers"] for r in results]
    throughputs = [r["throughput_samples_per_s"] for r in results]
    times = [r["epoch_time_s"] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.plot(xs, throughputs, marker="o", linewidth=2)
    ax1.set_title("Throughput vs. num_workers")
    ax1.set_xlabel("num_workers")
    ax1.set_ylabel("Throughput (samples/s)")
    ax1.set_xticks(xs)
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.plot(xs, times, marker="s", color="tab:orange", linewidth=2)
    ax2.set_title("1-Epoch Time vs. num_workers")
    ax2.set_xlabel("num_workers")
    ax2.set_ylabel("Epoch Time (s)")
    ax2.set_xticks(xs)
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plot_path = out_dir / "num_workers_sweep.png"
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"[SAVED] {csv_path}, {json_path}, {plot_path}")


if __name__ == "__main__":
    with open("configs/train.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    benchmark_workers(config, [0, 1, 2, 4, 8])