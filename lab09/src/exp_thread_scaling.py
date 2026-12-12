import csv
import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.exp_latency_percentiles import get_loaders, quick_train_model, set_seed
from src.model import FashionCNN


def main() -> None:
    cfg = yaml.safe_load(Path("configs/bench.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    warmup_runs = int(cfg["warmup_runs"])
    repetitions = int(cfg["repetitions"])

    set_seed(seed)
    device = torch.device("cpu")

    out_dir = Path(cfg["runs_dir"]) / "step4_thread_scaling"
    ckpt_dir = Path(cfg["checkpoints_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, _, _ = get_loaders(cfg["data_dir"], seed=seed)
    model = FashionCNN(num_classes=10).to(device)
    ckpt_path = ckpt_dir / "fashion_cnn_fp32.pt"
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
    else:
        quick_train_model(model, train_loader, epochs=3)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": model.state_dict()}, ckpt_path)

    model.eval()
    max_threads = os.cpu_count() or 1
    raw_counts = [1, 2, 4, 8, max_threads]
    thread_counts: list[int] = []
    for t in raw_counts:
        clamped = max(1, min(int(t), max_threads))
        if clamped not in thread_counts:
            thread_counts.append(clamped)

    x = torch.randn(1, 1, 28, 28, device=device)
    measured: list[dict] = []

    for t_count in thread_counts:
        torch.set_num_threads(t_count)

        with torch.inference_mode():
            for _ in range(warmup_runs):
                _ = model(x)

        latencies_ms: list[float] = []
        with torch.inference_mode():
            for _ in range(repetitions):
                t0 = time.perf_counter()
                _ = model(x)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.array(latencies_ms, dtype=np.float64)
        mean_ms = float(np.mean(arr))
        p50_ms = float(np.percentile(arr, 50))
        throughput_sps = float(1000.0 / mean_ms)

        measured.append({
            "threads": t_count,
            "is_max": t_count == max_threads,
            "mean_latency_ms": mean_ms,
            "p50_latency_ms": p50_ms,
            "throughput_samples_per_sec": throughput_sps,
        })

    t1_lat = measured[0]["mean_latency_ms"]
    rows: list[dict] = []
    for item in measured:
        t_val = item["threads"]
        actual_speedup = t1_lat / item["mean_latency_ms"] if item["mean_latency_ms"] > 0 else 1.0
        ideal_speedup = float(t_val)
        efficiency = (actual_speedup / ideal_speedup) * 100.0 if ideal_speedup > 0 else 0.0

        row = {
            "threads": t_val,
            "label": f"{t_val} (max)" if item["is_max"] else str(t_val),
            "mean_latency_ms": round(item["mean_latency_ms"], 5),
            "p50_latency_ms": round(item["p50_latency_ms"], 5),
            "throughput_samples_per_sec": round(item["throughput_samples_per_sec"], 2),
            "actual_speedup": round(actual_speedup, 4),
            "ideal_linear_speedup": round(ideal_speedup, 4),
            "parallel_efficiency_pct": round(efficiency, 2),
        }
        rows.append(row)
        print(
            f"[Threads={row['label']:8s}] Mean: {row['mean_latency_ms']:7.5f} ms | "
            f"Speedup: {row['actual_speedup']:6.3f}x | Ideal: {row['ideal_linear_speedup']:6.1f}x | "
            f"Eff: {row['parallel_efficiency_pct']:6.1f}%"
        )

    fig, ax = plt.subplots(figsize=(8, 4.8))
    x_pos = np.arange(len(rows))
    x_labels = [r["label"] for r in rows]
    act_vals = [r["actual_speedup"] for r in rows]
    ideal_vals = [r["ideal_linear_speedup"] for r in rows]

    ax.plot(x_pos, ideal_vals, marker="s", linestyle="--", linewidth=2, label="Ideal Linear Speedup")
    ax.plot(x_pos, act_vals, marker="o", linewidth=2, label="Measured Speedup (BS=1)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_title("CPU Thread Scaling: Measured vs. Ideal Linear Speedup")
    ax.set_xlabel("CPU Thread Count")
    ax.set_ylabel("Speedup over 1 Thread (x)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_dir / "thread_speedup_vs_ideal.png", dpi=180)
    plt.close(fig)

    payload = {
        "max_cpu_threads_detected": max_threads,
        "baseline_1_thread_mean_ms": round(t1_lat, 5),
        "results": rows,
    }
    (out_dir / "thread_scaling.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (out_dir / "thread_scaling.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"[SAVED] {out_dir / 'thread_scaling.csv'}, thread_scaling.json & thread_speedup_vs_ideal.png")


if __name__ == "__main__":
    main()