import csv
import json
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
    batch_sizes = [int(b) for b in cfg["batch_sizes"]]

    set_seed(seed)
    device = torch.device("cpu")

    out_dir = Path(cfg["runs_dir"]) / "step3_batch_scaling"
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
    rows: list[dict] = []

    for bs in batch_sizes:
        x = torch.randn(bs, 1, 28, 28, device=device)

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
        mean_batch_ms = float(np.mean(arr))
        p50_batch_ms = float(np.percentile(arr, 50))
        ms_per_sample = mean_batch_ms / bs
        throughput_sps = (bs * 1000.0) / mean_batch_ms

        row = {
            "batch_size": bs,
            "mean_batch_latency_ms": round(mean_batch_ms, 5),
            "p50_batch_latency_ms": round(p50_batch_ms, 5),
            "ms_per_sample": round(ms_per_sample, 5),
            "throughput_samples_per_sec": round(throughput_sps, 2),
        }
        rows.append(row)
        print(
            f"[BS={bs:3d}] Throughput: {throughput_sps:9.2f} samples/s | "
            f"Batch Mean: {mean_batch_ms:7.4f} ms | Per-Sample: {ms_per_sample:7.5f} ms"
        )

    best_row = max(rows, key=lambda r: r["throughput_samples_per_sec"])
    # Detect plateau: first batch size where relative throughput gain over previous is < 5%
    plateau_bs = rows[-1]["batch_size"]
    for i in range(1, len(rows)):
        prev_tp = rows[i - 1]["throughput_samples_per_sec"]
        curr_tp = rows[i]["throughput_samples_per_sec"]
        rel_gain = (curr_tp - prev_tp) / prev_tp if prev_tp > 0 else 0.0
        if rel_gain < 0.05:
            plateau_bs = rows[i]["batch_size"]
            break

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bs_vals = [r["batch_size"] for r in rows]
    tp_vals = [r["throughput_samples_per_sec"] for r in rows]
    ax.plot(bs_vals, tp_vals, marker="o", linewidth=2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(bs_vals)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_title("Throughput vs. Batch Size (FashionCNN on CPU)")
    ax.set_xlabel("Batch Size (log2 scale)")
    ax.set_ylabel("Throughput (samples/sec)")
    ax.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_dir / "throughput_vs_batch_size.png", dpi=180)
    plt.close(fig)

    payload = {
        "peak_throughput_batch_size": best_row["batch_size"],
        "peak_throughput_samples_per_sec": best_row["throughput_samples_per_sec"],
        "diminishing_returns_batch_size": plateau_bs,
        "results": rows,
    }
    (out_dir / "batch_scaling.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (out_dir / "batch_scaling.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"[SUMMARY] Peak throughput at BS={best_row['batch_size']} "
        f"({best_row['throughput_samples_per_sec']:.2f} samples/s) | "
        f"Diminishing returns around BS={plateau_bs}"
    )
    print(f"[SAVED] {out_dir / 'batch_scaling.csv'}, batch_scaling.json & throughput_vs_batch_size.png")


if __name__ == "__main__":
    main()