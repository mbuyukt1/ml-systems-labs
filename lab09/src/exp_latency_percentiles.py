import csv
import json
import platform
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from src.model import FashionCNN


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_loaders(data_dir: str, seed: int, batch_size: int = 128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    full_train = datasets.FashionMNIST(
        root=data_dir, train=True, download=True, transform=transform
    )
    test_ds = datasets.FashionMNIST(
        root=data_dir, train=False, download=True, transform=transform
    )
    val_size = 5000
    train_size = len(full_train) - val_size
    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(full_train, [train_size, val_size], generator=gen)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader


def quick_train_model(model: nn.Module, train_loader: DataLoader, epochs: int = 3) -> None:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for _ in range(epochs):
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
    model.eval()


def main() -> None:
    cfg = yaml.safe_load(Path("configs/bench.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    warmup_runs = int(cfg["warmup_runs"])
    repetitions = int(cfg["repetitions"])

    set_seed(seed)
    device = torch.device("cpu")

    out_dir = Path(cfg["runs_dir"]) / "step1_2_latency"
    ckpt_dir = Path(cfg["checkpoints_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_loader, _, test_loader = get_loaders(cfg["data_dir"], seed=seed)

    model = FashionCNN(num_classes=10).to(device)
    ckpt_path = ckpt_dir / "fashion_cnn_fp32.pt"
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
    else:
        quick_train_model(model, train_loader, epochs=3)
        torch.save({"model_state_dict": model.state_dict()}, ckpt_path)

    model.eval()
    sample_x = torch.randn(1, 1, 28, 28, device=device)

    # Capture raw first-ever call (cold-start indicator) + warmup + timed repetitions
    t0 = time.perf_counter()
    with torch.inference_mode():
        _ = model(sample_x)
    first_call_ms = (time.perf_counter() - t0) * 1000.0

    warmup_latencies_ms: list[float] = []
    with torch.inference_mode():
        for _ in range(warmup_runs):
            s = time.perf_counter()
            _ = model(sample_x)
            warmup_latencies_ms.append((time.perf_counter() - s) * 1000.0)

    rep_latencies_ms: list[float] = []
    with torch.inference_mode():
        for _ in range(repetitions):
            s = time.perf_counter()
            _ = model(sample_x)
            rep_latencies_ms.append((time.perf_counter() - s) * 1000.0)

    arr = np.array(rep_latencies_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    mean_ms = float(np.mean(arr))
    std_ms = float(np.std(arr))
    throughput_sps = float(1000.0 / mean_ms)

    # Test accuracy check
    correct = 0
    total = 0
    with torch.inference_mode():
        for x, y in test_loader:
            preds = model(x).argmax(dim=1)
            correct += int((preds == y).sum().item())
            total += int(y.size(0))
    test_acc = round(correct / total, 6)

    protocol_doc = {
        "workload": "Single-sample inference (batch_size=1) on Fashion-MNIST (28x28 grayscale) using FashionCNN",
        "metrics": ["latency_percentiles_ms (p50, p95, p99)", "throughput_samples_per_sec"],
        "seed": seed,
        "warmup_runs": warmup_runs,
        "repetitions": repetitions,
        "controlled_conditions": {
            "power": "Laptop plugged in to AC power",
            "background_apps": "Unnecessary background applications closed",
            "inference_mode": "model.eval() with torch.inference_mode() on CPU",
        },
        "environment": {
            "os": platform.platform(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
        },
    }

    summary = {
        "protocol": protocol_doc,
        "test_accuracy": test_acc,
        "cold_start_first_call_ms": round(first_call_ms, 5),
        "warmup_mean_ms": round(float(np.mean(warmup_latencies_ms)), 5),
        "latency_ms": {
            "p50": round(p50, 5),
            "p95": round(p95, 5),
            "p99": round(p99, 5),
            "mean": round(mean_ms, 5),
            "std": round(std_ms, 5),
            "min": round(float(np.min(arr)), 5),
            "max": round(float(np.max(arr)), 5),
        },
        "throughput_samples_per_sec": round(throughput_sps, 2),
        "warmup_latencies_ms": [round(v, 5) for v in warmup_latencies_ms],
        "repetition_latencies_ms": [round(v, 5) for v in rep_latencies_ms],
    }

    (out_dir / "latency_percentiles.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    with (out_dir / "latency_repetitions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rep_index", "latency_ms"])
        for idx, val in enumerate(rep_latencies_ms, start=1):
            writer.writerow([idx, f"{val:.5f}"])

    # Plot histogram
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(arr, bins=20, edgecolor="black", alpha=0.8)
    ax.axvline(p50, linestyle="--", linewidth=1.5, label=f"p50: {p50:.3f} ms")
    ax.axvline(p95, linestyle="-.", linewidth=1.5, label=f"p95: {p95:.3f} ms")
    ax.axvline(p99, linestyle=":", linewidth=1.8, label=f"p99: {p99:.3f} ms")
    ax.set_title("Single-Sample Inference Latency Distribution (100 Reps, FashionCNN)")
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_dir / "latency_histogram.png", dpi=180)
    plt.close(fig)

    print(
        f"[LATENCY] p50={p50:.5f} ms | p95={p95:.5f} ms | p99={p99:.5f} ms | "
        f"Mean={mean_ms:.5f} ms | Throughput={throughput_sps:.2f} samples/s"
    )
    print(
        f"[COLD-START] First call={first_call_ms:.5f} ms | "
        f"Warmup mean={np.mean(warmup_latencies_ms):.5f} ms"
    )
    print(f"[SAVED] {out_dir / 'latency_percentiles.json'}, latency_repetitions.csv & latency_histogram.png")


if __name__ == "__main__":
    main()