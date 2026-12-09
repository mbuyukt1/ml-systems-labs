import csv
import json
import time
import tracemalloc
from pathlib import Path
import torch
import torch.nn as nn
import yaml

from src.model import SpatialConvolutionalModel
from src.train import build_optimizer, evaluate, get_dataloaders, get_device, set_seed


def measure_peak_memory_mb(device: torch.device, py_peak_bytes: int) -> tuple[float, str]:
    if device.type == "cuda":
        peak_bytes = int(torch.cuda.max_memory_allocated(device))
        return round(peak_bytes / (1024 ** 2), 3), "CUDA_max_allocated_MB"
    return round(py_peak_bytes / (1024 ** 2), 3), "CPU_tracemalloc_peak_MB"


def run_batch_size_study(
    base_cfg: dict,
    batch_sizes: list[int],
    epochs: int = 5,
    out_dir: Path = Path("runs/step4_batch_size"),
):
    out_dir.mkdir(parents=True, exist_ok=True)
    base_cfg["data"]["num_workers"] = 0

    rows = []
    for bs in batch_sizes:
        cfg = json.loads(json.dumps(base_cfg))
        cfg["data"]["batch_size"] = bs
        cfg["training"]["epochs"] = epochs

        set_seed(cfg["seed"])
        device = get_device(cfg["training"]["device"])

        train_loader, val_loader = get_dataloaders(cfg)
        model = SpatialConvolutionalModel(num_classes=cfg["model"]["num_classes"]).to(device)
        optimizer = build_optimizer(model, cfg)
        criterion = nn.CrossEntropyLoss()

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        tracemalloc.start()

        total_train_samples = 0
        total_train_time_s = 0.0
        final_train_acc = 0.0
        final_val_acc = 0.0
        final_val_loss = 0.0

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss, correct, total = 0.0, 0, 0

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            for x, y in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                optimizer.zero_grad()
                out = model(x)
                loss = criterion(out, y)
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * x.size(0)
                correct += (out.argmax(dim=1) == y).sum().item()
                total += y.size(0)

            if device.type == "cuda":
                torch.cuda.synchronize()
            epoch_dt = time.perf_counter() - t0

            total_train_time_s += epoch_dt
            total_train_samples += total
            final_train_acc = correct / total
            final_val_loss, final_val_acc = evaluate(model, val_loader, criterion, device)

        _, py_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        peak_mem_mb, mem_metric_name = measure_peak_memory_mb(device, py_peak_bytes)
        throughput = total_train_samples / total_train_time_s if total_train_time_s > 0 else 0.0

        row = {
            "batch_size": bs,
            "epochs": epochs,
            "throughput_samples_per_s": round(throughput, 2),
            "peak_memory_mb": peak_mem_mb,
            "memory_metric": mem_metric_name,
            "final_train_acc": round(final_train_acc, 4),
            "final_val_acc": round(final_val_acc, 4),
            "final_val_loss": round(final_val_loss, 4),
            "total_train_time_s": round(total_train_time_s, 3),
        }
        rows.append(row)
        print(
            f"BS={bs:3d} | Throughput: {throughput:8.2f} samples/s | "
            f"Peak Mem: {peak_mem_mb:7.2f} MB | "
            f"Final Val Acc: {final_val_acc:.4f} (Train Acc: {final_train_acc:.4f})"
        )

    csv_path = out_dir / "batch_size_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = out_dir / "batch_size_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    print(f"\n[SAVED] {csv_path}, {json_path}")


if __name__ == "__main__":
    with open("configs/train.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    run_batch_size_study(config, [32, 64, 128, 256, 512], epochs=5)