import json
from pathlib import Path
import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile, record_function
import yaml

from src.train import build_optimizer, get_dataloaders, get_device, set_seed
from src.model import SpatialConvolutionalModel


def profile_one_epoch(cfg: dict, out_dir: Path = Path("runs/step2_profiler")):
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])
    device = get_device(cfg["training"]["device"])

    train_loader, _ = get_dataloaders(cfg)
    model = SpatialConvolutionalModel(num_classes=cfg["model"]["num_classes"]).to(device)
    optimizer = build_optimizer(model, cfg)
    criterion = nn.CrossEntropyLoss()

    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)

    totals_us = {
        "data_loading": 0.0,
        "forward_pass": 0.0,
        "backward_pass": 0.0,
        "optimizer_step": 0.0,
    }

    model.train()
    with profile(activities=activities, record_shapes=False, profile_memory=True) as prof:
        data_iter = iter(train_loader)
        while True:
            try:
                with record_function("data_loading"):
                    x, y = next(data_iter)
            except StopIteration:
                break

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with record_function("forward_pass"):
                out = model(x)
                loss = criterion(out, y)

            optimizer.zero_grad()

            with record_function("backward_pass"):
                loss.backward()

            with record_function("optimizer_step"):
                optimizer.step()

    for evt in prof.key_averages():
        if evt.key in totals_us:
            # CPU + varsa CUDA zamanını (mikrosaniye) topla
            cpu_us = getattr(evt, "self_cpu_time_total", 0.0)
            cuda_us = getattr(evt, "self_cuda_time_total", 0.0) if hasattr(evt, "self_cuda_time_total") else 0.0
            totals_us[evt.key] = float(cpu_us + cuda_us)

    total_tracked_us = sum(totals_us.values())
    shares = {
        stage: (val / total_tracked_us * 100.0) if total_tracked_us > 0 else 0.0
        for stage, val in totals_us.items()
    }

    print("\n=== Adım 2: 1 Epoch Profiler Özeti (Data Loading / Forward / Backward / Optimizer) ===")
    for stage in ["data_loading", "forward_pass", "backward_pass", "optimizer_step"]:
        ms = totals_us[stage] / 1000.0
        pct = shares[stage]
        print(f"  {stage:<16}: {ms:8.2f} ms  ({pct:6.2f}%)")

    print("\n--- Top 10 PyTorch Operatörleri (Self Time) ---")
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=10))

    summary = {
        "device": str(device),
        "batch_size": cfg["data"]["batch_size"],
        "num_workers": cfg["data"]["num_workers"],
        "durations_ms": {k: round(v / 1000.0, 3) for k, v in totals_us.items()},
        "share_percent": {k: round(v, 2) for k, v in shares.items()},
    }
    summary_path = out_dir / "profiler_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[SAVED] {summary_path}")


if __name__ == "__main__":
    with open("configs/train.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    profile_one_epoch(config)