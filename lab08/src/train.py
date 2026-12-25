import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_dataloaders(
    data_dir: str,
    batch_size: int,
    val_batch_size: int = 256,
    num_workers: int = 0,
    seed: int = 73681,
) -> tuple[DataLoader, DataLoader, DataLoader]:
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
    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(full_train, [train_size, val_size], generator=generator)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, test_loader


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def measure_latency_ms_per_sample(
    model: nn.Module,
    device: torch.device,
    batch_size: int = 1,
    warmup_runs: int = 20,
    timed_runs: int = 200,
) -> dict[str, float]:
    model.eval()
    dummy = torch.randn(batch_size, 1, 28, 28, device=device)

    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(timed_runs):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

    total_samples = timed_runs * batch_size
    ms_per_batch = (elapsed / timed_runs) * 1000.0
    ms_per_sample = (elapsed / total_samples) * 1000.0
    throughput = total_samples / elapsed
    return {
        "batch_size": batch_size,
        "ms_per_batch": round(ms_per_batch, 4),
        "ms_per_sample": round(ms_per_sample, 5),
        "samples_per_sec": round(throughput, 2),
    }


def get_file_size_mb(path: str | Path) -> float:
    size_bytes = os.path.getsize(path)
    return round(size_bytes / (1024 * 1024), 4)