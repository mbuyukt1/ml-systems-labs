import os
import json
import time
import platform
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def get_synthetic_mnist_tensors(n_train: int = 6000, n_test: int = 1000, seed: int = 42):
    """
    Generates deterministic 28x28 grayscale digit-like patterns (0-9) if offline,
    or can be replaced with torchvision.datasets.MNIST when internet/cache is available.
    """
    rng = np.random.default_rng(seed)

    def make_split(n_samples: int):
        images = np.zeros((n_samples, 1, 28, 28), dtype=np.float32)
        labels = np.arange(n_samples, dtype=np.int64) % 10
        for idx in range(n_samples):
            digit = labels[idx]
            # Structured spatial signature per digit class + controlled noise
            row_band = (digit * 2) % 22 + 2
            col_band = (digit * 3) % 22 + 2
            images[idx, 0, row_band:row_band + 4, col_band:col_band + 4] += 0.75
            images[idx, 0, 10:18, 12:16] += 0.25 * ((digit % 3) + 1)
            noise = rng.normal(0.0, 0.08, size=(28, 28)).astype(np.float32)
            images[idx, 0] = np.clip(images[idx, 0] + noise, 0.0, 1.0)
        return torch.from_numpy(images), torch.from_numpy(labels)

    x_train_raw, y_train_raw = make_split(n_train)
    x_test_raw, y_test_raw = make_split(n_test)

    # Split training set into train and validation using fixed generator
    val_size = int(0.1 * n_train)
    train_size = n_train - val_size
    full_train = TensorDataset(x_train_raw, y_train_raw)
    train_subset, val_subset = random_split(
        full_train,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed),
    )

    # Compute normalization mean and std strictly from training split (no leakage)
    train_indices = train_subset.indices
    train_pixels = x_train_raw[train_indices]
    mean = float(train_pixels.mean().item())
    std = float(train_pixels.std().item()) + 1e-6

    def normalize_dataset(subset):
        xs = torch.stack([(x - mean) / std for x, _ in subset])
        ys = torch.tensor([y for _, y in subset], dtype=torch.long)
        return TensorDataset(xs, ys)

    train_ds = normalize_dataset(train_subset)
    val_ds = normalize_dataset(val_subset)

    x_test_norm = (x_test_raw - mean) / std
    test_ds = TensorDataset(x_test_norm, y_test_raw)

    stats = {"mean": mean, "std": std, "train_samples": len(train_ds), "val_samples": len(val_ds), "test_samples": len(test_ds)}
    return train_ds, val_ds, test_ds, stats


class CompactDigitCNN(nn.Module):
    """Compact 2-layer convolutional neural network for 28x28 grayscale digits."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 12, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(12, 24, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(24 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))  # 28x28 -> 14x14
        x = self.pool(F.relu(self.conv2(x)))  # 14x14 -> 7x7
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def evaluate_model(model: nn.Module, loader: DataLoader, num_classes: int = 10):
    model.eval()
    correct = 0
    total = 0
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    with torch.no_grad():
        for inputs, targets in loader:
            outputs = model(inputs)
            preds = outputs.argmax(dim=1)
            correct += int((preds == targets).sum().item())
            total += int(targets.size(0))
            for t, p in zip(targets.numpy(), preds.numpy()):
                confusion[t, p] += 1

    per_class_recall = {}
    for c in range(num_classes):
        tp = confusion[c, c]
        fn = confusion[c, :].sum() - tp
        per_class_recall[str(c)] = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    accuracy = float(correct / total) if total > 0 else 0.0
    return {
        "accuracy": accuracy,
        "per_class_recall": per_class_recall,
        "confusion_matrix": confusion.tolist(),
    }


def benchmark_single_sample_latency(model: nn.Module, sample_shape=(1, 1, 28, 28), warmup: int = 30, runs: int = 200):
    model.eval()
    sample = torch.randn(*sample_shape, dtype=torch.float32)

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(sample)

        latencies_ms = []
        for _ in range(runs):
            start = time.perf_counter()
            _ = model(sample)
            end = time.perf_counter()
            latencies_ms.append((end - start) * 1000.0)

    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "samples_measured": int(runs),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(np.mean(arr)),
    }


def main():
    set_seed(42)
    torch.set_num_threads(min(4, os.cpu_count() or 1))

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts")
    os.makedirs(out_dir, exist_ok=True)

    train_ds, val_ds, test_ds, norm_stats = get_synthetic_mnist_tensors(seed=42)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

    model = CompactDigitCNN(num_classes=10)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    epochs = 6
    for _ in range(epochs):
        model.train()
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

    fp32_path = os.path.join(out_dir, "cnn_fp32.pt")
    torch.save(model.state_dict(), fp32_path)
    fp32_size_bytes = os.path.getsize(fp32_path)

    fp32_metrics = evaluate_model(model, test_loader)
    fp32_latency = benchmark_single_sample_latency(model)

    # Dynamic INT8 quantization on Linear layers (portable across CPU backends)
    quantized_model = torch.quantization.quantize_dynamic(
        model,
        {nn.Linear},
        dtype=torch.qint8,
    )
    int8_path = os.path.join(out_dir, "cnn_int8_dynamic.pt")
    torch.save(quantized_model.state_dict(), int8_path)
    int8_size_bytes = os.path.getsize(int8_path)

    int8_metrics = evaluate_model(quantized_model, test_loader)
    int8_latency = benchmark_single_sample_latency(quantized_model)

    acc_diff = float(int8_metrics["accuracy"] - fp32_metrics["accuracy"])
    size_limit_bytes = 5 * 1024 * 1024
    latency_limit_ms = 50.0

    report = {
        "student": {"name": "Miray Büyüktepe", "id": "73681", "course": "Machine Learning / AI Systems (Lab 06)"},
        "environment": {
            "os": platform.system(),
            "os_release": platform.release(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
        },
        "normalization_stats": norm_stats,
        "fp32_baseline": {
            "file_size_bytes": fp32_size_bytes,
            "file_size_mb": round(fp32_size_bytes / (1024 * 1024), 4),
            "metrics": fp32_metrics,
            "latency_ms": fp32_latency,
        },
        "int8_quantized": {
            "file_size_bytes": int8_size_bytes,
            "file_size_mb": round(int8_size_bytes / (1024 * 1024), 4),
            "metrics": int8_metrics,
            "latency_ms": int8_latency,
        },
        "comparison": {
            "accuracy_diff_int8_minus_fp32": acc_diff,
            "size_reduction_bytes": int(fp32_size_bytes - int8_size_bytes),
            "meets_size_constraint_le_5mb": bool(int8_size_bytes <= size_limit_bytes),
            "meets_latency_p50_le_50ms": bool(int8_latency["p50_ms"] <= latency_limit_ms),
            "meets_latency_p95_le_50ms": bool(int8_latency["p95_ms"] <= latency_limit_ms),
        },
    }

    report_path = os.path.join(out_dir, "metrics_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report["comparison"], indent=2))


if __name__ == "__main__":
    main()
