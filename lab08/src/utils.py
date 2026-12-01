import os
import time
import platform
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

SEED = 42

def set_seed(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_quantization_backend() -> str:
    """
    Automatically selects the appropriate PyTorch quantization backend:
    - 'fbgemm' for x86_64 / Intel / AMD CPUs
    - 'qnnpack' for ARM / Apple Silicon CPUs
    """
    arch = platform.machine().lower()
    supported = torch.backends.quantized.supported_engines
    if ("arm" in arch or "aarch64" in arch) and "qnnpack" in supported:
        backend = "qnnpack"
    elif "fbgemm" in supported:
        backend = "fbgemm"
    elif "qnnpack" in supported:
        backend = "qnnpack"
    else:
        backend = supported[0] if supported else "none"
    torch.backends.quantized.engine = backend
    return backend

def get_environment_info() -> dict:
    return {
        "os": f"{platform.system()} {platform.release()}",
        "machine_arch": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "quantized_backend": torch.backends.quantized.engine,
        "cpu_threads": torch.get_num_threads(),
    }

def get_mnist_dataloaders(data_dir: str = "./data", batch_size: int = 128, val_size: int = 5000):
    """
    Enforces strict data hygiene:
    - Computes mean/std exclusively on the training split (no test leakage).
    - Splits 60,000 train images into 55,000 train + 5,000 validation using fixed seed.
    - Keeps 10,000 test images completely untouched until final evaluation.
    """
    raw_train = datasets.MNIST(root=data_dir, train=True, download=True, transform=transforms.ToTensor())
    g = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(len(raw_train), generator=g).tolist()
    train_indices = perm[val_size:]
    val_indices = perm[:val_size]

    # Compute normalization statistics strictly on training split
    train_pixels = raw_train.data[train_indices].float() / 255.0
    mean = float(train_pixels.mean().item())
    std = float(train_pixels.std().item())

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((mean,), (std,))
    ])

    full_train = datasets.MNIST(root=data_dir, train=True, download=False, transform=transform)
    test_dataset = datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)

    train_subset = Subset(full_train, train_indices)
    val_subset = Subset(full_train, val_indices)

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    stats = {
        "train_samples": len(train_subset),
        "val_samples": len(val_subset),
        "test_samples": len(test_dataset),
        "train_mean": round(mean, 6),
        "train_std": round(std, 6),
        "seed": SEED
    }
    return train_loader, val_loader, test_loader, train_subset, test_dataset, stats

def get_model_size_bytes(model: nn.Module, temp_path: str = "outputs/_tmp_model.pt") -> int:
    os.makedirs(os.path.dirname(temp_path), exist_ok=True)
    torch.save(model.state_dict(), temp_path)
    size_bytes = os.path.getsize(temp_path)
    os.remove(temp_path)
    return size_bytes

@torch.no_grad()
def evaluate_accuracy(model: nn.Module, dataloader: DataLoader, device: str = "cpu") -> tuple[float, list[float]]:
    model.eval()
    model.to(device)
    correct = 0
    total = 0
    class_correct = [0] * 10
    class_total = [0] * 10

    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
        for c in range(10):
            mask = (y == c)
            class_correct[c] += (preds[mask] == y[mask]).sum().item()
            class_total[c] += mask.sum().item()

    acc = 100.0 * correct / total
    per_class_recall = [round(100.0 * class_correct[c] / max(class_total[c], 1), 2) for c in range(10)]
    return round(acc, 4), per_class_recall

@torch.no_grad()
def measure_cpu_latency_ms(
    model: nn.Module,
    sample_input: torch.Tensor,
    warmup_runs: int = 50,
    benchmark_runs: int = 300
) -> dict:
    model.eval()
    model.to("cpu")
    sample_input = sample_input.to("cpu")

    for _ in range(warmup_runs):
        _ = model(sample_input)

    latencies_ms = []
    for _ in range(benchmark_runs):
        t0 = time.perf_counter()
        _ = model(sample_input)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    arr = np.array(latencies_ms)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
        "warmup_runs": warmup_runs,
        "benchmark_runs": benchmark_runs
    }
