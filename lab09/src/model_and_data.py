import os
import platform
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

SEED = 42

def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_system_specs() -> dict:
    try:
        import psutil
        phys_cores = psutil.cpu_count(logical=False)
        log_cores = psutil.cpu_count(logical=True)
        ram_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)
    except Exception:
        phys_cores = os.cpu_count()
        log_cores = os.cpu_count()
        ram_gb = None

    return {
        "os": f"{platform.system()} {platform.release()}",
        "architecture": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "physical_cores": phys_cores,
        "logical_cores": log_cores,
        "ram_gb": ram_gb,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "default_torch_threads": torch.get_num_threads(),
    }

class FashionMNISTCNN(nn.Module):
    """Compact 2-Layer CNN for Fashion-MNIST (28x28 grayscale -> 10 apparel classes)."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 28x28 -> 14x14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 14x14 -> 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

def get_fashion_mnist_loaders(data_dir: str = "./data", batch_size: int = 128, val_size: int = 5000):
    raw_train = datasets.FashionMNIST(root=data_dir, train=True, download=True, transform=transforms.ToTensor())
    g = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(len(raw_train), generator=g).tolist()
    train_idx = perm[val_size:]
    val_idx = perm[:val_size]

    # Fit normalization strictly on training split
    train_pixels = raw_train.data[train_idx].float() / 255.0
    mean = float(train_pixels.mean().item())
    std = float(train_pixels.std().item())

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((mean,), (std,))
    ])
    full_train = datasets.FashionMNIST(root=data_dir, train=True, download=False, transform=tf)
    test_ds = datasets.FashionMNIST(root=data_dir, train=False, download=True, transform=tf)

    train_loader = DataLoader(Subset(full_train, train_idx), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(Subset(full_train, val_idx), batch_size=256, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)
    return train_loader, val_loader, test_loader, {"mean": round(mean, 6), "std": round(std, 6)}

def train_fashion_cnn(epochs: int = 3, lr: float = 1e-3, data_dir: str = "./data"):
    set_seed(SEED)
    train_loader, val_loader, test_loader, norm_stats = get_fashion_mnist_loaders(data_dir=data_dir)
    model = FashionMNISTCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in test_loader:
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    test_acc = round(100.0 * correct / total, 2)
    return model, train_loader, test_loader, test_acc, norm_stats
