import json
from pathlib import Path
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from app.model_utils import FASHION_MEAN, FASHION_STD, FashionCNN


def main() -> None:
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cpu")
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((FASHION_MEAN,), (FASHION_STD,)),
    ])

    train_ds = datasets.FashionMNIST(root="data", train=True, download=True, transform=tfm)
    test_ds = datasets.FashionMNIST(root="data", train=False, download=True, transform=tfm)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    model = FashionCNN(num_classes=10).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(5):
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

    model.eval()
    correct = 0
    total = 0
    with torch.inference_mode():
        for x, y in test_loader:
            preds = model(x).argmax(dim=1)
            correct += int((preds == y).sum().item())
            total += int(y.size(0))

    acc = correct / total
    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "test_accuracy": acc}, ckpt_dir / "fashion_cnn_fp32.pt")
    (ckpt_dir / "baseline_metrics.json").write_text(json.dumps({"lab8_ref_accuracy": round(acc, 5)}, indent=2), encoding="utf-8")
    print(f"[SAVED] checkpoints/fashion_cnn_fp32.pt | Test Accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()