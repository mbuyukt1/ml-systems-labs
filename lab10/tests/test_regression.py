import json
from pathlib import Path
import numpy as np
import torch
from torchvision import datasets, transforms

from app.model_utils import FASHION_MEAN, FASHION_STD, load_model


def get_lab8_baseline_accuracy(ckpt_path: Path) -> float:
    metrics_file = Path("checkpoints/baseline_metrics.json")
    if metrics_file.exists():
        data = json.loads(metrics_file.read_text(encoding="utf-8"))
        if "lab8_ref_accuracy" in data:
            return float(data["lab8_ref_accuracy"])
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "test_accuracy" in state:
            return float(state["test_accuracy"])
    return 0.916


def test_regression_accuracy_on_fixed_1000_samples():
    ckpt_path = Path("checkpoints/fashion_cnn_fp32.pt")
    assert ckpt_path.exists(), "Checkpoint checkpoints/fashion_cnn_fp32.pt is required for regression test"

    lab8_acc = get_lab8_baseline_accuracy(ckpt_path)
    threshold = lab8_acc - 0.02

    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((FASHION_MEAN,), (FASHION_STD,)),
    ])
    test_ds = datasets.FashionMNIST(root="data", train=False, download=True, transform=tfm)

    rng = np.random.default_rng(seed=42)
    fixed_indices = rng.choice(len(test_ds), size=1000, replace=False)

    xs = torch.stack([test_ds[int(i)][0] for i in fixed_indices])
    ys = torch.tensor([test_ds[int(i)][1] for i in fixed_indices], dtype=torch.long)

    model = load_model(ckpt_path, device=torch.device("cpu"))
    with torch.inference_mode():
        preds = model(xs).argmax(dim=1)
        acc_1000 = float((preds == ys).float().mean().item())

    print(f"[REGRESSION] 1000-sample accuracy={acc_1000:.4f} | Lab8={lab8_acc:.4f} | Threshold={threshold:.4f}")
    assert acc_1000 >= threshold, (
        f"Regression failed: accuracy {acc_1000:.4f} < threshold {threshold:.4f} "
        f"(Lab 8 accuracy {lab8_acc:.4f} - 0.02)"
    )