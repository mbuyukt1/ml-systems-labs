from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
LAB10_ROOT = ROOT.parent / "lab10"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(LAB10_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB10_ROOT))

from src.fgsm import adversarial_training_step, fgsm_attack


def load_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    from app.model_utils import FashionCNN  # type: ignore

    model = FashionCNN().to(device)
    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        model.load_state_dict(state["state_dict"])
    elif isinstance(state, dict) and "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def eval_clean_acc(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int, device: torch.device) -> float:
    model.eval()
    correct = 0
    for i in range(0, x.shape[0], batch_size):
        xb = x[i : i + batch_size].to(device)
        yb = y[i : i + batch_size].to(device)
        correct += (model(xb).argmax(dim=1) == yb).sum().item()
    return correct / max(x.shape[0], 1)


def eval_fgsm_acc(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    batch_size: int,
    device: torch.device,
) -> float:
    correct = 0
    for i in range(0, x.shape[0], batch_size):
        xb = x[i : i + batch_size].to(device)
        yb = y[i : i + batch_size].to(device)
        x_adv = fgsm_attack(model, xb, yb, epsilon=eps)
        with torch.no_grad():
            correct += (model(x_adv).argmax(dim=1) == yb).sum().item()
    return correct / max(x.shape[0], 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    torch.manual_seed(int(cfg.get("seed", 42)))
    device = torch.device(cfg.get("device", "cpu"))

    ckpt_path = (ROOT / cfg["checkpoint_path"]).resolve()
    batch_size = int(cfg.get("batch_size", 128))
    num_eval = int(cfg.get("num_eval_samples", 1000))

    fg_cfg = cfg["fgsm"]
    epsilons = [float(e) for e in fg_cfg["epsilons"]]
    train_eps = float(fg_cfg.get("train_eps", 0.03))
    clean_ratio = float(fg_cfg.get("clean_ratio", 0.5))
    epochs = int(fg_cfg.get("epochs", 1))

    data_root = ROOT / "data"
    train_ds = datasets.FashionMNIST(root=str(data_root), train=True, download=True, transform=transforms.ToTensor())
    test_ds = datasets.FashionMNIST(root=str(data_root), train=False, download=True, transform=transforms.ToTensor())

    n_train = min(2048, len(train_ds))
    train_x = torch.stack([train_ds[i][0] for i in range(n_train)])
    train_y = torch.tensor([train_ds[i][1] for i in range(n_train)], dtype=torch.long)

    test_x = torch.stack([test_ds[i][0] for i in range(num_eval)])
    test_y = torch.tensor([test_ds[i][1] for i in range(num_eval)], dtype=torch.long)

    base_model = load_model(ckpt_path, device)
    adv_model = copy.deepcopy(base_model).to(device)
    optimizer = torch.optim.Adam(adv_model.parameters(), lr=1e-3)

    for _ in range(epochs):
        perm = torch.randperm(n_train)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            adversarial_training_step(
                adv_model,
                optimizer,
                train_x[idx].to(device),
                train_y[idx].to(device),
                train_eps=train_eps,
                clean_ratio=clean_ratio,
            )

    report = {
        "baseline": {
            "clean_acc": eval_clean_acc(base_model, test_x, test_y, batch_size, device),
            "fgsm_acc": {str(e): eval_fgsm_acc(base_model, test_x, test_y, e, batch_size, device) for e in epsilons},
        },
        "adversarial_trained": {
            "clean_acc": eval_clean_acc(adv_model, test_x, test_y, batch_size, device),
            "fgsm_acc": {str(e): eval_fgsm_acc(adv_model, test_x, test_y, e, batch_size, device) for e in epsilons},
        },
        "train_eps": train_eps,
        "clean_ratio": clean_ratio,
        "epochs": epochs,
    }

    out_dir = ROOT / "runs" / "step2_fgsm"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fgsm_tradeoff.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    plt.figure(figsize=(7, 4.5))
    plt.plot(epsilons, [report["baseline"]["fgsm_acc"][str(e)] for e in epsilons], marker="o", label="Baseline (FGSM)")
    plt.plot(epsilons, [report["adversarial_trained"]["fgsm_acc"][str(e)] for e in epsilons], marker="s", label="Adv-Trained (FGSM)")
    plt.axhline(report["baseline"]["clean_acc"], linestyle="--", alpha=0.6, label="Baseline Clean")
    plt.axhline(report["adversarial_trained"]["clean_acc"], linestyle=":", alpha=0.8, label="Adv-Trained Clean")
    plt.xlabel("epsilon")
    plt.ylabel("Accuracy")
    plt.title("FGSM Robustness vs. Clean Accuracy Trade-off")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "fgsm_curves.png", dpi=150)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()