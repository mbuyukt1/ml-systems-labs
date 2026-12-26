from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import yaml
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
LAB10_ROOT = ROOT.parent / "lab10"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(LAB10_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB10_ROOT))

from src.corruptions import add_gaussian_noise, adjust_brightness, apply_box_blur


def load_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    try:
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
    except Exception as exc:
        raise RuntimeError(
            f"FashionCNN yüklenemedi ({checkpoint_path}). app/model_utils.py yolunu kontrol et: {exc}"
        ) from exc


@torch.no_grad()
def eval_accuracy(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    device: torch.device,
    transform_fn=None,
) -> float:
    correct = 0
    total = images.shape[0]
    for i in range(0, total, batch_size):
        xb = images[i : i + batch_size].to(device)
        yb = labels[i : i + batch_size].to(device)
        if transform_fn is not None:
            xb = transform_fn(xb)
        logits = model(xb)
        preds = logits.argmax(dim=1)
        correct += (preds == yb).sum().item()
    return correct / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    torch.manual_seed(int(cfg.get("seed", 42)))
    device = torch.device(cfg.get("device", "cpu"))

    ckpt_path = (ROOT / cfg["checkpoint_path"]).resolve()
    num_samples = int(cfg.get("num_eval_samples", 1000))
    batch_size = int(cfg.get("batch_size", 128))

    data_root = ROOT / "data"
    ds = datasets.FashionMNIST(
        root=str(data_root),
        train=False,
        download=True,
        transform=transforms.ToTensor(),
    )
    images = torch.stack([ds[i][0] for i in range(num_samples)])
    labels = torch.tensor([ds[i][1] for i in range(num_samples)], dtype=torch.long)

    model = load_model(ckpt_path, device)

    c_cfg = cfg["corruptions"]
    noise_sigmas = [float(s) for s in c_cfg["noise_sigma"]]
    blur_radii = [int(r) for r in c_cfg["blur_radius"]]
    brightness_factors = [float(f) for f in c_cfg["brightness_factor"]]

    results = {
        "clean_accuracy": eval_accuracy(model, images, labels, batch_size, device),
        "gaussian_noise": {},
        "blur": {},
        "brightness": {},
    }

    for s in noise_sigmas:
        acc = eval_accuracy(
            model, images, labels, batch_size, device,
            transform_fn=lambda x, sigma=s: add_gaussian_noise(x, sigma),
        )
        results["gaussian_noise"][str(s)] = acc

    for r in blur_radii:
        acc = eval_accuracy(
            model, images, labels, batch_size, device,
            transform_fn=lambda x, radius=r: apply_box_blur(x, radius),
        )
        results["blur"][str(r)] = acc

    for f in brightness_factors:
        acc = eval_accuracy(
            model, images, labels, batch_size, device,
            transform_fn=lambda x, factor=f: adjust_brightness(x, factor),
        )
        results["brightness"][str(f)] = acc

    out_dir = ROOT / "runs" / "step1_corruptions"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "corruption_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(noise_sigmas, [results["gaussian_noise"][str(s)] for s in noise_sigmas], marker="o")
    axes[0].set_title("Gaussian Noise")
    axes[0].set_xlabel("sigma")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1.05)

    axes[1].plot(blur_radii, [results["blur"][str(r)] for r in blur_radii], marker="o")
    axes[1].set_title("Blur")
    axes[1].set_xlabel("radius")
    axes[1].set_ylim(0, 1.05)

    axes[2].plot(brightness_factors, [results["brightness"][str(f)] for f in brightness_factors], marker="o")
    axes[2].set_title("Brightness")
    axes[2].set_xlabel("factor")
    axes[2].set_ylim(0, 1.05)

    fig.tight_layout()
    fig.savefig(out_dir / "robustness_curves.png", dpi=150)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()