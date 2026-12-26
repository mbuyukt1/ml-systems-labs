from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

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

from src.corruptions import add_gaussian_noise, adjust_brightness, apply_box_blur
from src.project_hardening import compute_error_slices, harden_batch_augmentation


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
def eval_suite(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int, device: torch.device) -> dict:
    def acc_fn(img_t: torch.Tensor) -> float:
        ok = 0
        for i in range(0, img_t.shape[0], batch_size):
            xb = img_t[i : i + batch_size].to(device)
            yb = y[i : i + batch_size].to(device)
            ok += (model(xb).argmax(dim=1) == yb).sum().item()
        return ok / max(img_t.shape[0], 1)

    return {
        "clean": acc_fn(x),
        "noise_0.2": acc_fn(add_gaussian_noise(x, 0.2)),
        "blur_2": acc_fn(apply_box_blur(x, 2)),
        "bright_0.5": acc_fn(adjust_brightness(x, 0.5)),
        "bright_1.5": acc_fn(adjust_brightness(x, 1.5)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train-samples", type=int, default=4096)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    device = torch.device(cfg.get("device", "cpu"))

    ckpt_path = (ROOT / cfg["checkpoint_path"]).resolve()
    batch_size = int(cfg.get("batch_size", 128))
    num_eval = int(cfg.get("num_eval_samples", 1000))

    data_root = ROOT / "data"
    train_ds = datasets.FashionMNIST(root=str(data_root), train=True, download=True, transform=transforms.ToTensor())
    test_ds = datasets.FashionMNIST(root=str(data_root), train=False, download=True, transform=transforms.ToTensor())

    n_train = min(args.train_samples, len(train_ds))
    train_x = torch.stack([train_ds[i][0] for i in range(n_train)])
    train_y = torch.tensor([train_ds[i][1] for i in range(n_train)], dtype=torch.long)

    test_x = torch.stack([test_ds[i][0] for i in range(num_eval)])
    test_y = torch.tensor([test_ds[i][1] for i in range(num_eval)], dtype=torch.long)

    base_model = load_model(ckpt_path, device)
    before_slices = compute_error_slices(base_model, test_x, test_y, batch_size=batch_size, device=device)
    before_suite = eval_suite(base_model, test_x, test_y, batch_size=batch_size, device=device)

    hardened_model = copy.deepcopy(base_model).to(device)
    optimizer = torch.optim.Adam(hardened_model.parameters(), lr=1e-3)

    for _ in range(args.epochs):
        hardened_model.train()
        perm = torch.randperm(n_train, generator=gen)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            xb = train_x[idx]
            yb = train_y[idx].to(device)
            mixed_xb = harden_batch_augmentation(xb, gen).to(device)

            optimizer.zero_grad()
            logits_clean = hardened_model(xb.to(device))
            logits_aug = hardened_model(mixed_xb)
            loss = 0.5 * F.cross_entropy(logits_clean, yb) + 0.5 * F.cross_entropy(logits_aug, yb)
            loss.backward()
            optimizer.step()

    after_slices = compute_error_slices(hardened_model, test_x, test_y, batch_size=batch_size, device=device)
    after_suite = eval_suite(hardened_model, test_x, test_y, batch_size=batch_size, device=device)

    out_dir = ROOT / "runs" / "step5_hardening"
    out_dir.mkdir(parents=True, exist_ok=True)

    slices_payload = {"before": before_slices, "after": after_slices, "suite_before": before_suite, "suite_after": after_suite}
    (out_dir / "error_slices.json").write_text(json.dumps(slices_payload, indent=2), encoding="utf-8")

    report_md = (
        "# Step 5: Project Hardening Report\n\n"
        "## Identified Weakness\n"
        "- Severe accuracy drop under blur (`radius=2`) and Gaussian noise (`sigma=0.2`), plus per-class error slices.\n\n"
        "## Fix Applied\n"
        "- Mixed clean and augmented batches (random noise, blur, brightness) during fine-tuning.\n\n"
        "## Before vs. After\n"
        f"- Before: `{json.dumps(before_suite)}`\n"
        f"- After:  `{json.dumps(after_suite)}`\n"
    )
    (out_dir / "hardening_report.md").write_text(report_md, encoding="utf-8")
    print(json.dumps(slices_payload, indent=2))


if __name__ == "__main__":
    main()