from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.corruptions import add_gaussian_noise, adjust_brightness, apply_box_blur


@torch.no_grad()
def compute_error_slices(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int = 128,
    device: torch.device = torch.device("cpu"),
    top_k_errors: int = 15,
) -> Dict[str, object]:
    model.eval()
    all_losses = []
    all_preds = []

    for i in range(0, images.shape[0], batch_size):
        xb = images[i : i + batch_size].to(device)
        yb = labels[i : i + batch_size].to(device)
        logits = model(xb)
        losses = F.cross_entropy(logits, yb, reduction="none")
        preds = logits.argmax(dim=1)
        all_losses.append(losses.cpu())
        all_preds.append(preds.cpu())

    losses_t = torch.cat(all_losses)
    preds_t = torch.cat(all_preds)
    labels_t = labels.cpu()

    per_class: Dict[str, Dict[str, float]] = {}
    for c in range(10):
        mask = labels_t == c
        count = int(mask.sum().item())
        if count == 0:
            continue
        acc = float((preds_t[mask] == labels_t[mask]).float().mean().item())
        mean_loss = float(losses_t[mask].mean().item())
        per_class[str(c)] = {
            "count": count,
            "accuracy": acc,
            "mean_loss": mean_loss,
            "error_rate": 1.0 - acc,
        }

    worst_indices = torch.topk(losses_t, k=min(top_k_errors, losses_t.numel())).indices.tolist()
    top_errors: List[Dict[str, int | float]] = [
        {
            "index": int(idx),
            "true_label": int(labels_t[idx].item()),
            "pred_label": int(preds_t[idx].item()),
            "loss": float(losses_t[idx].item()),
        }
        for idx in worst_indices
    ]

    worst_class = max(per_class.items(), key=lambda kv: kv[1]["error_rate"])[0] if per_class else None

    return {
        "overall_accuracy": float((preds_t == labels_t).float().mean().item()),
        "worst_class_by_error_rate": worst_class,
        "per_class": per_class,
        "top_loss_samples": top_errors,
    }


def harden_batch_augmentation(
    images: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    out = images.clone()
    n = out.shape[0]

    # Apply random blur/noise/brightness mix to reduce worst corruption drops.
    noise_mask = torch.rand(n, generator=generator) < 0.5
    if noise_mask.any():
        sigma = float(torch.empty(1).uniform_(0.05, 0.2, generator=generator).item())
        out[noise_mask] = add_gaussian_noise(out[noise_mask], sigma=sigma)

    blur_mask = torch.rand(n, generator=generator) < 0.5
    if blur_mask.any():
        radius = int(torch.randint(1, 3, (1,), generator=generator).item())
        out[blur_mask] = apply_box_blur(out[blur_mask], radius=radius)

    bright_mask = torch.rand(n, generator=generator) < 0.5
    if bright_mask.any():
        factor = float(torch.empty(1).uniform_(0.75, 1.35, generator=generator).item())
        out[bright_mask] = adjust_brightness(out[bright_mask], factor=factor)

    return out