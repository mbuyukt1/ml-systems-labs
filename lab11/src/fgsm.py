from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def fgsm_attack(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    model.eval()
    x_adv = images.detach().clone().requires_grad_(True)
    logits = model(x_adv)
    loss = F.cross_entropy(logits, labels)

    model.zero_grad()
    loss.backward()

    grad_sign = x_adv.grad.detach().sign()
    adv_images = (x_adv + float(epsilon) * grad_sign).clamp(0.0, 1.0)
    return adv_images.detach()


def adversarial_training_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    images: torch.Tensor,
    labels: torch.Tensor,
    train_eps: float = 0.03,
    clean_ratio: float = 0.5,
) -> float:
    model.train()
    batch_size = images.shape[0]
    n_clean = max(1, min(batch_size - 1, int(round(batch_size * clean_ratio)))) if batch_size > 1 else batch_size

    adv_all = fgsm_attack(model, images, labels, epsilon=train_eps)

    if batch_size > 1:
        mixed_x = torch.cat([images[:n_clean], adv_all[n_clean:]], dim=0)
        mixed_y = torch.cat([labels[:n_clean], labels[n_clean:]], dim=0)
    else:
        mixed_x, mixed_y = adv_all, labels

    model.train()
    optimizer.zero_grad()
    logits = model(mixed_x)
    loss = F.cross_entropy(logits, mixed_y)
    loss.backward()
    optimizer.step()
    return float(loss.item())