from __future__ import annotations

import torch
import torch.nn.functional as F


def add_gaussian_noise(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return x.clamp(0.0, 1.0)
    noise = torch.randn_like(x) * sigma
    return (x + noise).clamp(0.0, 1.0)


def apply_box_blur(x: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return x.clamp(0.0, 1.0)

    squeeze_batch = False
    if x.ndim == 3:
        x = x.unsqueeze(0)
        squeeze_batch = True

    kernel_size = 2 * radius + 1
    channels = x.shape[1]
    kernel = torch.ones(
        (channels, 1, kernel_size, kernel_size),
        device=x.device,
        dtype=x.dtype,
    ) / float(kernel_size * kernel_size)

    padded = F.pad(x, (radius, radius, radius, radius), mode="reflect")
    blurred = F.conv2d(padded, kernel, groups=channels).clamp(0.0, 1.0)

    return blurred.squeeze(0) if squeeze_batch else blurred


def adjust_brightness(x: torch.Tensor, factor: float) -> torch.Tensor:
    if factor == 1.0:
        return x.clamp(0.0, 1.0)
    return (x * float(factor)).clamp(0.0, 1.0)