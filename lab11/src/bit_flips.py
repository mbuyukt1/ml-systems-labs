from __future__ import annotations

import copy
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn


def quantize_tensor_int8(tensor: torch.Tensor) -> tuple[np.ndarray, float]:
    arr = tensor.detach().cpu().numpy().astype(np.float32)
    max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
    scale = max_abs / 127.0 if max_abs > 0 else 1.0
    q = np.clip(np.round(arr / scale), -128, 127).astype(np.int8)
    return q, scale


def dequantize_int8(q: np.ndarray, scale: float, device: torch.device) -> torch.Tensor:
    return torch.from_numpy((q.astype(np.float32) * scale)).to(device)


def flip_bits_in_int8(
    q: np.ndarray,
    bit_pos: int,
    num_flips: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if not (0 <= bit_pos <= 7):
        raise ValueError("bit_pos must be in [0, 7]")
    out = q.copy()
    flat = out.view(np.uint8).ravel()
    if flat.size == 0 or num_flips <= 0:
        return out
    k = min(num_flips, flat.size)
    indices = rng.choice(flat.size, size=k, replace=False)
    flat[indices] ^= np.uint8(1 << bit_pos)
    return out.view(np.int8)


@torch.no_grad()
def evaluate_accuracy(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int = 128,
    device: torch.device = torch.device("cpu"),
) -> float:
    model.eval()
    correct = 0
    for i in range(0, images.shape[0], batch_size):
        xb = images[i : i + batch_size].to(device)
        yb = labels[i : i + batch_size].to(device)
        preds = model(xb).argmax(dim=1)
        correct += (preds == yb).sum().item()
    return correct / max(images.shape[0], 1)


def simulate_bit_flip_sensitivity(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    bits: List[int] | None = None,
    num_flips: int = 32,
    trials: int = 3,
    batch_size: int = 128,
    seed: int = 42,
) -> Dict[str, object]:
    if bits is None:
        bits = list(range(8))

    device = next(model.parameters()).device
    base_state = copy.deepcopy(model.state_dict())
    clean_acc = evaluate_accuracy(model, images, labels, batch_size=batch_size, device=device)

    weight_keys = [k for k, v in base_state.items() if v.ndim >= 2 and v.numel() >= 64]
    quantized_params = {k: quantize_tensor_int8(base_state[k]) for k in weight_keys}

    # Load quantized-dequantized baseline
    q_state = copy.deepcopy(base_state)
    for k, (q, scale) in quantized_params.items():
        q_state[k] = dequantize_int8(q, scale, device)
    model.load_state_dict(q_state)
    quant_acc = evaluate_accuracy(model, images, labels, batch_size=batch_size, device=device)

    rng = np.random.default_rng(seed)
    per_bit: Dict[str, Dict[str, float]] = {}

    for bit in bits:
        accs = []
        for _ in range(trials):
            trial_state = copy.deepcopy(q_state)
            target_key = weight_keys[int(rng.integers(0, len(weight_keys)))]
            q, scale = quantized_params[target_key]
            flipped_q = flip_bits_in_int8(q, bit_pos=bit, num_flips=num_flips, rng=rng)
            trial_state[target_key] = dequantize_int8(flipped_q, scale, device)
            model.load_state_dict(trial_state)
            accs.append(evaluate_accuracy(model, images, labels, batch_size=batch_size, device=device))

        mean_acc = float(np.mean(accs))
        per_bit[str(bit)] = {
            "mean_accuracy": mean_acc,
            "accuracy_drop_vs_quant": float(quant_acc - mean_acc),
        }

    model.load_state_dict(base_state)
    most_harmful_bit = max(per_bit.items(), key=lambda kv: kv[1]["accuracy_drop_vs_quant"])[0] if per_bit else None

    return {
        "fp32_clean_accuracy": float(clean_acc),
        "int8_quant_accuracy": float(quant_acc),
        "num_flips_per_trial": int(num_flips),
        "trials_per_bit": int(trials),
        "most_harmful_bit": most_harmful_bit,
        "per_bit": per_bit,
    }