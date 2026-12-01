import json
import numpy as np
import torch
import torch.nn as nn

def symmetric_quantize_per_tensor(w: np.ndarray, num_bits: int):
    """
    Symmetric uniform quantization:
    qmax = 2^(b-1) - 1  (127 for 8-bit, 7 for 4-bit, 1 for 2-bit)
    qmin = -qmax        (-127 for 8-bit, -7 for 4-bit, -1 for 2-bit)
    scale = max(|w|) / qmax, zero_point = 0
    """
    qmax = (2 ** (num_bits - 1)) - 1
    qmin = -qmax
    max_abs = float(np.max(np.abs(w)))
    scale = max_abs / qmax if max_abs > 0 else 1.0
    zero_point = 0

    w_q = np.clip(np.round(w / scale) + zero_point, qmin, qmax).astype(np.int8)
    w_hat = (w_q.astype(np.float32) - zero_point) * scale
    mse = float(np.mean((w - w_hat) ** 2))
    sqnr_db = float(10.0 * np.log10(np.mean(w ** 2) / max(mse, 1e-12)))
    return {
        "bits": num_bits,
        "granularity": "per-tensor",
        "qmin": qmin,
        "qmax": qmax,
        "scale": round(scale, 8),
        "zero_point": zero_point,
        "mse": round(mse, 10),
        "sqnr_db": round(sqnr_db, 4),
        "w_q_sample": w_q.flatten()[:8].tolist(),
        "w_hat_sample": [round(float(v), 5) for v in w_hat.flatten()[:8]],
    }

def symmetric_quantize_per_channel(w: np.ndarray, num_bits: int, axis: int = 0):
    """
    Per-channel symmetric quantization along output channel axis (axis=0).
    Each output channel c gets its own scale_c = max(|w[c]|) / qmax, zero_point = 0.
    """
    qmax = (2 ** (num_bits - 1)) - 1
    qmin = -qmax
    reduce_axes = tuple(i for i in range(w.ndim) if i != axis)
    max_abs = np.max(np.abs(w), axis=reduce_axes, keepdims=True)
    scales = np.where(max_abs > 0, max_abs / qmax, 1.0)

    w_q = np.clip(np.round(w / scales), qmin, qmax).astype(np.int8)
    w_hat = w_q.astype(np.float32) * scales
    mse = float(np.mean((w - w_hat) ** 2))
    sqnr_db = float(10.0 * np.log10(np.mean(w ** 2) / max(mse, 1e-12)))
    return {
        "bits": num_bits,
        "granularity": "per-channel",
        "qmin": qmin,
        "qmax": qmax,
        "scale_min": round(float(np.min(scales)), 8),
        "scale_max": round(float(np.max(scales)), 8),
        "zero_point": 0,
        "mse": round(mse, 10),
        "sqnr_db": round(sqnr_db, 4),
    }

def run_task1(model: nn.Module) -> dict:
    # Extract conv2 weight tensor (shape: [32, 16, 3, 3]) from trained FP32 model
    w_tensor = model.conv2.weight.detach().cpu().numpy().astype(np.float32)

    results = {
        "tensor_name": "conv2.weight",
        "tensor_shape": list(w_tensor.shape),
        "num_elements": int(w_tensor.size),
        "original_sample": [round(float(v), 5) for v in w_tensor.flatten()[:8]],
        "experiments": []
    }

    for bits in [8, 4, 2]:
        pt = symmetric_quantize_per_tensor(w_tensor, bits)
        pc = symmetric_quantize_per_channel(w_tensor, bits, axis=0)
        improvement_pct = round(100.0 * (pt["mse"] - pc["mse"]) / max(pt["mse"], 1e-12), 2)
        results["experiments"].append({
            "bits": bits,
            "per_tensor": pt,
            "per_channel": pc,
            "mse_reduction_per_channel_pct": improvement_pct
        })

    return results
