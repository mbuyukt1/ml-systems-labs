# Lab 06 — Lightweight CNN & INT8 Quantization on CPU

**Student:** Miray Büyüktepe (`73681`)  
**Course:** Machine Learning / AI Systems (Lab 06)

## Project Overview
This repository contains the implementation and benchmarking artifacts for training a compact 2-layer Convolutional Neural Network (`CompactDigitCNN`) on 28x28 grayscale digit images, applying INT8 post-training quantization, and verifying deployment constraints on CPU:
- **Serialized model size:** $\le 5\text{ MB}$ (measured in bytes)
- **Single-sample CPU inference latency:** $\le 50\text{ ms}$ (`p50` and `p95` after warm-up)

## Repository Structure
- `src/train_and_benchmark.py` — Reproducible training, leakage-free normalization, evaluation (accuracy, per-class recall, confusion matrix), INT8 quantization, and CPU latency benchmarking.
- `artifacts/cnn_fp32.pt` — Saved FP32 baseline model weights.
- `artifacts/cnn_int8_dynamic.pt` — Saved INT8 quantized model weights.
- `artifacts/metrics_report.json` — Full evaluation metrics, byte sizes, latency percentiles, and environment metadata.
- `README.md` — Project documentation and summary.

## How to Run
```bash
python src/train_and_benchmark.py
```

> **Note:** The standalone one-page `Individual Project Proposal` PDF is submitted separately as required by Lab 06 guidelines.
