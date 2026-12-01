# Lab 08 Report: Quantization, ONNX Export & Compression Trade-offs
**Student:** Miray Büyüktepe | **Student ID:** 73681 | **Course:** Machine Learning / AI Systems (Lab 08)

---

## 1. Manual Weight Quantization (8-bit, 4-bit, 2-bit & Per-Tensor vs. Per-Channel)
Using symmetric uniform quantization with zero-point $z = 0$ and scale $s = \frac{\max(|w|)}{q_{\max}}$ where $q_{\max} = 2^{b-1} - 1$:
* **8-bit ($q_{\max} = 127$):** Very fine quantization step size; reconstructed tensor closely matches FP32 weights with negligible Mean Squared Error (MSE).
* **4-bit ($q_{\max} = 7$):** Step size widens by $\approx 18.1\times$, increasing quantization noise and MSE noticeably.
* **2-bit ($q_{\max} = 1$):** Weights collapse into $\{-s, 0, +s\}$, causing severe clipping/rounding distortion and high MSE.
* **Per-Tensor vs. Per-Channel Scaling:** In `conv2.weight` (shape `[32, 16, 3, 3]`), individual output filters have different dynamic ranges. A single global per-tensor scale forces small-magnitude filters to use only a few quantization levels. Per-channel scaling assigns an independent scale $s_c = \frac{\max(|w_c|)}{q_{\max}}$ to each output channel, substantially reducing MSE across all bit widths (especially at 4-bit and 2-bit).

*(Exact tensor values, scales, MSE, and SQNR numbers from your local CPU run are automatically written to `outputs/task1_manual_quant.json` when running `python src/run_all.py`.)*

---

## 2. Post-Training Dynamic Quantization & Backend Selection
* **Backend Selection:**
  * `fbgemm` is selected automatically on Intel/AMD (`x86_64`) CPUs to leverage AVX2/AVX-512 VNNI integer matrix multiplication kernels.
  * `qnnpack` is selected automatically on ARM / Apple Silicon (`arm64` / `aarch64`) CPUs to leverage NEON SIMD instructions.
* **Behavior:** Dynamic quantization converts `nn.Linear` weights to `INT8` ahead of time while computing activation scales dynamically at runtime. Because `fc1` (`1568 -> 64`) holds the majority of parameters in our compact CNN, dynamic quantization significantly shrinks serialized model size while preserving near-baseline accuracy.

---

## 3. Post-Training Static Quantization & Calibration Rationale
* **Calibration Setup:** After fusing `Conv2d + ReLU` and `Linear + ReLU` blocks, observers are calibrated on **500 randomly sampled training images** (fixed seed, zero test-set leakage).
* **Why the Calibration Subset Must Represent Real Data:**
  * Static quantization pre-computes fixed activation scales and zero-points ($s_a, z_a$) before deployment.
  * If calibration samples are unrepresentative (e.g., all-black images, single digit class, or different brightness/normalization), activation ranges will be misestimated:
    * **Range too narrow:** Real inference activations clip at $q_{\min}/q_{\max}$, destroying accuracy.
    * **Range too wide:** Real activations occupy only a tiny fraction of the 256 INT8 bins, increasing quantization rounding noise.

---

## 4. ONNX Export & Numerical Agreement Verification
* The FP32 model is exported via `torch.onnx.export(..., opset_version=17)` with `onnx.checker.check_model` validation.
* Outputs from PyTorch and `onnxruntime` (`CPUExecutionProvider`) on identical inputs are verified to satisfy:
  $$\max |y_{\text{PyTorch}} - y_{\text{ONNX}}| < 10^{-4}$$
* Single-sample CPU inference latency (`p50` and `p95` after 50 warm-up iterations across 300 benchmark runs) is logged in `outputs/lab08_full_results.json`.

---

## 5. Compression Variant Comparison & Deployment Target Selection
Running `python src/run_all.py` populates the 7-variant benchmark table (`outputs/lab08_full_results.json`) and generates `outputs/accuracy_vs_latency_size.png`:
1. `Baseline (FP32)`
2. `Pruned (40% L1)`
3. `Distilled (Student)`
4. `Dynamic Quant (INT8)`
5. `Static Quant (INT8)`
6. `Pruned + Static Quant`
7. `Distilled + Static Quant`

### Deployment Recommendation by Target Platform
| Target Platform | Selected Variant | Engineering Justification |
| :--- | :--- | :--- |
| **Cloud** | **Baseline (FP32)** or **ONNX FP32** | Compute and memory are abundant; maximizing predictive accuracy and throughput batching is prioritized over tiny memory savings. |
| **Edge (Gateway / Industrial PC)** | **Static Quant (INT8)** | Achieves near-baseline accuracy with full INT8 operator fusion (`Conv+ReLU`, `Linear+ReLU`) and deterministic low `p95` CPU latency. |
| **Mobile (iOS / Android)** | **Static Quant (INT8)** or **Pruned + Static Quant** | Minimizes app bundle footprint, RAM bandwidth, and battery drain using hardware INT8/NEON acceleration (`qnnpack`). |
| **TinyML (Microcontroller / Cortex-M)** | **Distilled + Static Quant (INT8)** | Strict SRAM/Flash budgets (tens of KB) require both structural parameter reduction (distilled student) and 8-bit integer arithmetic without floating-point unit reliance. |

---

## 6. Individual Project Milestone Checklist
Located in `project_milestone/`:
* `src/run_milestone.py`: Reproducible data pipeline (`seed=42`, train-only normalization statistics, untouched test split).
* `artifacts/baseline_fp32.pt`: Trained FP32 baseline model weights.
* `artifacts/metrics.json`: Logged accuracy, per-class recall, serialized byte size ($\le 5\text{ MB}$), and CPU `p50`/`p95` latency ($\le 50\text{ ms}$).
