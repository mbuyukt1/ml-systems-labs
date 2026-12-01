# Lab 08 Report — Quantization, ONNX Export & Individual Project Milestone

**Student:** Miray Büyüktepe  
**Student ID:** 73681  
**Course:** Machine Learning / AI Systems  
**Project continuity:** Lab 06 — Recognizing Handwritten Digits (MNIST)

## Scope and reproducibility note

This lab continues the Lab 06 project: a compact two-convolution-layer CNN classifying MNIST digits (0–9). The source code in this package implements all six Lab 08 requirements. Numerical results are deliberately **not fabricated**: the `outputs/` and `project_milestone/artifacts/` directories are populated only after the pipeline is run on a machine with the listed dependencies and MNIST data available. The generated JSON files are the authoritative evidence for measured accuracy, latency, model size, and ONNX agreement.

## 1. Manual weight quantization — 8-bit, 4-bit, 2-bit [20]

The script selects the trained model's `conv2.weight` tensor (shape `[32, 16, 3, 3]`) and applies symmetric uniform quantization with zero-point 0:

- \(q_{\max}=2^{b-1}-1\), \(q_{\min}=-q_{\max}\)
- \(s=\max(|W|)/q_{\max}\)
- \(W_q=\operatorname{clip}(\operatorname{round}(W/s),q_{\min},q_{\max})\)
- \(\hat W=W_qs\)
- \(\mathrm{MSE}=\operatorname{mean}((W-\hat W)^2)\)

The experiment is repeated at 8, 4, and 2 bits for both per-tensor and per-output-channel scales. The per-channel method calculates an independent scale for each output filter (axis 0). Exact scales, sample values, MSE, SQNR, and per-channel MSE reduction are written to `outputs/task1_manual_quant.json`.

The 4-bit and 2-bit experiments are simulated in an `int8` NumPy container but restricted to the corresponding signed quantization ranges; this is a numerical quantization analysis, not a claim that the resulting NumPy arrays are physically packed 4-bit/2-bit tensors.

## 2. Post-training dynamic quantization [20]

`src/run_all.py` applies PyTorch dynamic quantization to `nn.Linear` layers using signed INT8 weights. The backend is selected from the available PyTorch quantization engines: `fbgemm` is preferred for x86 CPUs (including typical Intel/AMD systems), while `qnnpack` is selected for ARM/Apple Silicon when supported. The actual selected backend and environment are recorded in `outputs/lab08_full_results.json`.

The report records test accuracy, per-class recall, serialized state-dictionary size in bytes, and single-sample CPU p50/p95 latency. Dynamic quantization primarily targets the fully connected layers; it does not mean every convolution is quantized.

## 3. Post-training static quantization [20]

Static quantization is prepared with a backend-specific default qconfig. The model fuses Conv2d+ReLU and Linear+ReLU pairs, then calibrates observers on **500 randomly selected images from the training subset**, using a fixed seed. The test set is not used for calibration.

Calibration data should represent the real deployment distribution because static quantization fixes activation scales and zero-points from observed activation ranges. A non-representative subset can produce ranges that are too narrow (causing clipping) or too wide (wasting quantization levels and increasing rounding error). Results are recorded in `outputs/lab08_full_results.json`.

## 4. ONNX export and numerical validation [20]

The FP32 baseline is exported with `torch.onnx.export` (opset 17), checked with `onnx.checker`, and executed using ONNX Runtime's CPU execution provider. PyTorch and ONNX Runtime outputs are compared on the same normalized single test image. The acceptance check is:

\[
\max_i |y_{\mathrm{PyTorch},i}-y_{\mathrm{ONNX},i}| < 10^{-4}
\]

The measured maximum absolute difference, pass/fail flag, ONNX file size, and ONNX Runtime p50/p95 latency are written to `outputs/lab08_full_results.json`. A successful export and threshold pass must be confirmed from that generated file; it is not assumed in advance.

## 5. Compression variants and deployment choice [20]

The code evaluates the required seven variants on the same held-out MNIST test set:

1. Baseline FP32
2. 40% unstructured L1-pruned model (followed by two fine-tuning epochs)
3. Distilled compact student model
4. Dynamic INT8 quantization
5. Static INT8 quantization
6. Pruned + static quantization
7. Distilled + static quantization

The benchmark table contains test accuracy, serialized size (bytes and KB), and CPU p50/p95 latency. `outputs/accuracy_vs_latency_size.png` plots accuracy against latency and model size. The source code generates `outputs/lab08_full_results.json` with the measurements.

Deployment selection must be made from the measured table, not assumed in advance. The intended trade-offs are:
- **Cloud:** FP32 or ONNX FP32 when accuracy and throughput dominate and resources are ample.
- **Edge:** static INT8 when the measured accuracy/latency/size trade-off is acceptable on the target CPU.
- **Mobile:** static INT8, subject to runtime and hardware support on the target device.
- **TinyML:** the smallest distilled + quantized candidate is a starting point only; it must additionally be validated against the target MCU's operator support, flash, and SRAM limits. A desktop PyTorch result alone does not establish TinyML deployability.

## 6. Individual project milestone [15]

This is the Lab 06 project continued, not a new project. The milestone uses MNIST with a fixed-seed train/validation split (55,000/5,000 from the 60,000 training images) and the untouched 10,000-image test set. Normalization mean and standard deviation are computed only from the training subset. The compact CNN is trained in FP32.

The generated `project_milestone/artifacts/` directory contains:
- `baseline_fp32.pt` — trained baseline state dictionary
- `metrics.json` — data split/normalization metadata, environment/backend, test accuracy, per-class recall, confusion matrix, serialized size in bytes, p50/p95 CPU latency, and checks for the Lab 06 proposal's 5 MB and 50 ms constraints.

The script benchmarks a real normalized test image after warm-up, rather than random noise. The milestone artifacts are generated by running the script; they are not included as precomputed measurements in this source-only package.

## Execution and submission checklist

From the project root:

```bash
python -m pip install -r requirements.txt
python src/run_all.py
```

The full run downloads MNIST if it is not already present and requires `onnx` and `onnxruntime`. For the standalone project milestone only:

```bash
python project_milestone/src/run_milestone.py
```

Before submission, verify that the generated files exist and inspect their actual values:

- [ ] `outputs/task1_manual_quant.json`
- [ ] `outputs/baseline_mnist.onnx`
- [ ] `outputs/lab08_full_results.json`
- [ ] `outputs/accuracy_vs_latency_size.png`
- [ ] `project_milestone/artifacts/baseline_fp32.pt`
- [ ] `project_milestone/artifacts/metrics.json`
- [ ] Commit the Lab 4 data pipeline, trained baseline, and `metrics.json` to the course Git repository as required by the lab instructions.

**Important:** this ZIP contains the implementation and report, not a Git commit. A ZIP archive cannot prove that the required Git commit was made. The actual run and commit must be completed in the student's environment.
