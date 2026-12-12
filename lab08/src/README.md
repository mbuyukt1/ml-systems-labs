Lab 8: Quantization and Export

This report documents the implementation, execution, and evaluation of Lab 8 (Quantization and Export) on the Fashion-MNIST dataset (seed=73681), using local JSON/CSV/PNG logs under runs/ and model artifacts under checkpoints/.

Project Structure

lab08/
├── configs/
│   └── train.yaml
├── src/
│   ├── __init__.py
│   ├── model.py
│   ├── train.py
│   ├── exp_manual_quant.py
│   ├── exp_dynamic_quant.py
│   ├── exp_static_quant.py
│   ├── exp_onnx.py
│   └── exp_comparison.py
├── checkpoints/
└── runs/


Step 1: Manual Symmetric Quantization & Error Analysis

We quantized features.0.weight from OversizedCNN symmetrically with zero_point = 0 across 8-bit, 4-bit, and 2-bit widths using:

$$\text{scale} = \frac{\max(\vert{}w\vert{})}{q_{\max}}, \quad q_{\max} = 2^{b-1} - 1, \quad \hat{w} = \text{clamp}\!\left(\text{round}\!\left(\frac{w}{\text{scale}}\right), -q_{\max}, q_{\max}\right) \cdot \text{scale}$$

Bit Width

$q_{\min} / q_{\max}$

Zero-Point

Per-Tensor MSE

Per-Channel MSE

MSE Ratio (Channel / Tensor)

8-bit

-127 / 127

0

5.500921e-07

4.311680e-07

0.783811

4-bit

-7 / 7

0

1.827329e-04

1.343114e-04

0.735015

2-bit

-1 / 1

0

8.855078e-03

6.669563e-03

0.753235

Key Takeaways

Reducing bit width widens the quantization step size and increases reconstruction MSE sharply (from ~5.50e-7 at 8-bit to ~8.86e-3 at 2-bit per-tensor).

Per-channel scaling consistently achieves lower MSE (~21%–26.5% lower error) than per-tensor scaling because each output channel preserves its own dynamic range rather than letting high-magnitude channels coarsen smaller ones.

Step 2: Post-Training Dynamic Quantization

We applied post-training dynamic quantization (torch.qint8 on nn.Linear layers) to OversizedCNN on CPU and recorded the active backend (onednn in this environment; fbgemm for x86/Intel/AMD and qnnpack for ARM/Apple Silicon when available).

Variant

Backend

Test Acc

Checkpoint Size (MB)

Latency BS=1 (ms/sample)

Latency BS=128 (ms/sample)

fp32_baseline

fp32

0.9163

4.4911

2.28431

1.75592

dynamic_quant_int8

onednn

0.9163

2.1936

2.46716

1.59974

Key Takeaways

Test accuracy remained identical at 0.9163.

Checkpoint size dropped from 4.4911 MB to 2.1936 MB (~51.2% reduction).

Batch inference (BS=128) improved from 1.75592 ms to 1.59974 ms per sample, whereas single-sample (BS=1) latency saw slight runtime dynamic quantization overhead (2.28431 ms to 2.46716 ms).

Step 3: Post-Training Static Quantization (500 Calibration Images)

We calibrated static INT8 quantization (QuantStub / DeQuantStub around OversizedCNN with onednn qconfig) using 500 randomly sampled training images (seed=73681).

Variant

Backend

Calibration Samples

Test Acc

Checkpoint Size (MB)

Latency BS=1 (ms/sample)

Latency BS=128 (ms/sample)

fp32_baseline

fp32

0

0.9163

4.4911

2.09569

1.62810

static_quant_int8

onednn

500

0.9172

1.1522

1.82130

0.52189

Why the Calibration Subset Must Represent Real Data

Static quantization pre-computes activation scales and zero-points before inference from observed calibration distributions. A 500-image subset drawn from the real training distribution captures authentic activation ranges and feature patterns without distorting scale bounds; unrepresentative or noisy inputs can cause severe activation clipping or overly wide quantization step sizes that degrade accuracy.

Step 4: ONNX Export & ONNX Runtime Validation

We exported OversizedCNN via torch.onnx.export and evaluated numerical parity and inference latency in ONNX Runtime (CPUExecutionProvider) across the full test set:

Max Absolute Difference vs. PyTorch: 7.629395e-06 (passes < 1e-4 tolerance)

ONNX Runtime Test Accuracy: 0.9163 (matches PyTorch baseline)

Single-Sample Latency (BS=1): PyTorch 2.86364 ms vs. ONNX Runtime 1.38680 ms (~2.06x faster)

Batch Latency (BS=128): PyTorch 1.67731 ms vs. ONNX Runtime 1.06771 ms (~1.57x faster)

Export Note: During export, version conversion fallback kept the ONNX graph at opset 18 (oversized_baseline.onnx size reported as 0.0189 MB).

Step 5: Compression + Quantization Comparison & Deployment Targets

All seven variants were evaluated under identical CPU conditions (runs/step5_comparison/comparison_results.csv, comparison_results.json, and accuracy_vs_latency_and_size.png):

Variant

Test Acc

Size (MB)

Latency BS=1 (ms/sample)

Latency BS=128 (ms/sample)

Throughput BS=128 (samples/sec)

baseline

0.9163

4.4905

2.24209

2.41356

~414.33

pruned

0.8806

4.4904

3.88584

7.02760

~142.30

distilled

0.9048

0.3364

0.59373

0.13492

~7411.80

dynamic_quant

0.9163

2.1934

3.59309

1.48392

~673.89

static_quant

0.9172

1.1519

1.70586

0.47782

~2092.84

pruned_quant

0.8796

1.1519

2.00345

0.49592

~2016.45

distilled_quant

0.9037

0.0984

0.68735

0.05574

~17940.44

Target Deployment Recommendations

Cloud (static_quant or ONNX Runtime baseline / static_quant): Prioritizes high accuracy and high batch throughput (0.9172 accuracy and 0.47782 ms/sample at BS=128 for static_quant).

Edge (static_quant or distilled): Balances low memory footprint (1.1519 MB or 0.3364 MB), low latency, and high accuracy (0.9172 or 0.9048).

Mobile (distilled_quant): Delivers a compact 0.0984 MB checkpoint and 0.68735 ms BS=1 latency with 0.9037 accuracy under tight memory and battery budgets.

TinyML (distilled_quant): Best fits strict SRAM/flash constraints with the smallest serialized size (0.0984 MB) and compact StudentCNN (~100k parameters) quantized to INT8.

Step 6: Individual Project Milestone

For the individual project milestone (Turkish Cuisine Recognition: Classifying Traditional Dishes with a Lightweight CNN on Turkish Foods-25), stage the Lab 4 data pipeline, trained FP32 baseline checkpoint, and metrics.json in your project repository and commit:

git add <lab4_data_pipeline_path> <baseline_model_path> metrics.json
git commit -m "Lab 8 milestone: add Lab 4 data pipeline, baseline model, and metrics.json"


Reproducibility Commands

python -u -m src.exp_manual_quant
python -u -m src.exp_dynamic_quant
python -u -m src.exp_static_quant
python -u -m src.exp_onnx
python -u -m src.exp_comparison
