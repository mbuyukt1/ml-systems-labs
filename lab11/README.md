# Lab 11: Robust, Secure, and Responsible AI

This repository contains the implementation, evaluation scripts, unit tests, and generated reports for **Lab 11**, covering corruption robustness, adversarial attacks (FGSM), fairness evaluation, model documentation, targeted project hardening, and INT8 bit-flip sensitivity analysis.

## Repository Structure

```text
lab11/
├── configs/
│   └── config.yaml
├── reports/
│   └── lab11_notes.md
├── runs/
│   ├── step1_corruptions/
│   │   ├── corruption_results.json
│   │   └── robustness_curves.png
│   ├── step2_fgsm/
│   │   ├── fgsm_tradeoff.json
│   │   └── fgsm_curves.png
│   ├── step3_fairness/
│   │   └── fairness_report.json
│   ├── step5_hardening/
│   │   ├── error_slices.json
│   │   └── hardening_report.md
│   └── stretch_bit_flips/
│       └── bit_flip_results.json
├── scripts/
│   ├── run_corruptions.py
│   ├── run_fgsm.py
│   ├── run_fairness.py
│   ├── run_hardening.py
│   └── run_bit_flips.py
├── src/
│   ├── __init__.py
│   ├── corruptions.py
│   ├── fgsm.py
│   ├── fairness.py
│   ├── project_hardening.py
│   └── bit_flips.py
├── tests/
│   ├── test_corruptions.py
│   ├── test_fgsm.py
│   └── test_fairness.py
├── .gitignore
├── model_card.md
└── README.md
```

## Components

1. **Step 1 — Corruption Robustness** (`src/corruptions.py`, `scripts/run_corruptions.py`)  
   Evaluates `FashionCNN` under Gaussian noise, box blur, and brightness variations. Outputs results and plots to `runs/step1_corruptions/`.

2. **Step 2 — FGSM & Adversarial Training** (`src/fgsm.py`, `scripts/run_fgsm.py`)  
   Measures clean vs. robust accuracy trade-offs under Fast Gradient Sign Method (FGSM) attacks and evaluates adversarial training. Outputs results to `runs/step2_fgsm/`.

3. **Step 3 — Fairness Evaluation** (`src/fairness.py`, `scripts/run_fairness.py`)  
   Evaluates the UCI Adult dataset across demographic subgroups (`sex`, `race`) using group accuracy, positive rate, TPR, FPR, demographic parity, and equalized odds disparities with sample reweighting mitigation. Outputs results to `runs/step3_fairness/fairness_report.json`.

4. **Step 4 — Model Card** (`model_card.md`)  
   Documents intended use, datasets, evaluation metrics, known limitations, and ethical considerations.

5. **Step 5 — Project Hardening** (`src/project_hardening.py`, `scripts/run_hardening.py`)  
   Extracts per-class error slices and high-loss samples, then fine-tunes with augmented batches to improve clean and corrupted robustness. Outputs results to `runs/step5_hardening/`.

6. **Step 6 (Stretch) — INT8 Bit-Flip Sensitivity** (`src/bit_flips.py`, `scripts/run_bit_flips.py`)  
   Simulates INT8 quantization and random single-bit flips across bit positions `0–7` to analyze weight fault sensitivity. Outputs results to `runs/stretch_bit_flips/bit_flip_results.json`.

## Key Results

### Step 5: Hardening (Before vs. After)

| Metric | Before | After |
| --- | ---: | ---: |
| Overall Clean Accuracy | 0.564 | 0.893 |
| Gaussian Noise (`sigma=0.2`) | 0.331 | 0.796 |
| Box Blur (`radius=2`) | 0.100 | 0.789 |
| Brightness (`factor=0.5`) | 0.369 | 0.835 |
| Brightness (`factor=1.5`) | 0.625 | 0.891 |
| Worst Class Accuracy | Class `4` (0.043) | Class `2` (0.784) |

### Step 6 (Stretch): INT8 Bit-Flip Sensitivity

- **FP32 clean accuracy:** `0.564`
- **INT8 quantized accuracy:** `0.565`
- **Most harmful bit:** Bit `7` (sign bit), reducing mean accuracy to `0.403` (`0.162` drop vs. quantized baseline)
- **Bits `0–6`:** Negligible impact under `32` flips per trial (`3` trials per bit)

## Running the Project

```powershell
# Run individual lab steps
python scripts/run_corruptions.py
python scripts/run_fgsm.py
python scripts/run_fairness.py
python scripts/run_hardening.py
python scripts/run_bit_flips.py

# Run unit tests
python -m pytest -v
```

## Tests

All unit tests pass (`3 passed`):
- `tests/test_corruptions.py::test_corruptions_shapes_and_range`
- `tests/test_fairness.py::test_compute_group_metrics_basic`
- `tests/test_fgsm.py::test_fgsm_attack_linf_bound`

## Notes

- Raw datasets (`data/`), Python caches (`__pycache__/`), `.pytest_cache/`, and local virtual environments (`.venv/`) are excluded via `.gitignore`.