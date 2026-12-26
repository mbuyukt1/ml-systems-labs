# Step 5: Project Hardening Report

## Identified Weakness
- Severe accuracy drop under blur (`radius=2`) and Gaussian noise (`sigma=0.2`), plus per-class error slices.

## Fix Applied
- Mixed clean and augmented batches (random noise, blur, brightness) during fine-tuning.

## Before vs. After
- Before: `{"clean": 0.564, "noise_0.2": 0.331, "blur_2": 0.1, "bright_0.5": 0.369, "bright_1.5": 0.625}`
- After:  `{"clean": 0.893, "noise_0.2": 0.796, "blur_2": 0.789, "bright_0.5": 0.835, "bright_1.5": 0.891}`
