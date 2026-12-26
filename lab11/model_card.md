# Model Card — FashionCNN & Adult Income Baseline (Lab 11)

## Intended Use
- **Primary models:** `FashionCNN` (image classification on Fashion-MNIST / Lab 10 deployment baseline) and `LogisticRegression` (tabular binary classification on Adult income for fairness evaluation).
- **Out-of-scope:** High-stakes medical, legal, credit, or employment decisions without human-in-the-loop review and domain validation.

## Data
- **Vision evaluation:** Fashion-MNIST test subset (`1000` samples, `[0, 1]` tensor scale) with synthetic corruptions (Gaussian noise, blur, brightness) and FGSM perturbations.
- **Tabular fairness evaluation:** UCI Adult dataset (`sex` and `race` used strictly for evaluation; `sex` used for sample reweighting mitigation).

## Metrics
- **Robustness (Step 1):** Clean accuracy `0.564`; Gaussian noise (`sigma=0.2`) `0.329`, blur (`radius=2`) `0.100`, brightness (`0.5`–`1.5`) `0.369`–`0.625`.
- **Adversarial trade-off (Step 2):** Baseline FGSM accuracy drops from `0.480` (`eps=0.01`) to `0.158` (`eps=0.1`); adversarial training (`eps=0.03`, 50/50 mix) raises clean accuracy to `0.862` and `eps=0.1` accuracy to `0.332`.
- **Fairness (Step 3):** Overall accuracy `0.8369` -> `0.8305`; `sex` DP diff `0.1867` -> `0.0955` and EO diff `0.1704` -> `0.0750`, while `race` EO diff rises from `0.2275` to `0.2856`.

## Limitations
- Input normalization mismatch (`[0, 1]` vs. training preprocessing) depressed baseline clean accuracy on `FashionCNN`.
- Single-attribute reweighting on `sex` does not guarantee fairness across `race` or intersectional slices.
- `LogisticRegression` emitted a convergence warning at `max_iter=1000` without feature scaling.

## Ethical Considerations
- Sensitive attributes must remain separated from training features where legally/policy restricted, and mitigation trade-offs across subgroups should be audited before release.