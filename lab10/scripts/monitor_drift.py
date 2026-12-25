from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
from scipy.stats import ks_2samp
from torchvision import datasets, transforms

from app.model_utils import FASHION_MEAN, FASHION_STD


def compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10, eps: float = 1e-6) -> float:
    """Computes Population Stability Index (PSI) between two 1D distributions."""
    ref_flat = np.asarray(reference, dtype=np.float64).ravel()
    cur_flat = np.asarray(current, dtype=np.float64).ravel()

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.quantile(ref_flat, quantiles)
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0

    ref_hist, _ = np.histogram(ref_flat, bins=edges)
    cur_hist, _ = np.histogram(cur_flat, bins=edges)

    ref_pct = np.clip(ref_hist / max(len(ref_flat), 1), eps, None)
    cur_pct = np.clip(cur_hist / max(len(cur_flat), 1), eps, None)

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(psi)


def load_reference_samples(n_samples: int = 2000, seed: int = 42) -> np.ndarray:
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((FASHION_MEAN,), (FASHION_STD,)),
    ])
    ds = datasets.FashionMNIST(root="data", train=True, download=True, transform=tfm)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=min(n_samples, len(ds)), replace=False)
    imgs = np.stack([ds[int(i)][0].numpy().squeeze(0) for i in idx], axis=0)
    return imgs.reshape(len(imgs), -1).mean(axis=1)


def load_request_logs(log_path: Path) -> list[dict]:
    if not log_path.exists():
        return []
    rows = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def evaluate_retraining_policy(
    daily_drift_alerts: list[bool],
    baseline_accuracy: float,
    current_accuracy: float,
) -> dict:
    """Policy: drift alert for 3 consecutive days OR accuracy drop > 5%."""
    consecutive_days = 0
    max_consecutive = 0
    for alerted in daily_drift_alerts:
        if alerted:
            consecutive_days += 1
            max_consecutive = max(max_consecutive, consecutive_days)
        else:
            consecutive_days = 0

    acc_drop = baseline_accuracy - current_accuracy
    drift_trigger = max_consecutive >= 3
    acc_trigger = acc_drop > 0.05

    reasons = []
    if drift_trigger:
        reasons.append(f"Drift alert for {max_consecutive} consecutive days (>= 3)")
    if acc_trigger:
        reasons.append(f"Accuracy drop {acc_drop:.4f} (> 0.05)")

    return {
        "retrain_triggered": bool(drift_trigger or acc_trigger),
        "drift_trigger": drift_trigger,
        "accuracy_trigger": acc_trigger,
        "max_consecutive_drift_days": max_consecutive,
        "baseline_accuracy": round(baseline_accuracy, 4),
        "current_accuracy": round(current_accuracy, 4),
        "accuracy_drop": round(acc_drop, 4),
        "reasons": reasons,
    }


def main() -> None:
    rng = np.random.default_rng(42)
    ref_means = load_reference_samples(n_samples=2000, seed=42)

    req_log_path = Path("logs/requests.jsonl")
    req_rows = load_request_logs(req_log_path)

    # Baseline / no-drift sample (centered near reference distribution)
    no_drift_means = ref_means[rng.choice(len(ref_means), size=256, replace=False)]

    # Simulated drift: shift inputs by +1.25 in normalized space and add variance
    shifted_means = no_drift_means * 1.35 + 1.25 + rng.normal(0.0, 0.25, size=len(no_drift_means))

    scenarios = {
        "no_drift_baseline": no_drift_means,
        "shifted_drift_simulation": shifted_means,
    }

    report_scenarios = {}
    alerts_log_path = Path("logs/drift_alerts.jsonl")
    alerts_log_path.parent.mkdir(parents=True, exist_ok=True)

    for name, cur_vals in scenarios.items():
        ks_stat, p_val = ks_2samp(ref_means, cur_vals)
        psi_val = compute_psi(ref_means, cur_vals, bins=10)
        alert = bool((p_val < 0.01) or (psi_val > 0.2))

        entry = {
            "time": datetime.now(timezone.utc).isoformat(),
            "scenario": name,
            "samples": int(len(cur_vals)),
            "ks_stat": round(float(ks_stat), 5),
            "ks_p_value": float(p_val),
            "psi": round(float(psi_val), 5),
            "alert": alert,
            "threshold_rule": "p < 0.01 OR PSI > 0.2",
        }
        report_scenarios[name] = entry

        if alert:
            with alerts_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

        print(
            f"[{name}] KS={entry['ks_stat']:.4f} (p={entry['ks_p_value']:.3e}) | "
            f"PSI={entry['psi']:.4f} | ALERT={alert}"
        )

    # Example 3-day consecutive alert simulation + accuracy drop check
    policy_drift_3d = evaluate_retraining_policy(
        daily_drift_alerts=[True, True, True],
        baseline_accuracy=0.9110,
        current_accuracy=0.9050,
    )
    policy_acc_drop = evaluate_retraining_policy(
        daily_drift_alerts=[True, False, False],
        baseline_accuracy=0.9110,
        current_accuracy=0.8400,
    )

    hidden_technical_debt = [
        {
            "source": "Training-Serving Skew & Preprocessing Drift",
            "description": (
                "Normalization constants, input scaling assumptions, or dependency versions can diverge "
                "between offline training/Lab 8 scripts and online FastAPI serving, silently degrading "
                "predictions without HTTP 5xx errors."
            ),
        },
        {
            "source": "Delayed Ground-Truth Labels & Unmonitored CPU Contention",
            "description": (
                "Production labels rarely arrive immediately, so drift proxies (KS/PSI) must substitute "
                "for accuracy; meanwhile thread contention, cache pressure, and background load can "
                "inflate tail latency unless tracked alongside request logs."
            ),
        },
    ]

    full_report = {
        "requests_logged_count": len(req_rows),
        "request_log_path": str(req_log_path),
        "drift_alerts_log_path": str(alerts_log_path),
        "scenarios": report_scenarios,
        "retraining_policy": {
            "rule": "drift alert for 3 consecutive days OR accuracy drop > 5%",
            "example_3_day_drift": policy_drift_3d,
            "example_accuracy_drop": policy_acc_drop,
        },
        "hidden_technical_debt": hidden_technical_debt,
    }

    out_dir = Path("runs/step6_monitoring")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "drift_report.json"
    report_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    print(f"[LOGGED REQUESTS] {len(req_rows)} entries in {req_log_path}")
    print(f"[POLICY 3D DRIFT] triggered={policy_drift_3d['retrain_triggered']}")
    print(f"[POLICY ACC DROP] triggered={policy_acc_drop['retraining_policy'] if 'retraining_policy' in policy_acc_drop else policy_acc_drop['retrain_triggered']}")
    print(f"[SAVED] {report_path} & {alerts_log_path}")


if __name__ == "__main__":
    main()