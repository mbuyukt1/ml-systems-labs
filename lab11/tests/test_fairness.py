from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.fairness import compute_group_metrics


def test_compute_group_metrics_basic():
    y_true = np.array([1, 0, 1, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 1, 0, 0])
    groups = np.array(["A", "A", "A", "B", "B", "B"])
    metrics = compute_group_metrics(y_true, y_pred, groups)
    assert "A" in metrics and "B" in metrics
    for group in ("A", "B"):
        g = metrics[group]
        assert g["count"] == 3
        for key in ("accuracy", "positive_rate", "tpr", "fpr"):
            assert 0.0 <= g[key] <= 1.0