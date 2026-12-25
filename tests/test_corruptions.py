from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.corruptions import apply_corruption


def test_apply_corruption_shapes_and_range():
    x = torch.rand(2, 1, 28, 28)
    for name in ("clean", "noise_0.2", "blur_2", "bright_0.5", "bright_1.5"):
        out = apply_corruption(x, name)
        assert out.shape == x.shape
        assert torch.isfinite(out).all()
        assert float(out.min()) >= 0.0
        assert float(out.max()) <= 1.0