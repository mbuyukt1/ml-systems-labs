from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.corruptions import (
    add_gaussian_noise,
    adjust_brightness,
    apply_box_blur,
)


def _assert_valid_tensor(out: torch.Tensor, expected_shape: tuple[int, ...]) -> None:
    assert out.shape == expected_shape
    assert torch.isfinite(out).all()
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0


def test_corruptions_shapes_and_range():
    x = torch.rand(2, 1, 28, 28)

    _assert_valid_tensor(add_gaussian_noise(x, sigma=0.2), x.shape)
    _assert_valid_tensor(apply_box_blur(x, radius=2), x.shape)
    _assert_valid_tensor(adjust_brightness(x, factor=0.5), x.shape)
    _assert_valid_tensor(adjust_brightness(x, factor=1.5), x.shape)