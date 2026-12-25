import numpy as np
import pytest

from app.model_utils import (
    FASHION_MEAN,
    FASHION_STD,
    preprocess_raw_image,
    validate_normalized_tensor_input,
)


def test_preprocess_raw_image_uint8_scale():
    raw = np.full((28, 28), 255.0, dtype=np.float32)
    tensor_np = preprocess_raw_image(raw)
    assert tensor_np.shape == (1, 1, 28, 28)
    assert tensor_np.dtype == np.float32
    expected = (1.0 - FASHION_MEAN) / FASHION_STD
    assert np.allclose(tensor_np, expected, atol=1e-5)


def test_preprocess_raw_image_rejects_bad_shape():
    bad = np.zeros((14, 14), dtype=np.float32)
    with pytest.raises(ValueError, match="Expected shape"):
        preprocess_raw_image(bad)


def test_validate_normalized_tensor_rejects_nan_and_out_of_range():
    nan_img = [[0.0] * 28 for _ in range(28)]
    nan_img[0][0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        validate_normalized_tensor_input(nan_img)

    out_of_range_img = [[50.0] * 28 for _ in range(28)]
    with pytest.raises(ValueError, match="out of expected normalized range"):
        validate_normalized_tensor_input(out_of_range_img)