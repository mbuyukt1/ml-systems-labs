from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FASHION_MEAN = 0.2860
FASHION_STD = 0.3530


class FashionCNN(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def preprocess_raw_image(raw_img: np.ndarray) -> np.ndarray:
    """Converts a 28x28 grayscale image (0..255 or 0..1) into normalized float32 (1, 1, 28, 28)."""
    arr = np.asarray(raw_img, dtype=np.float32)
    if arr.shape != (28, 28):
        raise ValueError(f"Expected shape (28, 28), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Input image contains NaN or Inf values")
    if arr.max() > 1.0:
        arr = arr / 255.0
    norm = (arr - FASHION_MEAN) / FASHION_STD
    return norm.astype(np.float32)[None, None, :, :]


def validate_normalized_tensor_input(image_2d: list[list[float]]) -> torch.Tensor:
    """Validates a 28x28 normalized float32 input and returns tensor of shape (1, 1, 28, 28)."""
    try:
        arr = np.asarray(image_2d, dtype=np.float32)
    except Exception as exc:
        raise ValueError(f"Invalid numeric array: {exc}") from exc

    if arr.shape != (28, 28):
        raise ValueError(f"Invalid input shape {arr.shape}; expected (28, 28)")

    if not np.isfinite(arr).all():
        raise ValueError("Input contains non-finite values (NaN or Inf)")

    # Normalized Fashion-MNIST values typically lie roughly within [-2.5, 5.0]
    min_allowed = (0.0 - FASHION_MEAN) / FASHION_STD - 1.5
    max_allowed = (1.0 - FASHION_MEAN) / FASHION_STD + 1.5
    if float(arr.min()) < min_allowed or float(arr.max()) > max_allowed:
        raise ValueError(
            f"Input values out of expected normalized range [{min_allowed:.2f}, {max_allowed:.2f}]; "
            f"got [{float(arr.min()):.2f}, {float(arr.max()):.2f}]"
        )

    tensor = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    return tensor


def load_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    model = FashionCNN(num_classes=10).to(device)
    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if isinstance(state, dict) and "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"])
        elif isinstance(state, dict) and "state_dict" in state:
            model.load_state_dict(state["state_dict"])
        else:
            model.load_state_dict(state)
    model.eval()
    return model


def predict_probs(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    with torch.inference_mode():
        logits = model(x)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
    return probs.astype(np.float32)