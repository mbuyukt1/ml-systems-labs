from pydantic import BaseModel, Field

FASHION_CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


class PredictRequest(BaseModel):
    image: list[list[float]] = Field(
        ...,
        description="28x28 grayscale float32 normalized image",
    )


class PredictResponse(BaseModel):
    predicted_class: int = Field(..., ge=0, le=9)
    class_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: list[float] = Field(..., min_length=10, max_length=10)
    latency_ms: float = Field(..., ge=0.0)