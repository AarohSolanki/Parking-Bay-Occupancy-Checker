"""Lightweight MobileNetV3-Small classifier and CPU inference wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

from backend.preprocessing import (
    MODEL_INPUT_SIZE,
    PreprocessResult,
    preprocess_bay_image,
)

OCCUPIED_THRESHOLD = 0.75
EMPTY_THRESHOLD = 0.25
GLARE_BORDERLINE_LOW = 0.12
GLARE_BORDERLINE_HIGH = 0.88

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "bay_classifier.pth"


def build_mobilenet_v3_small(pretrained: bool = False) -> nn.Module:
    """Construct a MobileNetV3-Small binary classifier outputting a single logit."""
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    net = models.mobilenet_v3_small(weights=weights)
    in_features = net.classifier[-1].in_features
    net.classifier[-1] = nn.Linear(in_features, 1)
    return net


def rgb_to_tensor(rgb_image: np.ndarray) -> torch.Tensor:
    """Convert uint8 RGB image (H, W, 3) into a normalized CHW float32 tensor."""
    arr = rgb_image.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(chw)


def decide_label(
    p_occupied: float,
    glare_exceeds_threshold: bool,
) -> tuple[str, bool]:
    """Map P(occupied) and glare flags to final label and glare_warning flag."""
    if p_occupied >= OCCUPIED_THRESHOLD:
        label = "occupied"
    elif p_occupied <= EMPTY_THRESHOLD:
        label = "empty"
    else:
        label = "uncertain"

    borderline_under_glare = GLARE_BORDERLINE_LOW <= p_occupied <= GLARE_BORDERLINE_HIGH
    glare_warning = bool(glare_exceeds_threshold and borderline_under_glare)
    if glare_warning:
        label = "uncertain"

    return label, glare_warning


class ParkingBayPredictor:
    """CPU inference engine combining LAB-CLAHE preprocessing and MobileNetV3-Small."""

    def __init__(self, weights_path: Path | str = DEFAULT_WEIGHTS_PATH) -> None:
        self.weights_path = Path(weights_path)
        self.device = torch.device("cpu")
        self.model = build_mobilenet_v3_small(pretrained=False)

        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at {self.weights_path}. "
                "Run `python -m backend.train_and_eval` first."
            )

        checkpoint = torch.load(self.weights_path, map_location=self.device, weights_only=True)
        state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    def predict_rgb(self, rgb_image: np.ndarray) -> dict[str, Any]:
        """Preprocess an RGB crop and classify it as occupied, empty, or uncertain."""
        prep: PreprocessResult = preprocess_bay_image(rgb_image, target_size=MODEL_INPUT_SIZE)
        tensor = rgb_to_tensor(prep.enhanced_rgb).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            logit = self.model(tensor).squeeze()
            p_occupied = float(torch.sigmoid(logit).item())

        label, glare_warning = decide_label(p_occupied, prep.glare_exceeds_threshold)
        confidence = float(max(p_occupied, 1.0 - p_occupied))

        return {
            "label": label,
            "confidence": round(confidence, 4),
            "p_occupied": round(p_occupied, 4),
            "glare_warning": glare_warning,
            "glare_ratio": round(prep.glare_ratio, 4),
            "mean_lightness": round(prep.mean_lightness, 2),
            "enhanced_rgb": prep.enhanced_rgb,
        }
