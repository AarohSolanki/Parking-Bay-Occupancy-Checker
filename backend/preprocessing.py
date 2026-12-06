"""Computer vision preprocessing for parking bay crops.

Implements LAB color space conversion, CLAHE contrast normalization on the
Lightness channel to flatten harsh shadow boundaries while preserving vehicle
structural edges, and specular glare detection.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io

import cv2
import numpy as np
from PIL import Image


GLARE_LIGHTNESS_THRESHOLD = 240
GLARE_SATURATION_THRESHOLD = 45
GLARE_RATIO_THRESHOLD = 0.30
MODEL_INPUT_SIZE = (128, 128)


@dataclass(frozen=True)
class PreprocessResult:
    """Container for LAB-CLAHE preprocessed bay image and lighting metrics."""

    enhanced_rgb: np.ndarray
    glare_ratio: float
    glare_exceeds_threshold: bool
    mean_lightness: float
    lightness_std: float


def resize_rgb(rgb_image: np.ndarray, size: tuple[int, int] = MODEL_INPUT_SIZE) -> np.ndarray:
    """Resize an RGB image to target (width, height) using appropriate interpolation."""
    h, w = rgb_image.shape[:2]
    target_w, target_h = size
    if (w, h) == (target_w, target_h):
        return rgb_image
    interp = cv2.INTER_AREA if (w > target_w or h > target_h) else cv2.INTER_LINEAR
    return cv2.resize(rgb_image, (target_w, target_h), interpolation=interp)


def preprocess_bay_image(
    rgb_image: np.ndarray,
    target_size: tuple[int, int] = MODEL_INPUT_SIZE,
) -> PreprocessResult:
    """Normalize lighting via LAB-CLAHE and compute specular glare ratio.

    Steps:
        1. Resize crop to standard inference dimensions.
        2. Convert RGB -> CIE LAB and HSV.
        3. Detect specular glare pixels where L > 240 and HSV saturation < 45.
        4. Apply CLAHE (clipLimit=2.0, tileGridSize=(4, 4)) to the L channel.
        5. Merge enhanced L with original a/b chrominance and convert back to RGB.
    """
    resized = resize_rgb(rgb_image, target_size)

    lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
    s_channel = hsv[:, :, 1]

    glare_mask = (l_channel > GLARE_LIGHTNESS_THRESHOLD) & (
        s_channel < GLARE_SATURATION_THRESHOLD
    )
    glare_ratio = float(np.mean(glare_mask))
    mean_lightness = float(np.mean(l_channel))
    lightness_std = float(np.std(l_channel))

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    l_clahe = clahe.apply(l_channel)

    lab_clahe = cv2.merge((l_clahe, a_channel, b_channel))
    enhanced_rgb = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)

    return PreprocessResult(
        enhanced_rgb=enhanced_rgb,
        glare_ratio=glare_ratio,
        glare_exceeds_threshold=glare_ratio > GLARE_RATIO_THRESHOLD,
        mean_lightness=mean_lightness,
        lightness_std=lightness_std,
    )


def annotate_glare_warning(rgb_image: np.ndarray, text: str = "Glare detected") -> np.ndarray:
    """Draw a high-contrast amber warning banner onto a copy of an RGB image."""
    annotated = rgb_image.copy()
    h, w = annotated.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.36, min(0.65, w / 260.0))
    thickness = 1 if w < 180 else 2
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)

    pad_x = max(5, w // 32)
    pad_y = max(4, h // 32)
    box_w = min(w - 4, text_w + pad_x * 2)
    box_h = min(h - 4, text_h + baseline + pad_y * 2)

    cv2.rectangle(annotated, (4, 4), (4 + box_w, 4 + box_h), (217, 119, 6), thickness=-1)
    cv2.rectangle(annotated, (4, 4), (4 + box_w, 4 + box_h), (254, 243, 199), thickness=1)
    cv2.putText(
        annotated,
        text,
        (4 + pad_x, 4 + pad_y + text_h),
        font,
        scale,
        (255, 255, 255),
        thickness,
        lineType=cv2.LINE_AA,
    )
    return annotated


def rgb_to_data_url(rgb_image: np.ndarray, max_dim: int = 256) -> str:
    """Encode an RGB numpy array into a base64 JPEG data URL for UI display."""
    h, w = rgb_image.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        new_size = (max(32, int(round(w * scale))), max(32, int(round(h * scale))))
        rgb_image = cv2.resize(rgb_image, new_size, interpolation=cv2.INTER_AREA)

    pil_img = Image.fromarray(rgb_image, mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=88)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"
