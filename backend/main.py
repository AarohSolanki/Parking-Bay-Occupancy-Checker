"""FastAPI server for Parking Bay Occupancy Checker.

Provides:
- POST /api/classify-batch: strict per-file PIL validation + LAB-CLAHE + MobileNetV3 inference
- POST /api/classify-demo: runs the exact same validation & inference pipeline on demo_held_out_data/
- GET /api/health: service readiness check
- Static frontend served at / on port 8000
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any
import uuid

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.model import DEFAULT_WEIGHTS_PATH, ParkingBayPredictor
from backend.preprocessing import annotate_glare_warning, rgb_to_data_url

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
DEMO_DIR = PROJECT_ROOT / "demo_held_out_data"
MIN_DIMENSION_PX = 32

app = FastAPI(
    title="PS1: Parking Bay Occupancy Checker",
    version="1.0.0",
    description="Batch parking bay occupancy inference with LAB-CLAHE shadow normalization and glare routing.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_predictor: ParkingBayPredictor | None = None


def get_predictor() -> ParkingBayPredictor:
    """Lazy-load and cache the CPU MobileNetV3 predictor."""
    global _predictor
    if _predictor is None:
        _predictor = ParkingBayPredictor(weights_path=DEFAULT_WEIGHTS_PATH)
    return _predictor


def _validate_image_bytes(raw_bytes: bytes) -> Image.Image:
    """Strictly validate image magic bytes, decoding integrity, and minimum 32x32 size."""
    if not raw_bytes:
        raise ValueError("Empty file (0 bytes).")

    # Step 1: Verify header & stream integrity with PIL.Image.open() + .verify()
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img_check:
            img_format = img_check.format
            img_check.verify()
    except UnidentifiedImageError as exc:
        raise ValueError("Invalid or corrupted image file: unrecognized image magic bytes/header.") from exc
    except (OSError, SyntaxError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted image file ({exc}).") from exc

    if not img_format:
        raise ValueError("Unrecognized image format.")

    # Step 2: Re-open and decode pixels cleanly to catch truncated image payloads
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img_decode:
            img_decode.load()
            img_rgb = ImageOps.exif_transpose(img_decode).convert("RGB")
    except Exception as exc:
        raise ValueError(f"Corrupted image pixel stream ({exc}).") from exc

    width, height = img_rgb.size
    if width < MIN_DIMENSION_PX or height < MIN_DIMENSION_PX:
        raise ValueError(
            f"Image dimensions {width}x{height} px are below minimum {MIN_DIMENSION_PX}x{MIN_DIMENSION_PX} px."
        )

    return img_rgb


def _process_batch_entries(entries: list[tuple[str, bytes]]) -> dict[str, Any]:
    """Validate and classify an arbitrary list of (filename, raw_bytes) pairs."""
    predictor = get_predictor()
    items: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    totals = {"occupied": 0, "empty": 0, "uncertain": 0, "invalid": 0}

    for filename, raw_bytes in entries:
        safe_name = filename or "unnamed_file"
        try:
            pil_rgb = _validate_image_bytes(raw_bytes)
        except ValueError as err:
            totals["invalid"] += 1
            errors.append({"filename": safe_name, "reason": str(err)})
            continue

        rgb_arr = np.asarray(pil_rgb, dtype=np.uint8)
        result = predictor.predict_rgb(rgb_arr)

        display_rgb = (
            annotate_glare_warning(rgb_arr, text="Glare detected")
            if result["glare_warning"]
            else rgb_arr
        )

        label = result["label"]
        totals[label] += 1

        items.append(
            {
                "id": uuid.uuid4().hex[:12],
                "filename": safe_name,
                "label": label,
                "confidence": result["confidence"],
                "p_occupied": result["p_occupied"],
                "glare_warning": result["glare_warning"],
                "glare_ratio": result["glare_ratio"],
                "dimensions": f"{pil_rgb.width}x{pil_rgb.height}",
                "image_data_url": rgb_to_data_url(display_rgb),
                "preprocessed_data_url": rgb_to_data_url(result["enhanced_rgb"]),
            }
        )

    return {"totals": totals, "items": items, "errors": errors}


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Verify server readiness and model weight availability."""
    weights_ready = DEFAULT_WEIGHTS_PATH.exists()
    if weights_ready:
        get_predictor()
    return {
        "status": "ok" if weights_ready else "weights_missing",
        "weights_path": str(DEFAULT_WEIGHTS_PATH),
    }


@app.post("/api/classify-batch")
async def classify_batch(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    """Validate and classify a batch of uploaded parking bay snapshots."""
    entries: list[tuple[str, bytes]] = []
    for upload in files:
        raw_bytes = await upload.read()
        entries.append((upload.filename or "unnamed", raw_bytes))
    return _process_batch_entries(entries)


@app.post("/api/classify-demo")
def classify_demo_batch() -> dict[str, Any]:
    """Run the exact batch validation & classification pipeline on demo_held_out_data/."""
    if not DEMO_DIR.exists():
        return {
            "totals": {"occupied": 0, "empty": 0, "uncertain": 0, "invalid": 0},
            "items": [],
            "errors": [{"filename": "demo_held_out_data", "reason": "Demo directory not found."}],
        }

    entries: list[tuple[str, bytes]] = []
    for file_path in sorted(DEMO_DIR.iterdir()):
        if file_path.is_file():
            entries.append((file_path.name, file_path.read_bytes()))
    return _process_batch_entries(entries)


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
