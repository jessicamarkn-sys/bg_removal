"""
API routes for background removal.

Routes are designed for dependency injection:
- `main.py` initializes `BackgroundRemovalPipeline` and stores it on `app.state`.
- `get_pipeline()` below is a stub that will be overridden in `main.py`.
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile

from app.config import get_settings
from app.utils.image_utils import (
    image_to_base64,
    load_image_from_bytes,
    resize_if_needed,
)

router = APIRouter()


def get_pipeline():
    """Dependency - returns pipeline from app.state (overridden in main.py)."""

    raise RuntimeError("Pipeline not initialized")


def _parse_hex_color(value: str) -> tuple[int, int, int]:
    """Parse a hex color like '#RRGGBB' or 'RRGGBB' into an RGB tuple."""

    v = (value or "").strip().lstrip("#")
    if len(v) != 6:
        raise ValueError("bg_color must be a 6-digit hex string (e.g. #RRGGBB)")
    r = int(v[0:2], 16)
    g = int(v[2:4], 16)
    b = int(v[4:6], 16)
    return (r, g, b)


def _parse_bool(value: Any) -> bool:
    """Parse common boolean-like form values."""

    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _quality_norm(quality: str) -> str:
    q = (quality or "").lower().strip()
    if q not in {"fast", "balanced", "maximum"}:
        raise HTTPException(
            status_code=400,
            detail="quality must be fast|balanced|maximum",
        )
    return q


def _format_metadata(result: dict[str, Any]) -> dict[str, Any]:
    """Convert pipeline result into the frontend-compatible metadata shape."""

    return {
        "total_time": float(result.get("total_time", 0.0)),
        "confidence": float(result.get("confidence", 0.0)),
        "used_matting": bool(result.get("used_matting", False)),
        "timings": dict(result.get("timings", {})),
        "original_size": list(result.get("original_size", (0, 0))),
    }


@router.get("/api/health")
async def health(request: Request) -> dict[str, Any]:
    """Health check (including model loaded status)."""

    pipeline = getattr(request.app.state, "pipeline", None)

    model_loaded = False
    segmentation_mode: str | None = None
    device = "cpu"
    gpu_name = None
    gpu_memory_used = None
    gpu_memory_total = None

    if pipeline is not None:
        try:
            segmenter_model = getattr(pipeline.segmenter, "model", None)
            model_loaded = segmenter_model is not None
            device = str(getattr(pipeline.segmenter, "device", "cpu"))

            # When we don't have BiRefNet weights available, the segmentation
            # service sets `self.model = "dummy"`.
            if segmenter_model == "dummy":
                segmentation_mode = "offline-fallback"
            else:
                segmentation_mode = "bi-refnet"
        except Exception:
            pass

    # Optional GPU details.
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory_total = str(torch.cuda.get_device_properties(0).total_memory)
            gpu_memory_used = str(torch.cuda.memory_allocated())
    except Exception:
        pass

    status = "healthy" if model_loaded else "starting"
    return {
        "status": status,
        "model_loaded": bool(model_loaded),
        "segmentation_mode": segmentation_mode,
        "device": device,
        "gpu_name": gpu_name,
        "gpu_memory_used": gpu_memory_used,
        "gpu_memory_total": gpu_memory_total,
    }


@router.post("/api/remove-background")
async def remove_background(
    file: UploadFile = File(...),
    quality: str = Form(default="balanced"),
    output_format: str = Form(default="png"),
    return_metadata: str = Form(default="false"),
    background: str = Form(default="transparent"),
    bg_color: str = Form(default=""),
    pipeline=Depends(get_pipeline),
) -> dict[str, Any]:
    """Remove background from an uploaded image.

    Returns:
        {"image": "<data-uri>", "metadata": {...}} when `return_metadata=true`.
    """

    quality_norm = _quality_norm(quality)
    wants_metadata = _parse_bool(return_metadata)

    bg_norm = (background or "transparent").lower().strip()
    settings = get_settings()

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Empty upload")

    try:
        pil_image = load_image_from_bytes(file_bytes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    # Prevent extremely large images from making processing/base64 slow.
    try:
        pil_image = resize_if_needed(pil_image, max_size=settings.MAX_IMAGE_SIZE)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    fmt = (output_format or "png").lower().strip()

    try:
        if bg_norm == "transparent":
            result = pipeline.process(pil_image, quality=quality_norm, return_intermediates=False)
            image_data_uri = image_to_base64(result["result"], format=fmt)
        else:
            # Solid background compositing (MVP).
            if bg_norm == "white":
                color = (255, 255, 255)
            elif bg_norm == "black":
                color = (0, 0, 0)
            elif bg_norm in {"solid", "color", "custom"}:
                color = _parse_hex_color(bg_color)
            else:
                raise HTTPException(
                    status_code=400,
                    detail="background must be transparent|white|black|solid",
                )

            result = pipeline.process_with_background(
                pil_image,
                bg_color=color,
                bg_image=None,
                quality=quality_norm,
            )
            image_data_uri = image_to_base64(result["result"], format=fmt)

        if wants_metadata:
            return {
                "image": image_data_uri,
                "metadata": _format_metadata(result),
            }

        return {"image": image_data_uri}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail="Background removal failed") from e


@router.post("/api/replace-background")
async def replace_background(
    file: UploadFile = File(...),
    quality: str = Form(default="balanced"),
    bg_color: str = Form(...),
    output_format: str = Form(default="png"),
    return_metadata: str = Form(default="false"),
    pipeline=Depends(get_pipeline),
) -> dict[str, Any]:
    """Replace the background with a solid color."""

    quality_norm = _quality_norm(quality)
    wants_metadata = _parse_bool(return_metadata)
    fmt = (output_format or "png").lower().strip()
    settings = get_settings()

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Empty upload")

    try:
        pil_image = load_image_from_bytes(file_bytes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    # Prevent extremely large images from making processing/base64 slow.
    try:
        pil_image = resize_if_needed(pil_image, max_size=settings.MAX_IMAGE_SIZE)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    color = _parse_hex_color(bg_color)

    try:
        result = pipeline.process_with_background(
            pil_image,
            bg_color=color,
            bg_image=None,
            quality=quality_norm,
        )
        image_data_uri = image_to_base64(result["result"], format=fmt)

        if wants_metadata:
            return {"image": image_data_uri, "metadata": _format_metadata(result)}
        return {"image": image_data_uri}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail="Background replacement failed") from e


@router.post("/api/batch")
async def batch_remove_background(
    files: list[UploadFile] = File(...),
    quality: str = Form(default="fast"),
    output_format: str = Form(default="png"),
    pipeline=Depends(get_pipeline),
) -> dict[str, Any]:
    """Process multiple images in one request (transparent output)."""

    quality_norm = _quality_norm(quality)
    fmt = (output_format or "png").lower().strip()
    settings = get_settings()

    results: list[dict[str, Any]] = []

    for upload in files[:10]:  # keep things bounded
        file_bytes = await upload.read()
        if not file_bytes:
            raise HTTPException(status_code=400, detail=f"Empty upload: {upload.filename}")

        try:
            pil_image = load_image_from_bytes(file_bytes)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=f"{upload.filename}: {e}") from e

        # Prevent extremely large images from making processing/base64 slow.
        try:
            pil_image = resize_if_needed(
                pil_image, max_size=settings.MAX_IMAGE_SIZE
            )
        except ValueError as e:
            raise HTTPException(
                status_code=400, detail=f"{upload.filename}: {e}"
            ) from e

        proc = pipeline.process(pil_image, quality=quality_norm, return_intermediates=False)
        image_data_uri = image_to_base64(proc["result"], format=fmt)
        results.append(
            {
                "filename": upload.filename or "image",
                "image": image_data_uri,
                "time": float(proc.get("total_time", 0.0)),
                "confidence": float(proc.get("confidence", 0.0)),
            }
        )

    return {"results": results}
