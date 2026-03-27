"""
Standalone image utility helpers.

This module is intentionally standalone: it does not import anything from the
rest of the application codebase.
"""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image


def load_image_from_bytes(file_bytes: bytes) -> Image.Image:
    """Load an image from raw upload bytes.

    Args:
        file_bytes: Raw bytes of an uploaded image file.

    Returns:
        A PIL Image in RGB mode.

    Raises:
        ValueError: If the bytes do not represent a valid/corrupt image.
    """

    try:
        with io.BytesIO(file_bytes) as bio:
            img = Image.open(bio)
            img.load()
        return img.convert("RGB")
    except Exception as e:  # noqa: BLE001
        raise ValueError("Invalid or corrupt image bytes") from e


def resize_if_needed(image: Image.Image, max_size: int = 4096) -> Image.Image:
    """Resize an image if either dimension exceeds `max_size`.

    Keeps aspect ratio and uses `Image.LANCZOS` for quality.
    """

    try:
        width, height = image.size
        if width <= max_size and height <= max_size:
            return image

        scale = min(max_size / float(width), max_size / float(height))
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        return image.resize((new_w, new_h), resample=Image.LANCZOS)
    except Exception as e:  # noqa: BLE001
        raise ValueError("Failed to resize image") from e


def pil_to_numpy_rgb(image: Image.Image) -> np.ndarray:
    """Convert a PIL Image to a uint8 RGB numpy array (H, W, 3)."""

    try:
        rgb = image.convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected shape (H, W, 3), got {arr.shape}")
        return arr
    except Exception as e:  # noqa: BLE001
        raise ValueError("Failed to convert PIL image to numpy RGB") from e


def numpy_to_pil(array: np.ndarray, mode: str = "RGBA") -> Image.Image:
    """Convert a numpy array to a PIL Image."""

    try:
        if not isinstance(array, np.ndarray):
            raise TypeError("array must be a numpy.ndarray")
        if array.ndim != 3:
            raise ValueError(
                f"Expected array of shape (H, W, C), got ndim={array.ndim}"
            )

        normalized_mode = mode.upper().strip()
        channels_expected = {"RGB": 3, "RGBA": 4}.get(normalized_mode)
        if channels_expected is None:
            raise ValueError("mode must be 'RGB' or 'RGBA'")

        if array.shape[2] != channels_expected:
            raise ValueError(
                f"Channel mismatch: mode={normalized_mode} expects {channels_expected} channels "
                f"but got {array.shape[2]}"
            )

        arr_uint8 = array.astype(np.uint8, copy=False)
        img = Image.fromarray(arr_uint8)
        if img.mode != normalized_mode:
            img = img.convert(normalized_mode)
        return img
    except Exception as e:  # noqa: BLE001
        raise ValueError("Failed to convert numpy array to PIL image") from e


def save_image_to_bytes(
    image: Image.Image,
    format: str = "PNG",
    quality: int = 95,
) -> bytes:
    """Serialize a PIL Image to raw bytes."""

    try:
        buffer = io.BytesIO()
        fmt = format.upper().strip()

        if fmt == "PNG":
            image.save(buffer, format="PNG", optimize=True)
        elif fmt == "WEBP":
            image.save(buffer, format="WEBP", quality=int(quality))
        else:
            image.save(buffer, format=fmt, quality=int(quality))

        return buffer.getvalue()
    except Exception as e:  # noqa: BLE001
        raise ValueError("Failed to encode image to bytes") from e


def image_to_base64(image: Image.Image, format: str = "PNG") -> str:
    """Encode a PIL Image as a base64 data URI.

    Returns:
        A full data URI string, e.g. ``data:image/png;base64,XXXX``.
    """

    try:
        fmt = format.upper().strip()
        fmt_lower = fmt.lower()
        if fmt == "PNG":
            raw = save_image_to_bytes(image, format="PNG")
        elif fmt == "WEBP":
            raw = save_image_to_bytes(image, format="WEBP", quality=95)
        else:
            raw = save_image_to_bytes(image, format=fmt)

        encoded = base64.b64encode(raw).decode("utf-8")
        return f"data:image/{fmt_lower};base64,{encoded}"
    except Exception as e:  # noqa: BLE001
        raise ValueError("Failed to convert image to base64 data URI") from e


if __name__ == "__main__":
    def _expect(condition: bool, msg: str) -> None:
        if not condition:
            raise AssertionError(msg)

    img = Image.new("RGB", (200, 200), (255, 0, 0))

    png_bytes = save_image_to_bytes(img, format="PNG")
    loaded = load_image_from_bytes(png_bytes)
    _expect(loaded.mode == "RGB", "load_image_from_bytes should return RGB mode")
    _expect(loaded.size == (200, 200), "load_image_from_bytes should preserve size")
    print("✓ load_image_from_bytes passed")

