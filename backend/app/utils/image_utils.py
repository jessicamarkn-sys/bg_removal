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
            # Force decoding so corrupt images fail early.
            img.load()
        return img.convert("RGB")
    except Exception as e:  # noqa: BLE001 - provide a consistent error type
        raise ValueError("Invalid or corrupt image bytes") from e


def resize_if_needed(image: Image.Image, max_size: int = 4096) -> Image.Image:
    """Resize an image if either dimension exceeds `max_size`.

    Keeps aspect ratio and uses `Image.LANCZOS` for quality.

    Args:
        image: Input PIL Image.
        max_size: Maximum allowed width OR height.

    Returns:
        The resized PIL Image (or the original if already small enough).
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
    """Convert a numpy array to a PIL Image.

    Validates that channel count matches the requested mode.

    Args:
        array: Numpy array shaped (H, W, 3) for RGB or (H, W, 4) for RGBA.
        mode: Desired PIL mode ("RGB" or "RGBA").

    Returns:
        A PIL Image in the requested mode.
    """

    try:
        if not isinstance(array, np.ndarray):
            raise TypeError("array must be a numpy.ndarray")
        if array.ndim != 3:
            raise ValueError(f"Expected array of shape (H, W, C), got ndim={array.ndim}")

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
        # Ensure the requested mode is respected (fromarray infers RGB/RGBA
        # based on channel count, but this keeps behavior explicit).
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
    """Serialize a PIL Image to raw bytes for responses/streaming.

    Args:
        image: Input PIL Image.
        format: Target image format. Special handling for PNG/WebP.
        quality: Quality for formats that use it (e.g., WEBP/JPEG).

    Returns:
        Raw encoded bytes.
    """

    try:
        buffer = io.BytesIO()
        fmt = format.upper().strip()

        if fmt == "PNG":
            image.save(buffer, format="PNG", optimize=True)
        elif fmt == "WEBP":
            image.save(buffer, format="WEBP", quality=int(quality))
        else:
            # Best-effort: many PIL formats accept `quality`; those that don't
            # will raise and we convert that into a ValueError.
            image.save(buffer, format=fmt, quality=int(quality))

        return buffer.getvalue()
    except Exception as e:  # noqa: BLE001
        raise ValueError("Failed to encode image to bytes") from e


def image_to_base64(image: Image.Image, format: str = "PNG") -> str:
    """Encode a PIL Image as a base64 data URI.

    For PNG: uses `optimize=True`.
    For WEBP: uses `quality=95`.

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
    # Basic smoke tests to verify standalone behavior.
    def _expect(condition: bool, msg: str) -> None:
        if not condition:
            raise AssertionError(msg)

    img = Image.new("RGB", (200, 200), (255, 0, 0))

    # 1) load_image_from_bytes
    png_bytes = save_image_to_bytes(img, format="PNG")
    loaded = load_image_from_bytes(png_bytes)
    _expect(loaded.mode == "RGB", "load_image_from_bytes should return RGB mode")
    _expect(loaded.size == (200, 200), "load_image_from_bytes should preserve size")
    print("✓ load_image_from_bytes passed")

    # 2) resize_if_needed
    resized_same = resize_if_needed(img, max_size=4096)
    _expect(resized_same.size == (200, 200), "resize_if_needed should not change small images")

    large = Image.new("RGB", (500, 300), (0, 0, 0))
    resized = resize_if_needed(large, max_size=200)
    _expect(resized.width <= 200 and resized.height <= 200, "resize_if_needed should respect max_size")
    print("✓ resize_if_needed passed")

    # 3) pil_to_numpy_rgb
    arr = pil_to_numpy_rgb(img)
    _expect(arr.shape == (200, 200, 3), "pil_to_numpy_rgb should return shape (H, W, 3)")
    _expect(arr.dtype == np.uint8, "pil_to_numpy_rgb should return dtype uint8")
    print("✓ pil_to_numpy_rgb passed")

    # 4) numpy_to_pil
    rgb_arr = np.zeros((10, 10, 3), dtype=np.uint8)
    rgb_arr[..., 0] = 255
    rgb_img = numpy_to_pil(rgb_arr, mode="RGB")
    _expect(rgb_img.mode == "RGB", "numpy_to_pil(mode='RGB') should return RGB mode")
    _expect(rgb_img.size == (10, 10), "numpy_to_pil should preserve H/W")

    rgba_arr = np.zeros((10, 10, 4), dtype=np.uint8)
    rgba_arr[..., 0] = 255
    rgba_img = numpy_to_pil(rgba_arr, mode="RGBA")
    _expect(rgba_img.mode == "RGBA", "numpy_to_pil(mode='RGBA') should return RGBA mode")
    print("✓ numpy_to_pil passed")

    # 5) image_to_base64
    data_uri = image_to_base64(img, format="PNG")
    _expect(data_uri.startswith("data:image/png;base64,"), "image_to_base64 should return a PNG data URI")
    _expect(len(data_uri) > len("data:image/png;base64,"), "image_to_base64 should not be empty")
    print("✓ image_to_base64 passed")

    # 6) save_image_to_bytes
    encoded = save_image_to_bytes(img, format="PNG")
    _expect(isinstance(encoded, (bytes, bytearray)), "save_image_to_bytes should return bytes")
    _expect(len(encoded) > 0, "save_image_to_bytes should return non-empty bytes")
    print("✓ save_image_to_bytes passed")
