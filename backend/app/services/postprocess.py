"""
Post-processing helpers for final output cleanup.

This module is intentionally standalone: it does not import anything from
the rest of the application codebase.
"""

from __future__ import annotations

import numpy as np
import cv2
from PIL import Image


class PostProcessService:
    """Static post-processing utilities for alpha masks and compositing."""

    @staticmethod
    def _ensure_uint8_alpha(alpha: np.ndarray) -> np.ndarray:
        """Normalize alpha array into uint8 shape (H, W)."""
        if alpha.ndim == 3 and alpha.shape[2] == 1:
            alpha = alpha[:, :, 0]
        if alpha.ndim != 2:
            raise ValueError("alpha must be a 2D array (H, W) or (H, W, 1)")
        if alpha.dtype != np.uint8:
            # Best-effort conversion for typical float [0,1] or int ranges.
            if np.issubdtype(alpha.dtype, np.floating):
                alpha = np.clip(alpha, 0.0, 1.0) * 255.0
            alpha = np.clip(alpha, 0, 255).astype(np.uint8)
        return alpha

    @staticmethod
    def clean_alpha(
        alpha: np.ndarray,
        low_thresh: int = 10,
        high_thresh: int = 245,
    ) -> np.ndarray:
        """Remove noise from the alpha channel.

        Steps:
        - Copy alpha (don't modify original)
        - Set pixels < low_thresh to 0
        - Set pixels > high_thresh to 255
        - Threshold at 127 to get binary version
        - Find contours (cv2.findContours)
        - Calculate minimum area = total_area * 0.001 (0.1%)
        - Create clean mask keeping only contours larger than min_area
        - Where clean mask is 0, set alpha to 0
        - Return cleaned alpha
        """

        try:
            a = PostProcessService._ensure_uint8_alpha(alpha)
            total_area = float(a.shape[0] * a.shape[1])
            min_area = total_area * 0.001  # 0.1%

            cleaned = a.copy()
            cleaned[cleaned < low_thresh] = 0
            cleaned[cleaned > high_thresh] = 255

            binary = (cleaned >= 127).astype(np.uint8) * 255

            # cv2.findContours return signature differs across OpenCV versions.
            contours_info = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = contours_info[-2]  # works for both return signatures

            clean_mask = np.zeros_like(binary)
            kept_any = False
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area >= min_area:
                    kept_any = True
                    cv2.drawContours(clean_mask, [cnt], -1, 255, thickness=-1)

            # If nothing was kept (e.g., tiny images), fall back to the thresholded cleaned.
            if not kept_any:
                return cleaned

            cleaned[clean_mask == 0] = 0
            return cleaned
        except Exception as e:
            raise RuntimeError("clean_alpha failed") from e

    @staticmethod
    def smooth_edges(alpha: np.ndarray, kernel_size: int = 3) -> np.ndarray:
        """Gentle smoothing on boundary pixels only."""

        try:
            a = PostProcessService._ensure_uint8_alpha(alpha)
            edge_pixels = (a >= 10) & (a <= 245)
            if not np.any(edge_pixels):
                return a

            # Apply Gaussian blur to entire alpha.
            # Ensure kernel_size is odd and >= 1.
            k = int(kernel_size)
            if k < 1:
                k = 1
            if k % 2 == 0:
                k += 1

            smoothed_full = cv2.GaussianBlur(a, (k, k), sigmaX=0.5)
            result = a.copy()
            result[edge_pixels] = smoothed_full[edge_pixels]
            return result
        except Exception as e:
            raise RuntimeError("smooth_edges failed") from e

    @staticmethod
    def decontaminate_colors(image_rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """Remove background color bleeding from hair/edges.

        Example: brown hair on blue wall → remove blue tint from semi-transparent pixels.
        """

        try:
            if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
                raise ValueError("image_rgb must have shape (H, W, 3)")

            a = PostProcessService._ensure_uint8_alpha(alpha)
            img = image_rgb.astype(np.float32)

            # Convert alpha to float [0, 1]
            alpha_f = a.astype(np.float32) / 255.0

            # Find semi-transparent pixels (alpha between 0.05 and 0.95)
            semi_mask = (alpha_f > 0.05) & (alpha_f < 0.95)
            if not np.any(semi_mask):
                return image_rgb

            # Create opaque mask (alpha > 0.95) as float
            opaque_mask = (alpha_f > 0.95).astype(np.float32)

            # Spread foreground colors and normalize by nearby opaque pixels
            kernel = np.ones((7, 7), dtype=np.float32) / 49.0

            # Count nearby opaque pixels using the same kernel.
            opaque_count = cv2.filter2D(opaque_mask, ddepth=-1, kernel=kernel)
            opaque_count = np.maximum(opaque_count, 1e-6)

            result = img.copy()
            for ch in range(3):
                channel = img[:, :, ch]
                # Multiply channel by opaque_mask (foreground colors only)
                fg_only = channel * opaque_mask
                # Spread fg colors using filter2D
                fg_blur = cv2.filter2D(fg_only, ddepth=-1, kernel=kernel)
                # Divide by count of nearby opaque pixels
                est_fg = fg_blur / opaque_count
                # At semi-transparent pixels: replace with estimated fg color
                channel_out = result[:, :, ch]
                channel_out[semi_mask] = est_fg[semi_mask]
                result[:, :, ch] = channel_out

            result_u8 = np.clip(result, 0, 255).astype(np.uint8)
            return result_u8
        except Exception as e:
            raise RuntimeError("decontaminate_colors failed") from e

    @staticmethod
    def compose_rgba(image_rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """Combine RGB image and alpha into RGBA."""

        try:
            if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
                raise ValueError("image_rgb must have shape (H, W, 3)")

            a = PostProcessService._ensure_uint8_alpha(alpha)
            h, w = image_rgb.shape[:2]
            if a.shape[0] != h or a.shape[1] != w:
                a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LANCZOS4)

            rgba = np.dstack([image_rgb, a])
            return rgba
        except Exception as e:
            raise RuntimeError("compose_rgba failed") from e

    @staticmethod
    def replace_background_color(
        image_rgb: np.ndarray,
        alpha: np.ndarray,
        color: tuple = (255, 255, 255),
    ) -> np.ndarray:
        """Replace background with a solid color using alpha blending."""

        try:
            a = PostProcessService._ensure_uint8_alpha(alpha)
            alpha_f = a.astype(np.float32) / 255.0

            bg = np.zeros_like(image_rgb, dtype=np.float32)
            bg[:, :] = np.array(color, dtype=np.float32)

            img_f = image_rgb.astype(np.float32)
            alpha_3 = np.repeat(alpha_f[:, :, None], 3, axis=2)

            result = img_f * alpha_3 + bg * (1.0 - alpha_3)
            return np.clip(result, 0, 255).astype(np.uint8)
        except Exception as e:
            raise RuntimeError("replace_background_color failed") from e

    @staticmethod
    def replace_background_image(
        image_rgb: np.ndarray,
        alpha: np.ndarray,
        bg_image: np.ndarray,
    ) -> np.ndarray:
        """Replace background using a provided background image."""

        try:
            if bg_image.ndim != 3 or bg_image.shape[2] != 3:
                raise ValueError("bg_image must have shape (H, W, 3)")

            a = PostProcessService._ensure_uint8_alpha(alpha)
            alpha_f = a.astype(np.float32) / 255.0
            alpha_3 = np.repeat(alpha_f[:, :, None], 3, axis=2)

            h, w = image_rgb.shape[:2]
            bg_resized = cv2.resize(bg_image, (w, h), interpolation=cv2.INTER_LANCZOS4)

            img_f = image_rgb.astype(np.float32)
            bg_f = bg_resized.astype(np.float32)
            result = img_f * alpha_3 + bg_f * (1.0 - alpha_3)
            return np.clip(result, 0, 255).astype(np.uint8)
        except Exception as e:
            raise RuntimeError("replace_background_image failed") from e

    @staticmethod
    def replace_background_blur(
        image_rgb: np.ndarray,
        alpha: np.ndarray,
        blur_strength: int = 51,
    ) -> np.ndarray:
        """Replace background with a blurred version of the input image."""

        try:
            a = PostProcessService._ensure_uint8_alpha(alpha)
            alpha_f = a.astype(np.float32) / 255.0
            alpha_3 = np.repeat(alpha_f[:, :, None], 3, axis=2)

            k = int(blur_strength)
            if k < 1:
                k = 1
            if k % 2 == 0:
                k += 1

            blurred = cv2.GaussianBlur(image_rgb, (k, k), 0)
            img_f = image_rgb.astype(np.float32)
            blurred_f = blurred.astype(np.float32)

            result = img_f * alpha_3 + blurred_f * (1.0 - alpha_3)
            return np.clip(result, 0, 255).astype(np.uint8)
        except Exception as e:
            raise RuntimeError("replace_background_blur failed") from e


if __name__ == "__main__":
    # 1) Create test image (200x200 gradient) and alpha mask (circle)
    h, w = 200, 200
    # Gradient RGB image
    x = np.linspace(0, 255, w, dtype=np.uint8)
    gradient = np.tile(x[None, :], (h, 1))
    image_rgb = np.dstack([gradient, np.flipud(gradient), gradient // 2]).astype(np.uint8)

    # Circle alpha mask
    alpha = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(alpha, (w // 2, h // 2), 70, 255, -1)

    # 2) clean_alpha
    cleaned = PostProcessService.clean_alpha(alpha)
    assert cleaned.shape == alpha.shape

    # 3) smooth_edges
    smoothed = PostProcessService.smooth_edges(cleaned, kernel_size=3)
    assert smoothed.shape == alpha.shape

    # 4) compose_rgba
    rgba = PostProcessService.compose_rgba(image_rgb, smoothed)
    assert rgba.shape == (h, w, 4)
    assert rgba.dtype == np.uint8

    # 5) replace_background_color
    bg_color = (255, 255, 255)
    rgb_out = PostProcessService.replace_background_color(image_rgb, smoothed, color=bg_color)
    assert rgb_out.shape == (h, w, 3)
    assert rgb_out.dtype == np.uint8

    # 6) smoke tests for the remaining background variants
    bg_img = np.zeros((h, w, 3), dtype=np.uint8)
    bg_img[..., 2] = 255  # blue
    out_img = PostProcessService.replace_background_image(image_rgb, smoothed, bg_image=bg_img)
    assert out_img.shape == (h, w, 3)

    out_blur = PostProcessService.replace_background_blur(image_rgb, smoothed, blur_strength=21)
    assert out_blur.shape == (h, w, 3)

    # 7) decontaminate_colors
    decont = PostProcessService.decontaminate_colors(image_rgb, smoothed)
    assert decont.shape == (h, w, 3)
    assert decont.dtype == np.uint8

    print("✓ all tests passed")
