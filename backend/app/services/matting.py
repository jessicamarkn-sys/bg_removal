"""
Alpha matting service.

Refines coarse foreground/background masks into more precise alpha mattes,
with special focus on hair, fur, and transparent edges.
"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
from PIL import Image

try:
    import pymatting  # noqa: F401  (only used indirectly by estimate_alpha_cf)
except ImportError:  # pragma: no cover
    pymatting = None


class MattingService:
    """Refine coarse masks into alpha mattes using pymatting or guided filter."""

    def __init__(self, method: str = "pymatting"):
        """
        Args:
            method: "pymatting" or "guided_filter"
        """

        method_norm = method.lower().strip()
        if method_norm not in {"pymatting", "guided_filter"}:
            raise ValueError("Matting method must be 'pymatting' or 'guided_filter'")

        self.method: Literal["pymatting", "guided_filter"] = method_norm
        print(f"Matting service initialized: {self.method}")

    def generate_trimap(
        self,
        mask: np.ndarray,
        erode_pixels: int = 10,
        dilate_pixels: int = 20,
    ) -> np.ndarray:
        # WHAT IS A TRIMAP?
        # A trimap splits the image into 3 zones:
        #   0   (black) = DEFINITELY background (100% sure)
        #   128 (gray)  = UNKNOWN — boundary area to refine
        #   255 (white) = DEFINITELY foreground (100% sure)
        #
        # The matting algorithm ONLY works on the unknown (128) zone.
        # For blurry/bokeh images, we make the unknown zone WIDER
        # because the boundary is less certain.

        try:
            if mask.ndim != 2:
                raise ValueError("mask must be a 2D array (H, W)")

            h, w = mask.shape[:2]

            # a. Threshold mask at 127 → binary (0 or 255)
            binary = np.where(mask > 127, 255, 0).astype(np.uint8)

            # b. Scale kernel sizes by image resolution.
            #    scale = max(H, W) / 1024.0
            scale = max(h, w) / 1024.0
            erode_k = max(3, int(erode_pixels * scale))
            dilate_k = max(5, int(dilate_pixels * scale))

            # c. Call _measure_edge_softness(mask) → softness float
            softness = self._measure_edge_softness(mask)

            # d. If softness > 0.3 (blurry image detected):
            if softness > 0.3:
                #    - erode_k = int(erode_k * 1.5)
                #    - dilate_k = int(dilate_k * 2.0)
                #    - Print "Blur detected (softness={:.2f}), expanding unknown region"
                erode_k = int(erode_k * 1.5)
                dilate_k = int(dilate_k * 2.0)
                print(f"Blur detected (softness={softness:.2f}), expanding unknown region")

            # e. Create ELLIPTICAL structuring elements
            kernel_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k, erode_k))
            kernel_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k))

            # f. foreground = cv2.erode(binary, kernel_e)
            foreground = cv2.erode(binary, kernel_e)

            # g. dilated = cv2.dilate(binary, kernel_d)
            dilated = cv2.dilate(binary, kernel_d)

            # h. Build trimap
            trimap = np.full(mask.shape, 128, dtype=np.uint8)  # all unknown
            trimap[foreground == 255] = 255  # definite foreground
            trimap[dilated == 0] = 0  # definite background

            # i. Return trimap
            # Ensure output is exactly {0, 128, 255}
            trimap = np.where(trimap == 255, 255, np.where(trimap == 0, 0, 128)).astype(
                np.uint8
            )
            return trimap
        except Exception as e:  # noqa: BLE001
            raise RuntimeError("Failed to generate trimap") from e

    def _measure_edge_softness(self, mask: np.ndarray) -> float:
        """Return a blur/softness score in [0, 1]."""

        try:
            mask_f = mask.astype(np.float32)

            gx = cv2.Sobel(mask_f, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(mask_f, cv2.CV_32F, 0, 1, ksize=3)
            magnitude = np.sqrt(gx * gx + gy * gy)

            # Find edge pixels where magnitude > 10
            edges = magnitude > 10
            if not np.any(edges):
                return 0.0

            edge_vals = magnitude[edges]
            mean = float(np.mean(edge_vals))
            std = float(np.std(edge_vals))
            if mean <= 1e-8:
                return 0.0

            cv = std / mean
            return float(min(1.0, cv / 2.0))
        except Exception:  # pragma: no cover
            # If anything goes wrong, default to non-blurry to avoid
            # over-expanding unknown regions.
            return 0.0

    def refine_alpha(self, image_rgb: np.ndarray, trimap: np.ndarray) -> np.ndarray:
        """Refine a trimap into an alpha matte (uint8, 0-255)."""

        if self.method == "pymatting":
            return self._refine_pymatting(image_rgb=image_rgb, trimap=trimap)
        return self._refine_guided_filter(image_rgb=image_rgb, trimap=trimap)

    def _refine_pymatting(self, image_rgb: np.ndarray, trimap: np.ndarray) -> np.ndarray:
        """Refine alpha using pymatting's closed-form alpha estimation."""

        try:
            from pymatting import estimate_alpha_cf

            # Convert image to float64 / 255.0
            img = image_rgb.astype(np.float64) / 255.0
            # Convert trimap to float64 / 255.0
            tm = trimap.astype(np.float64) / 255.0

            alpha = estimate_alpha_cf(img, tm)
            alpha_clip = np.clip(alpha, 0.0, 1.0)
            alpha_u8 = (alpha_clip * 255.0).astype(np.uint8)
            return alpha_u8
        except ImportError:
            print("pymatting not available, falling back to guided filter")
            return self._refine_guided_filter(image_rgb=image_rgb, trimap=trimap)
        except Exception as e:  # noqa: BLE001
            print(f"pymatting refinement failed: {e}. Falling back to guided filter.")
            return self._refine_guided_filter(image_rgb=image_rgb, trimap=trimap)

    def _refine_guided_filter(self, image_rgb: np.ndarray, trimap: np.ndarray) -> np.ndarray:
        """Refine alpha using OpenCV guided filter (or Gaussian blur fallback)."""

        try:
            # Convert image to grayscale float32 / 255
            guide = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            # Convert trimap to float32 / 255
            src = trimap.astype(np.float32) / 255.0

            try:
                # Guided filter expects float32; use radius/eps as provided.
                result = cv2.ximgproc.guidedFilter(guide, src, radius=16, eps=1e-4)
            except Exception:
                # Last resort fallback
                result = cv2.GaussianBlur(src, (15, 15), 0)

            # Clip to [0, 255], return as uint8
            result_u8 = (np.clip(result, 0.0, 1.0) * 255.0).astype(np.uint8)
            return result_u8
        except Exception as e:  # noqa: BLE001
            raise RuntimeError("Guided filter refinement failed") from e


if __name__ == "__main__":
    # 1. Create test mask: white circle on black.
    mask = np.zeros((300, 300), dtype=np.uint8)
    cv2.circle(mask, (150, 150), 100, 255, -1)

    # 2. Initialize service.
    service = MattingService("pymatting")

    # 3. Generate trimap.
    trimap = service.generate_trimap(mask)

    # 4. Print unique values in trimap.
    unique_vals = np.unique(trimap)
    print("trimap unique values:", unique_vals.tolist())

    # 5. Print percentage of each region.
    total = trimap.size
    for val in [0, 128, 255]:
        pct = float(np.mean(trimap == val)) * 100.0
        print(f"Region {val}: {pct:.2f}%")

    # 6. Quick alpha refinement smoke test (optional).
    # Use a dummy RGB image (guide signal) so the guided filter fallback can run.
    dummy_rgb = np.zeros((300, 300, 3), dtype=np.uint8)
    dummy_rgb[..., 0] = 255  # red-ish
    alpha = service.refine_alpha(dummy_rgb, trimap)
    print("alpha dtype:", alpha.dtype, "alpha min/max:", int(alpha.min()), int(alpha.max()))
