"""
Background removal pipeline.

Connects segmentation -> (optional) matting -> post-processing to produce
final RGBA output and supports optional background replacement.
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

from app.services.segmentation import SegmentationService
from app.services.matting import MattingService
from app.services.postprocess import PostProcessService


class BackgroundRemovalPipeline:
    """Run end-to-end background removal."""

    def __init__(self, config: dict | None = None):
        """
        Args:
            config: Optional configuration dictionary.
                - device: "cuda" or "cpu"
                - model: HuggingFace model id for BiRefNet
                - matting: "pymatting" or "guided_filter"
        """

        config = config or {}
        device = config.get("device", "cuda")
        model_name = config.get("model", "zhengpeng7/BiRefNet")
        matting_method = config.get("matting", "pymatting")

        self.segmenter = SegmentationService(model_name=model_name, device=device)
        self.matter = MattingService(matting_method)
        print("Pipeline ready!")

    def process(
        self,
        image: Image.Image,
        quality: str = "balanced",
        return_intermediates: bool = False,
    ) -> dict[str, Any]:
        """Run the full pipeline and return the resulting RGBA image."""

        timings: dict[str, float] = {}
        intermediates: dict[str, Any] = {}

        # Stage 0 — PRE-PROCESSING
        start = time.time()
        img_np = np.array(image.convert("RGB"), dtype=np.uint8)
        original_size = image.size  # (width, height)

        try:
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            contrast_std = float(np.std(gray))
        except Exception:
            contrast_std = 0.0

        if contrast_std < 40:
            # Low contrast enhancement using CLAHE on LAB L channel.
            try:
                lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                l2 = clahe.apply(l)
                lab2 = cv2.merge((l2, a, b))
                img_np = cv2.cvtColor(lab2, cv2.COLOR_LAB2RGB)
                print("Low contrast detected, applying enhancement")
            except Exception:
                # If enhancement fails, continue with the original image.
                pass

        timings["preprocess"] = time.time() - start

        # Stage 1 — COARSE SEGMENTATION
        start = time.time()
        seg_result = self.segmenter.predict_with_confidence(image)
        coarse_mask = seg_result["mask"]
        confidence = float(seg_result["confidence"])
        uncertain_ratio = float(seg_result["uncertain_ratio"])
        needs_refinement = bool(seg_result["needs_refinement"])

        if return_intermediates:
            intermediates["coarse_mask"] = coarse_mask.copy()

        timings["segmentation"] = time.time() - start
        print(f"Segmentation done: confidence={confidence:.2%}")

        # Stage 2 & 3 — MATTING REFINEMENT
        start = time.time()
        use_matting = True
        if quality == "fast":
            use_matting = False
        if confidence > 0.95 and uncertain_ratio < 0.02:
            use_matting = False

        alpha: np.ndarray
        trimap: np.ndarray | None = None

        if use_matting:
            try:
                # Set trimap parameters based on quality.
                if quality == "maximum":
                    erode = 5
                    dilate = 30
                else:
                    erode = 10
                    dilate = 20

                trimap = self.matter.generate_trimap(coarse_mask, erode_pixels=erode, dilate_pixels=dilate)
                alpha = self.matter.refine_alpha(img_np, trimap)

                if return_intermediates:
                    intermediates["trimap"] = trimap.copy()
                    intermediates["alpha"] = alpha.copy()
                    intermediates["needs_refinement"] = needs_refinement

                print("Matting refinement applied")
            except Exception as e:
                # FALLBACK — don't crash
                print(f"Matting failed ({e}), using coarse mask")
                alpha = coarse_mask
                use_matting = False
        else:
            alpha = coarse_mask
            if return_intermediates:
                intermediates["needs_refinement"] = needs_refinement
                intermediates["alpha"] = alpha.copy()
            print("Skipping matting (high confidence or fast mode)")

        timings["matting"] = time.time() - start

        # Stage 4 — POST-PROCESSING
        start = time.time()
        alpha = PostProcessService.clean_alpha(alpha)
        alpha = PostProcessService.smooth_edges(alpha)

        if quality != "fast":
            decontaminated = PostProcessService.decontaminate_colors(img_np, alpha)
        else:
            decontaminated = img_np

        rgba_np = PostProcessService.compose_rgba(decontaminated, alpha)
        result_image = Image.fromarray(rgba_np, "RGBA")
        timings["postprocess"] = time.time() - start

        if return_intermediates:
            intermediates["alpha"] = alpha.copy()

        total_time = float(sum(timings.values()))

        return {
            "result": result_image,  # PIL Image RGBA
            "timings": timings,  # dict of stage times
            "total_time": total_time,
            "confidence": confidence,
            "used_matting": bool(use_matting),
            "original_size": original_size,
            "intermediates": intermediates if return_intermediates else None,
        }

    def process_with_background(
        self,
        image: Image.Image,
        bg_color: tuple[int, int, int] | None = None,
        bg_image: np.ndarray | Image.Image | None = None,
        quality: str = "balanced",
    ) -> dict[str, Any]:
        """Process the image and composite it onto a background."""

        result = self.process(image, quality=quality, return_intermediates=True)
        intermediates = result.get("intermediates") or {}
        alpha = intermediates.get("alpha")

        img_np = np.array(image.convert("RGB"), dtype=np.uint8)
        if alpha is None:
            # Fallback: extract alpha from RGBA output.
            rgba = np.array(result["result"], dtype=np.uint8)
            alpha = rgba[:, :, 3]

        if bg_image is not None:
            if isinstance(bg_image, Image.Image):
                numpy_bg = np.array(bg_image.convert("RGB"), dtype=np.uint8)
            else:
                numpy_bg = bg_image

            composed = PostProcessService.replace_background_image(img_np, alpha, numpy_bg)
        elif bg_color is not None:
            composed = PostProcessService.replace_background_color(img_np, alpha, bg_color)
        else:
            composed = PostProcessService.replace_background_color(img_np, alpha, (255, 255, 255))

        result["result"] = Image.fromarray(composed, "RGB")
        return result


if __name__ == "__main__":
    # WARNING: This test will LOAD THE AI MODEL (takes 30-60s first time).
    pipeline = BackgroundRemovalPipeline({"device": "cuda"})

    test_image = Image.new("RGB", (400, 300), (100, 150, 200))

    result = pipeline.process(test_image, quality="fast")
    print("Result keys:", list(result.keys()))
    print("total_time:", result["total_time"])
    print("confidence:", result["confidence"])
    print("result size:", result["result"].size)

    result2 = pipeline.process(test_image, quality="balanced")
    print("result2 total_time:", result2["total_time"])
    print("used_matting:", result2["used_matting"])
