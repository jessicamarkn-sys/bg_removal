from __future__ import annotations

from typing import Any, Optional

import gradio as gr
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from app_modules.config_hf import (
    DEVICE,
    DEFAULT_QUALITY,
    HOST,
    MODEL_NAME,
    PORT,
)
from app_modules.api import routes as routes_module
from app_modules.services.pipeline import BackgroundRemovalPipeline


api_app = FastAPI(
    title="AI Background Remover API",
    description="Remove backgrounds from images using BiRefNet AI.",
    version="1.0.0",
)

api_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_pipeline_dependency():
    """Dependency - returns pipeline from app.state (initialized on startup)."""

    pipeline = getattr(api_app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Model is still loading. Please wait and try again.",
        )
    return pipeline


@api_app.on_event("startup")
async def startup_event() -> None:
    """Initialize pipeline and warm up the model."""

    api_app.state.pipeline = BackgroundRemovalPipeline(
        {
            "device": DEVICE,
            "model": MODEL_NAME,
            "matting": "pymatting",
        }
    )
    api_app.state.pipeline.segmenter.warmup()


# Override FastAPI dependency used inside routes.py.
api_app.dependency_overrides[routes_module.get_pipeline] = get_pipeline_dependency
api_app.include_router(routes_module.router)


def _gradio_remove_background(image: Optional[Image.Image], quality: str):
    """Gradio callback: run pipeline and return result + info text."""

    if image is None:
        return None, "Please upload an image."

    pipeline = getattr(api_app.state, "pipeline", None)
    if pipeline is None:
        raise RuntimeError("Pipeline not initialized yet.")

    result = pipeline.process(image, quality=quality, return_intermediates=False)
    used_matting = bool(result.get("used_matting", False))
    confidence = float(result.get("confidence", 0.0))
    total_time = float(result.get("total_time", 0.0))

    info = (
        f"Confidence: {confidence * 100.0:.1f}%\n"
        f"Total time: {total_time:.2f}s\n"
        f"Used matting: {used_matting}"
    )
    return result.get("result"), info


with gr.Blocks(title="AI Background Remover") as demo:
    gr.Markdown("# 🎨 AI Background Remover")
    gr.Markdown("Upload an image and select a quality mode. BiRefNet + matting refine the alpha matte.")

    with gr.Row():
        image_in = gr.Image(type="pil", label="Input image", elem_id="image_in")
        quality_in = gr.Radio(
            choices=["fast", "balanced", "maximum"],
            value=DEFAULT_QUALITY,
            label="Quality",
        )

    btn = gr.Button("Remove background")
    out_image = gr.Image(type="pil", label="Result (transparent PNG)")
    out_text = gr.Textbox(label="Info", lines=3)

    btn.click(_gradio_remove_background, inputs=[image_in, quality_in], outputs=[out_image, out_text])


# Mount Gradio (UI) into the same FastAPI app (so /api routes work together).
app = gr.mount_gradio_app(api_app, demo, path="/")


if __name__ == "__main__":
    # HuggingFace Spaces expects the server to listen on port 7860 by default.
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=7860, reload=False)

