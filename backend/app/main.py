from __future__ import annotations

import json

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.services.pipeline import BackgroundRemovalPipeline

import app.api.routes as routes_module


app = FastAPI(
    title="AI Background Remover API",
    description=(
        "Remove backgrounds from images using BiRefNet AI. Handles bokeh, blur, "
        "hair, fur, glass."
    ),
    version="1.0.0",
)


def _parse_cors_origins(origins: object) -> list[str]:
    """Parse CORS origins from settings.

    `backend/.env` may provide CORS_ORIGINS either as a JSON list string
    (e.g. ["http://localhost:3000"]) or already-parsed list.
    """

    if isinstance(origins, str):
        return json.loads(origins)
    if isinstance(origins, list):
        return [str(x) for x in origins]
    raise ValueError("CORS_ORIGINS must be a list or JSON list string")


@app.on_event("startup")
async def startup_event() -> None:
    """Initialize pipeline and warm up models on server startup."""

    settings = get_settings()

    print("Starting AI Background Remover...")
    print(f"Device: {settings.DEVICE}")
    print(f"Model: {settings.MODEL_NAME}")

    # Initialize pipeline and store it for DI.
    app.state.pipeline = BackgroundRemovalPipeline(
        {
            "device": settings.DEVICE,
            "model": settings.MODEL_NAME,
            "matting": "pymatting",
        }
    )

    # Warmup to pre-load CUDA kernels (when available).
    app.state.pipeline.segmenter.warmup()
    print("✅ Server ready!")


# Add CORS middleware after app definition.
_settings_for_cors = get_settings()
allow_origins = _parse_cors_origins(_settings_for_cors.CORS_ORIGINS)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    # We don't use cookies/auth for these endpoints, so we can disable
    # credentials. This makes CORS work reliably with `allow_origins=["*"]`.
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_pipeline_dependency():
    """Returns the pipeline instance from app.state."""

    if not hasattr(app.state, "pipeline") or app.state.pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Model is still loading. Please wait and try again.",
        )
    return app.state.pipeline


# Critical part: override the stub dependency object that was captured by
# FastAPI at route-definition time.
app.dependency_overrides[routes_module.get_pipeline] = get_pipeline_dependency
app.include_router(routes_module.router)


@app.get("/")
async def root():
    """Service root endpoint."""

    return {
        "message": "AI Background Remover API",
        "docs": "/docs",
        "health": "/api/health",
        "version": "1.0.0",
    }


@app.exception_handler(ValueError)
async def value_error_handler(request, exc: ValueError):
    """Convert ValueError into a 400 JSON response."""

    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def general_exception_handler(request, exc: Exception):
    """Fallback exception handler."""

    error_msg = str(exc)
    if "CUDA out of memory" in error_msg or "cuda out of memory" in error_msg.lower():
        detail = "GPU memory full. Try a smaller image or 'fast' quality."
    else:
        detail = f"Internal server error: {error_msg}"
    return JSONResponse(status_code=500, content={"detail": detail})


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=False,
    )
