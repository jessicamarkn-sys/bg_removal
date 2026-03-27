from __future__ import annotations

# Simplified (HF) settings.
# HuggingFace Spaces provides GPU and environment variables; we keep this
# file dependency-free (no pydantic) and hardcode the values for deployment.

DEVICE = "cuda"
MODEL_NAME = "zhengpeng7/BiRefNet"

MAX_IMAGE_SIZE = 4096
MAX_UPLOAD_SIZE_MB = 20
ENABLE_MATTING = True
DEFAULT_QUALITY = "balanced"

# CORS is handled permissively in `hf-deployment/app.py`.
CORS_ORIGINS = ["*"]

HOST = "0.0.0.0"
PORT = 7860

