# AI Background Removal Tool

An AI-powered web app to remove the background from images using a BiRefNet-style background removal pipeline.

## Tech Stack
- Frontend: Next.js (TypeScript, TailwindCSS) deployed to Vercel
- Backend: Python (FastAPI, PyTorch) deployed to HuggingFace Spaces
- Model pipeline: BiRefNet components (segmentation, matting, post-processing)

## Project Structure
- `frontend/`: Next.js UI and API client (independent from backend code)
- `backend/`: FastAPI service and model pipeline (independent from frontend code)

## Quick Start

### Frontend
```bash
cd frontend
npm install
npm run dev
```

### Backend
```bash
cd backend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
