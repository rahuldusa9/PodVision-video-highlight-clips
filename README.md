# Podcast Intelligence & Automated Highlight Extraction Engine

A modular, CPU-first (and Kaggle T4-ready) Machine Learning system for multilingual podcast transcription (`en`, `hi`, `te`, code-switching), speaker diarization, trained multimodal highlight prediction, context-aware clip boundary optimization, and automated vertical video clipping.

## Architecture & Core Principle
- **Trained ML Highlight Models (`ml/`):** Logistic Regression, Random Forest, XGBoost, LightGBM, and PyTorch `MultimodalGatedFusionNet` trained on `yhpark/rhapsody` (`518-d` text + HuBERT + prosody + MELD emotions) and tracked in MLflow.
- **Local Contextual LLM (`backend/llm/`, Ollama):** Runs `qwen2.5:3b-instruct` (or any configured Ollama model) strictly locally for topic/story/Q&A understanding, category filtering (`funny`, `educational`, `emotional`, `motivational`, `storytelling`, `general`), hooks, and titles. Falls back cleanly to ML-only mode if Ollama is stopped.
- **OpenCV Smart Reframing (`backend/video/`):** YuNet face detection + CSRT / Lucas-Kanade tracking (`smart_face`, `active_speaker`, `group`, `center`) with trajectory caching and live crop previews.
- **Multilingual Subtitles (`backend/transcription/`):** `faster-whisper` + `vasista22/whisper-telugu-base` Telugu specialist routing, NFC normalization, hallucination flagging, grapheme-safe phrase segmentation, and bundled `Noto Sans Telugu` ASS burn-in.

## Quickstart (Windows / CPU 16 GB RAM)

### 1. Install Dependencies, Local LLM & Vision/Font Assets
```powershell
pip install -e ".[dev]"
python scripts/download_assets.py
ollama pull qwen2.5:3b-instruct
cd frontend
npm install
npm run build
cd ..
```

### 2. Run Reproducible ML & Evaluation Pipelines
```powershell
# Stage 1: Dataset audit & open dataset download (zero tokens required)
python -u -m ml.pipelines.inspect_datasets

# Stage 2A: Multilingual ASR & code-switching evaluation on FLEURS (en, hi, te)
python -u -m ml.pipelines.eval_asr_fleurs --max-samples 8

# Stage 2B: Speaker diarization validation on AMI Meeting Corpus
python -u -m ml.pipelines.eval_diarization_ami --max-rows 150

# Stage 2C: Train & evaluate auxiliary MELD emotion/sentiment extractor
python -u -m ml.pipelines.train_meld_emotion

# Stage 3A: Build leak-free multimodal feature store from RHAPSODY (default)
python -u -m ml.pipelines.build_features --source rhapsody --max-train-eps 50 --max-val-eps 20 --max-test-eps 30 --device cpu

# Stage 3B: Train, calibrate, ablate, and compare all 5 highlight models in MLflow
python -u -m ml.pipelines.train_highlights --profile cpu
```

### 3. View MLflow Experiments
```powershell
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000
```

### 4. Run Backend + React Dashboard
Start MongoDB (`mongod` on `localhost:27017` — falls back cleanly to in-memory store if unavailable during local testing), then:
```powershell
# Terminal 1: FastAPI backend
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# Terminal 2: React + Vite dashboard
cd frontend
npm run dev
```
Open `http://localhost:5173`.

### 5. Run Full Test Suite
```powershell
python -m pytest -v
```
