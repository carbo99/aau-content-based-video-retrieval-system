#!/usr/bin/env bash
# ============================================================
# VBS Content-Based Video Retrieval System — Setup & Run
# ============================================================
set -e

echo ""
echo "=== VBS Retrieval System — Setup ==="
echo ""

# --- 1. Python venv ---
if [ ! -d ".venv" ]; then
  echo "[1/5] Creating Python virtual environment..."
  python3 -m venv .venv
fi
source .venv/bin/activate

# --- 2. Install dependencies ---
echo "[2/5] Installing Python dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt

# --- 3. Create data directories ---
echo "[3/5] Creating data directories..."
mkdir -p data/keyframes data/videos_small data/features

# --- 4. Usage instructions ---
echo ""
echo "[4/5] Dataset processing commands:"
echo ""
echo "  Step A — Transcode videos to 480p (run once):"
echo "    python scripts/transcode_videos.py \\"
echo "      --input /path/to/v3c1_200_videos \\"
echo "      --output data/videos_small"
echo ""
echo "  Step B — Extract features with SigLIP2 (run once):"
echo "    cd backend && python feature_extractor.py \\"
echo "      --videos /path/to/v3c1_200_videos \\"
echo "      --scenes /path/to/scenes_v3c1_200.zip \\"
echo "      --metadata /path/to/metadata_dir"
echo ""

# --- 5. Start backend ---
echo "[5/5] Starting FastAPI backend on http://localhost:8000 ..."
echo "      Open frontend/index.html in your browser."
echo ""
cd backend
uvicorn server:app --host 0.0.0.0 --port 8000 --reload
