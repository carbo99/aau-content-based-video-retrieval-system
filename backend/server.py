"""
FastAPI backend server for the VBS content-based video retrieval system.
Endpoints for search, browsing, DRES submission, and video streaming.
"""

import os
import io
import base64
import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Query, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image

from search_engine import SearchEngine
from dres_client import DRESClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="VBS Retrieval System", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

# ----- Global instances -----
engine: SearchEngine = None
dres: DRESClient = DRESClient()

KEYFRAMES_DIR = os.environ.get("KEYFRAMES_DIR", "data/keyframes")
VIDEOS_SMALL_DIR = os.environ.get("VIDEOS_SMALL_DIR", "data/videos_small")
DB_PATH = os.environ.get("DB_PATH", "data/vbs.db")
INDEX_PATH = os.environ.get("INDEX_PATH", "data/faiss.index")


@app.on_event("startup")
async def startup():
    global engine
    logger.info("Loading search engine…")
    engine = SearchEngine(db_path=DB_PATH, index_path=INDEX_PATH)
    logger.info("Ready.")


# -------- Static files --------
if os.path.exists(KEYFRAMES_DIR):
    app.mount("/keyframes", StaticFiles(directory=KEYFRAMES_DIR), name="keyframes")
if os.path.exists(VIDEOS_SMALL_DIR):
    app.mount("/videos", StaticFiles(directory=VIDEOS_SMALL_DIR), name="videos")

# -------- Models --------
class DRESLogin(BaseModel):
    username: str
    password: str
    base_url: str = "https://vbs.videobrowsing.org"

class SubmitRequest(BaseModel):
    video_id: Optional[str] = None
    start_ms: Optional[int] = None
    end_ms: Optional[int] = None
    text: Optional[str] = None
    task_name: Optional[str] = None
    evaluation_id: Optional[str] = None


# -------- Search --------
@app.get("/api/search")
async def search(
    q: str = Query(..., description="Text query"),
    top_k: int = Query(20, ge=1, le=100),
    mode: str = Query("hybrid", enum=["semantic", "metadata", "hybrid", "speech"])
):
    if engine is None:
        raise HTTPException(503, "Engine not ready")
    if mode == "semantic":
        results = engine.search_by_text(q, top_k)
    elif mode == "metadata":
        results = engine.search_metadata(q, top_k)
    elif mode == "speech":
        results = engine.search_transcripts(q, top_k)
    else:
        results = engine.hybrid_search(q, top_k)
    return {"results": results, "count": len(results)}


@app.post("/api/search/image")
async def search_by_image(
    file: UploadFile = File(...),
    top_k: int = Query(20, ge=1, le=100)
):
    if engine is None:
        raise HTTPException(503, "Engine not ready")
    data = await file.read()
    img = Image.open(io.BytesIO(data)).convert("RGB")
    results = engine.search_by_image(img, top_k)
    return {"results": results, "count": len(results)}


@app.get("/api/similar/{shot_id}")
async def similar_shots(shot_id: int, top_k: int = Query(20, ge=1, le=100)):
    if engine is None:
        raise HTTPException(503, "Engine not ready")
    results = engine.search_by_shot_id(shot_id, top_k)
    return {"results": results, "count": len(results)}


# -------- Browse --------
@app.get("/api/videos")
async def list_videos():
    if engine is None:
        raise HTTPException(503, "Engine not ready")
    return {"videos": engine.list_all_videos()}


@app.get("/api/videos/{video_id}/shots")
async def get_shots(video_id: str):
    if engine is None:
        raise HTTPException(503, "Engine not ready")
    shots = engine.get_video_shots(video_id)
    return {"video_id": video_id, "shots": shots, "count": len(shots)}


@app.get("/api/shots/{shot_id}")
async def get_shot(shot_id: int):
    if engine is None:
        raise HTTPException(503, "Engine not ready")
    row = engine.db.get_shot_by_id(shot_id)
    if not row:
        raise HTTPException(404, "Shot not found")
    return {
        "shot_id": row[0], "video_id": row[1], "shot_index": row[2],
        "start_frame": row[3], "end_frame": row[4],
        "start_ms": row[5], "end_ms": row[6],
        "keyframe_path": row[7], "fps": row[8], "filename": row[9]
    }


# -------- DRES --------
@app.post("/api/dres/login")
async def dres_login(body: DRESLogin):
    dres.base_url = body.base_url
    ok = dres.login(body.username, body.password)
    if not ok:
        raise HTTPException(401, "DRES login failed")
    eval_id = dres.get_active_evaluation()
    return {"ok": True, "evaluation_id": eval_id, "token": dres.session_token[:8] + "…"}


@app.get("/api/dres/task")
async def dres_current_task():
    task = dres.get_current_task()
    return {"task": task}


@app.post("/api/dres/submit")
async def dres_submit(body: SubmitRequest):
    result = dres.submit(body.video_id, body.start_ms, body.end_ms,
                         text=body.text, task_name=body.task_name,
                         evaluation_id=body.evaluation_id)
    if not result.get("ok"):
        raise HTTPException(400, result.get("error", "Submit failed"))
    return result


@app.get("/api/dres/evaluations")
async def dres_evaluations():
    evals = dres.list_evaluations()
    return {"evaluations": [{"id": e.get("id"), "name": e.get("name")} for e in evals]}


@app.post("/api/dres/set_evaluation")
async def dres_set_evaluation(body: dict):
    eid = body.get("evaluation_id")
    if not eid:
        raise HTTPException(400, "evaluation_id required")
    dres.evaluation_id = eid
    return {"ok": True, "evaluation_id": eid}


@app.get("/api/dres/status")
async def dres_status():
    logged_in = dres.session_token is not None
    return {
        "logged_in": logged_in,
        "evaluation_id": dres.evaluation_id,
        "base_url": dres.base_url
    }


# -------- Video streaming --------
@app.get("/api/video/{video_id}")
async def stream_video(video_id: str):
    path = os.path.join(VIDEOS_SMALL_DIR, video_id + ".mp4")
    if not os.path.exists(path):
        raise HTTPException(404, f"Video {video_id} not found")
    return FileResponse(path, media_type="video/mp4")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
