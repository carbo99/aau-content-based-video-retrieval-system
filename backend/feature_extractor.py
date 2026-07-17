"""
Feature extraction using SigLIP2 (google/siglip-base-patch16-256).
Extracts visual embeddings from keyframes for CBVR.
"""

import os
import json
import sqlite3
import numpy as np
from pathlib import Path
from PIL import Image
import torch
from transformers import AutoProcessor, AutoModel
import cv2
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODEL_ID = "google/siglip-base-patch16-256"
DB_PATH = "data/vbs.db"
KEYFRAMES_DIR = "data/keyframes"
FEATURES_DIR = "data/features"
VIDEOS_DIR = "data/videos_small"


class SigLIP2Extractor:
    def __init__(self, model_id: str = MODEL_ID, device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading SigLIP2 model {model_id} on {self.device}")
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_id, trust_remote_code=True).to(self.device)
        self.model.eval()
        logger.info("SigLIP2 model loaded.")

    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        outputs = self.model.get_image_features(**inputs)
        emb = outputs / outputs.norm(dim=-1, keepdim=True)
        return emb.cpu().numpy().astype(np.float32).flatten()

    @torch.no_grad()
    def encode_text(self, text: str) -> np.ndarray:
        inputs = self.processor(text=[text], return_tensors="pt", padding="max_length",
                                 truncation=True, max_length=64).to(self.device)
        outputs = self.model.get_text_features(**inputs)
        emb = outputs / outputs.norm(dim=-1, keepdim=True)
        return emb.cpu().numpy().astype(np.float32).flatten()

    @torch.no_grad()
    def encode_images_batch(self, images: list, batch_size: int = 16) -> np.ndarray:
        all_embs = []
        for i in range(0, len(images), batch_size):
            batch = images[i:i+batch_size]
            inputs = self.processor(images=batch, return_tensors="pt",
                                    padding=True).to(self.device)
            outputs = self.model.get_image_features(**inputs)
            emb = outputs / outputs.norm(dim=-1, keepdim=True)
            all_embs.append(emb.cpu().numpy().astype(np.float32))
        return np.vstack(all_embs)


class DatabaseManager:
    def __init__(self, db_path: str = DB_PATH):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._create_tables()

    def _create_tables(self):
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS videos (
            video_id   TEXT PRIMARY KEY,
            filename   TEXT,
            fps        REAL,
            width      INTEGER,
            height     INTEGER,
            duration   REAL,
            metadata   TEXT
        );
        CREATE TABLE IF NOT EXISTS shots (
            shot_id      INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id     TEXT,
            shot_index   INTEGER,
            start_frame  INTEGER,
            end_frame    INTEGER,
            start_ms     INTEGER,
            end_ms       INTEGER,
            keyframe_path TEXT,
            FOREIGN KEY(video_id) REFERENCES videos(video_id)
        );
        CREATE TABLE IF NOT EXISTS features (
            shot_id   INTEGER PRIMARY KEY,
            embedding BLOB,
            FOREIGN KEY(shot_id) REFERENCES shots(shot_id)
        );
        """)
        self.conn.commit()

    def insert_video(self, video_id, filename, fps, width, height, duration, metadata="{}"):
        self.conn.execute("""
            INSERT OR REPLACE INTO videos VALUES (?,?,?,?,?,?,?)
        """, (video_id, filename, fps, width, height, duration, metadata))
        self.conn.commit()

    def insert_shot(self, video_id, shot_index, start_frame, end_frame,
                    start_ms, end_ms, keyframe_path) -> int:
        cur = self.conn.execute("""
            INSERT INTO shots (video_id, shot_index, start_frame, end_frame,
                               start_ms, end_ms, keyframe_path)
            VALUES (?,?,?,?,?,?,?)
        """, (video_id, shot_index, start_frame, end_frame, start_ms, end_ms, keyframe_path))
        self.conn.commit()
        return cur.lastrowid

    def insert_feature(self, shot_id: int, embedding: np.ndarray):
        self.conn.execute("""
            INSERT OR REPLACE INTO features VALUES (?,?)
        """, (shot_id, embedding.tobytes()))
        self.conn.commit()

    def get_all_shots(self):
        return self.conn.execute("""
            SELECT s.shot_id, s.video_id, s.shot_index, s.start_frame, s.end_frame,
                   s.start_ms, s.end_ms, s.keyframe_path
            FROM shots s
        """).fetchall()

    def get_all_features(self):
        rows = self.conn.execute("""
            SELECT f.shot_id, f.embedding FROM features f
        """).fetchall()
        ids, embs = [], []
        for shot_id, blob in rows:
            ids.append(shot_id)
            embs.append(np.frombuffer(blob, dtype=np.float32))
        return ids, np.array(embs) if embs else np.array([])

    def get_shot_by_id(self, shot_id: int):
        return self.conn.execute("""
            SELECT s.*, v.fps, v.filename
            FROM shots s JOIN videos v ON s.video_id = v.video_id
            WHERE s.shot_id = ?
        """, (shot_id,)).fetchone()

    def get_video(self, video_id: str):
        return self.conn.execute(
            "SELECT * FROM videos WHERE video_id=?", (video_id,)
        ).fetchone()

    def search_shots_by_text(self, query: str, top_k: int = 20):
        """Full-text fallback search on video metadata."""
        like = f"%{query}%"
        return self.conn.execute("""
            SELECT s.shot_id, s.video_id, s.shot_index, s.start_ms, s.end_ms,
                   s.keyframe_path, v.metadata
            FROM shots s JOIN videos v ON s.video_id = v.video_id
            WHERE v.metadata LIKE ?
            LIMIT ?
        """, (like, top_k)).fetchall()

    def close(self):
        self.conn.close()


def extract_keyframe(cap: cv2.VideoCapture, frame_no: int) -> Image.Image | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    ret, frame = cap.read()
    if not ret:
        return None
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(frame_rgb)


def process_video(video_path: str, scenes_data: dict, extractor: SigLIP2Extractor,
                  db: DatabaseManager, keyframes_dir: str, metadata: dict = None):
    video_id = Path(video_path).stem
    if db.get_video(video_id) is not None:
        logger.info(f"[SKIP] {video_id} already in DB")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.warning(f"Cannot open {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps

    db.insert_video(video_id, os.path.basename(video_path), fps, width, height, duration,
                    json.dumps(metadata or {}))

    scenes = scenes_data.get(video_id, [])
    if not scenes:
        # fallback: single shot
        scenes = [[0, max(0, total_frames - 1)]]

    kf_dir = os.path.join(keyframes_dir, video_id)
    os.makedirs(kf_dir, exist_ok=True)

    images, shot_ids = [], []
    for idx, (start_f, end_f) in enumerate(scenes):
        mid_frame = (start_f + end_f) // 2
        img = extract_keyframe(cap, mid_frame)
        if img is None:
            continue
        kf_path = os.path.join(kf_dir, f"shot_{idx:04d}.jpg")
        img.save(kf_path, quality=85)
        start_ms = int(start_f / fps * 1000)
        end_ms = int(end_f / fps * 1000)
        shot_id = db.insert_shot(video_id, idx, start_f, end_f, start_ms, end_ms, kf_path)
        images.append(img)
        shot_ids.append(shot_id)
        if len(images) >= 32:
            embs = extractor.encode_images_batch(images)
            for sid, emb in zip(shot_ids, embs):
                db.insert_feature(sid, emb)
            images, shot_ids = [], []

    if images:
        embs = extractor.encode_images_batch(images)
        for sid, emb in zip(shot_ids, embs):
            db.insert_feature(sid, emb)

    cap.release()
    logger.info(f"[DONE] {video_id}: {len(scenes)} shots processed")


def load_scenes(scenes_zip_path: str) -> dict:
    """
    Parses TransNet2 scene info. Expects a zip with per-video CSV files
    where each line is: start_frame,end_frame
    Returns dict: {video_id: [[start, end], ...]}
    """
    import zipfile, csv, io
    scenes = {}
    with zipfile.ZipFile(scenes_zip_path) as zf:
        for name in zf.namelist():
            if name.endswith(".txt") or name.endswith(".csv"):
                video_id = Path(name).stem.replace(".mp4.scenes", "").replace(".scenes", "")
                content = zf.read(name).decode("utf-8", errors="replace")
                shots = []
                for line in content.strip().splitlines():
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        try:
                            shots.append([int(parts[0]), int(parts[1])])
                        except ValueError:
                            pass
                scenes[video_id] = shots
    return scenes


def build_index(db: DatabaseManager, index_path: str = "data/faiss.index"):
    """Build a FAISS flat-L2 index (cosine sim via normalized vectors)."""
    try:
        import faiss
    except ImportError:
        logger.warning("faiss not installed – using numpy fallback search.")
        return None

    ids, embs = db.get_all_features()
    if embs.size == 0:
        return None
    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner product = cosine for unit vectors
    index.add(embs)
    faiss.write_index(index, index_path)
    np.save(index_path + ".ids.npy", np.array(ids))
    logger.info(f"FAISS index built: {index.ntotal} vectors, dim={dim}")
    return index


def run_pipeline(videos_dir: str, scenes_zip: str, metadata_dir: str = None):
    os.makedirs(KEYFRAMES_DIR, exist_ok=True)
    os.makedirs(FEATURES_DIR, exist_ok=True)
    os.makedirs(VIDEOS_DIR, exist_ok=True)

    extractor = SigLIP2Extractor()
    db = DatabaseManager(DB_PATH)
    scenes = load_scenes(scenes_zip) if os.path.exists(scenes_zip) else {}

    video_files = sorted(Path(videos_dir).glob("**/*.mp4")) + \
                  sorted(Path(videos_dir).glob("**/*.avi")) + \
                  sorted(Path(videos_dir).glob("**/*.mov"))

    for vf in video_files:
        meta = {}
        if metadata_dir:
            meta_file = os.path.join(metadata_dir, vf.stem + ".json")
            if os.path.exists(meta_file):
                with open(meta_file) as f:
                    meta = json.load(f)
        process_video(str(vf), scenes, extractor, db, KEYFRAMES_DIR, meta)

    build_index(db)
    db.close()
    logger.info("Pipeline complete.")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--videos", required=True, help="Directory with original videos")
    p.add_argument("--scenes", required=True, help="Path to scenes_v3c1_200.zip")
    p.add_argument("--metadata", default=None, help="Optional metadata JSON dir")
    args = p.parse_args()
    run_pipeline(args.videos, args.scenes, args.metadata)
