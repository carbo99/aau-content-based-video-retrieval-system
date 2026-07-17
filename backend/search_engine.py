"""
Search engine: combines SigLIP2 semantic search + metadata full-text search.
Supports FAISS (fast) with numpy fallback.
"""

import numpy as np
import os
import logging
from feature_extractor import SigLIP2Extractor, DatabaseManager, MODEL_ID, DB_PATH

logger = logging.getLogger(__name__)


class SearchEngine:
    def __init__(self, db_path: str = DB_PATH,
                 index_path: str = "data/faiss.index",
                 model_id: str = MODEL_ID):
        self.db = DatabaseManager(db_path)
        self.extractor = SigLIP2Extractor(model_id)
        self.index = None
        self.index_ids = None
        self._load_index(index_path)
        # If no FAISS index, load embeddings into RAM
        if self.index is None:
            logger.info("Loading embeddings into memory (numpy fallback).")
            self.np_ids, self.np_embs = self.db.get_all_features()
            self.np_ids = np.array(self.np_ids)
        else:
            self.np_ids = None
            self.np_embs = None

    def _load_index(self, index_path: str):
        try:
            import faiss
            if os.path.exists(index_path):
                self.index = faiss.read_index(index_path)
                ids_path = index_path + ".ids.npy"
                self.index_ids = np.load(ids_path) if os.path.exists(ids_path) else None
                logger.info(f"FAISS index loaded: {self.index.ntotal} vectors")
        except ImportError:
            logger.warning("faiss not available.")

    def search_by_text(self, query: str, top_k: int = 20) -> list[dict]:
        text_emb = self.extractor.encode_text(query)
        return self._search_vector(text_emb, top_k)

    def search_by_image(self, image, top_k: int = 20) -> list[dict]:
        img_emb = self.extractor.encode_image(image)
        return self._search_vector(img_emb, top_k)

    def search_by_shot_id(self, shot_id: int, top_k: int = 20) -> list[dict]:
        row = self.db.conn.execute(
            "SELECT embedding FROM features WHERE shot_id=?", (shot_id,)
        ).fetchone()
        if row is None:
            return []
        emb = np.frombuffer(row[0], dtype=np.float32)
        return self._search_vector(emb, top_k)

    def _search_vector(self, query_emb: np.ndarray, top_k: int) -> list[dict]:
        query_emb = query_emb / (np.linalg.norm(query_emb) + 1e-9)

        if self.index is not None and self.index_ids is not None:
            scores, indices = self.index.search(query_emb.reshape(1, -1), top_k)
            scores = scores[0]
            raw_ids = self.index_ids[indices[0]]
        else:
            if self.np_embs is None or len(self.np_embs) == 0:
                return []
            sims = self.np_embs @ query_emb
            top_idx = np.argsort(-sims)[:top_k]
            raw_ids = self.np_ids[top_idx]
            scores = sims[top_idx]

        results = []
        for shot_id, score in zip(raw_ids.tolist(), scores.tolist()):
            row = self.db.get_shot_by_id(int(shot_id))
            if row:
                results.append(self._row_to_dict(row, score))
        return results

    def _row_to_dict(self, row, score: float) -> dict:
        # row: shot_id, video_id, shot_index, start_frame, end_frame,
        #       start_ms, end_ms, keyframe_path, fps, filename
        return {
            "shot_id": row[0],
            "video_id": row[1],
            "shot_index": row[2],
            "start_frame": row[3],
            "end_frame": row[4],
            "start_ms": row[5],
            "end_ms": row[6],
            "keyframe_path": row[7],
            "fps": row[8],
            "filename": row[9],
            "score": round(float(score), 4),
        }

    def search_metadata(self, query: str, top_k: int = 20) -> list[dict]:
        rows = self.db.search_shots_by_text(query, top_k)
        return [
            {
                "shot_id": r[0], "video_id": r[1], "shot_index": r[2],
                "start_ms": r[3], "end_ms": r[4], "keyframe_path": r[5],
                "score": 0.0
            }
            for r in rows
        ]

    def hybrid_search(self, query: str, top_k: int = 20) -> list[dict]:
        """Combine visual + metadata search, re-rank by score."""
        visual = self.search_by_text(query, top_k)
        meta = self.search_metadata(query, top_k // 2)
        seen = {r["shot_id"] for r in visual}
        for r in meta:
            if r["shot_id"] not in seen:
                r["score"] = 0.1
                visual.append(r)
                seen.add(r["shot_id"])
        return sorted(visual, key=lambda x: -x["score"])[:top_k]

    def get_video_shots(self, video_id: str) -> list[dict]:
        rows = self.db.conn.execute("""
            SELECT s.shot_id, s.video_id, s.shot_index, s.start_frame, s.end_frame,
                   s.start_ms, s.end_ms, s.keyframe_path, v.fps, v.filename
            FROM shots s JOIN videos v ON s.video_id = v.video_id
            WHERE s.video_id=? ORDER BY s.shot_index
        """, (video_id,)).fetchall()
        return [self._row_to_dict(r, 1.0) for r in rows]

    def list_all_videos(self) -> list[dict]:
        rows = self.db.conn.execute("""
            SELECT video_id, filename, fps, width, height, duration, metadata
            FROM videos ORDER BY video_id
        """).fetchall()
        return [
            {"video_id": r[0], "filename": r[1], "fps": r[2],
             "width": r[3], "height": r[4], "duration": r[5],
             "metadata": r[6]}
            for r in rows
        ]

    def search_transcripts(self, query: str, top_k: int = 20) -> list[dict]:
        """
        Cerca nel parlato dei video (trascrizioni Whisper).
        Restituisce il primo shot di ogni video che contiene la query,
        cosi da poterlo aprire nel player e ascoltare l'audio.
        Funziona solo se e stata eseguita la trascrizione (transcribe_audio.py).
        """
        # Verifica che la tabella delle trascrizioni esista
        try:
            has = self.db.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='transcripts_fts'"
            ).fetchone()
            if not has:
                return []
        except Exception:
            return []

        try:
            # Ricerca full-text sul parlato
            rows = self.db.conn.execute("""
                SELECT video_id, snippet(transcripts_fts, 1, '[', ']', '...', 12) AS snip
                FROM transcripts_fts
                WHERE transcripts_fts MATCH ?
                LIMIT ?
            """, (query, top_k)).fetchall()
        except Exception:
            # fallback semplice con LIKE se la query FTS non e valida
            like = f"%{query}%"
            rows = self.db.conn.execute("""
                SELECT video_id, substr(text, 1, 120) FROM transcripts
                WHERE text LIKE ? LIMIT ?
            """, (like, top_k)).fetchall()

        results = []
        for video_id, snip in rows:
            # prendi il primo shot del video come punto d'ingresso
            shot = self.db.conn.execute("""
                SELECT s.shot_id, s.video_id, s.shot_index, s.start_frame, s.end_frame,
                       s.start_ms, s.end_ms, s.keyframe_path, v.fps, v.filename
                FROM shots s JOIN videos v ON s.video_id = v.video_id
                WHERE s.video_id=? ORDER BY s.shot_index LIMIT 1
            """, (video_id,)).fetchone()
            if shot:
                d = self._row_to_dict(shot, 1.0)
                d["transcript_snippet"] = snip
                results.append(d)
        return results
