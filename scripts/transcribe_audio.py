"""
Trascrizione audio dei video con Whisper.
Passo ADDITIVO: non tocca embedding, keyframe o indice FAISS.
Aggiunge una tabella 'transcripts' al database esistente e la popola.

Uso:
    python transcribe_audio.py --videos V3C1_200

Richiede:
    pip install openai-whisper
    (ffmpeg deve essere installato, lo hai gia)
"""

import os
import sqlite3
import argparse
import subprocess
import tempfile
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DB_PATH = "data/vbs.db"


def ensure_table(conn):
    """Crea la tabella delle trascrizioni se non esiste."""
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS transcripts (
        video_id   TEXT PRIMARY KEY,
        text       TEXT,
        language   TEXT
    );
    -- indice full-text per ricerche veloci sul parlato
    CREATE VIRTUAL TABLE IF NOT EXISTS transcripts_fts
        USING fts5(video_id, text);
    """)
    conn.commit()


def extract_audio(video_path: str, out_wav: str) -> bool:
    """Estrae l'audio del video in un file WAV mono 16kHz (formato ideale per Whisper)."""
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-ac", "1", "-ar", "16000",
        "-f", "wav", out_wav
    ]
    r = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    return r.returncode == 0 and os.path.exists(out_wav)


def already_done(conn, video_id: str) -> bool:
    row = conn.execute("SELECT 1 FROM transcripts WHERE video_id=?", (video_id,)).fetchone()
    return row is not None


def main():
    parser = argparse.ArgumentParser(description="Trascrive l'audio dei video con Whisper")
    parser.add_argument("--videos", required=True, help="Cartella con i video originali")
    parser.add_argument("--model", default="base",
                        help="Modello Whisper: tiny, base, small, medium (default: base)")
    parser.add_argument("--db", default=DB_PATH, help="Percorso del database")
    args = parser.parse_args()

    # Import ritardato: cosi lo script parte anche se whisper non e installato,
    # dando un messaggio chiaro.
    try:
        import whisper
    except ImportError:
        logger.error("Whisper non installato. Esegui: pip install openai-whisper")
        return

    logger.info(f"Caricamento modello Whisper '{args.model}' (puo richiedere un momento la prima volta)...")
    model = whisper.load_model(args.model)
    logger.info("Modello caricato.")

    conn = sqlite3.connect(args.db)
    ensure_table(conn)

    videos = sorted(Path(args.videos).rglob("*.mp4"))
    logger.info(f"Trovati {len(videos)} video da trascrivere.")

    for i, vpath in enumerate(videos, 1):
        video_id = vpath.stem
        if already_done(conn, video_id):
            logger.info(f"[{i}/{len(videos)}] [SKIP] {video_id} gia trascritto")
            continue

        with tempfile.TemporaryDirectory() as tmp:
            wav = os.path.join(tmp, "audio.wav")
            if not extract_audio(str(vpath), wav):
                logger.warning(f"[{i}/{len(videos)}] [SKIP] {video_id}: nessun audio estraibile")
                # salviamo comunque una riga vuota per non riprovarlo ogni volta
                conn.execute("INSERT OR REPLACE INTO transcripts VALUES (?,?,?)",
                             (video_id, "", "none"))
                conn.commit()
                continue

            try:
                result = model.transcribe(wav, fp16=False)
                text = (result.get("text") or "").strip()
                lang = result.get("language", "unknown")
            except Exception as e:
                logger.error(f"[{i}/{len(videos)}] Errore su {video_id}: {e}")
                continue

        conn.execute("INSERT OR REPLACE INTO transcripts VALUES (?,?,?)",
                     (video_id, text, lang))
        conn.execute("INSERT INTO transcripts_fts (video_id, text) VALUES (?,?)",
                     (video_id, text))
        conn.commit()
        preview = text[:70].replace("\n", " ")
        logger.info(f"[{i}/{len(videos)}] [OK] {video_id} ({lang}): {preview}...")

    conn.close()
    logger.info("Trascrizione completata.")


if __name__ == "__main__":
    main()
