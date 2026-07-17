# Content-Based Video Retrieval System

A search engine for video. Instead of looking up clips by filename or tags, you describe what you're after — in words or with an example image — and the system finds the matching moments across a collection of ~200 videos (roughly 25 hours, ~14,000 shots).

Built for the [Video Browser Showdown](https://videobrowsershowdown.org/) setting as part of a university course on video analysis with deep learning. It connects to the official DRES evaluation server, so it works end-to-end: search, preview, submit.

![status](https://img.shields.io/badge/status-working-brightgreen)
![python](https://img.shields.io/badge/python-3.11-blue)

![Search results](docs/search-results.png)
*Semantic search for "dragon" — the system finds drawings, sculptures and 3D renders alike, matching the concept rather than keywords.*

---

## The idea

The whole thing rests on one trick: a vision-language model (SigLIP2) maps both images and text into the *same* 768-dimensional vector space. A picture of a dog and the phrase "a dog" land close together. Once everything — every keyframe, every query — is a vector in that shared space, searching is just finding nearest neighbours.

That's why the same engine handles a typed sentence, an uploaded image, or "find me more shots like this one" without any special-casing.

## Architecture

```
┌────────────────────────────────────────────────────────────┐
│                          FRONTEND                          │
│           frontend/index.html  (pure HTML/CSS/JS)          │
│   Search bar │ Image upload │ Video browser │ DRES submit  │
└─────────────────────────┬──────────────────────────────────┘
                          │  REST API (HTTP)
┌─────────────────────────▼──────────────────────────────────┐
│                     BACKEND (FastAPI)                       │
│                     backend/server.py                       │
│   /api/search  │  /api/similar  │  /api/dres/*  │  /videos  │
└──────┬──────────────────────┬───────────────────────────────┘
       │                      │
┌──────▼───────┐   ┌──────────▼──────────────────────┐
│   SigLIP2    │   │   SQLite DB  +  FAISS index      │
│  embeddings  │   │   data/vbs.db / data/faiss.index │
└──────────────┘   └─────────────────────────────────┘
```

Three moving parts:

**1. Offline analysis** (run once) — reads shot boundaries from TransNet2, grabs the middle frame of each shot as its keyframe, embeds it with SigLIP2, and stores everything in SQLite plus a FAISS index. Slow (hours), but you only pay for it once.

**2. The search server** — a FastAPI backend that stays running. Turns a query into a vector, asks FAISS for the closest shots, returns them in milliseconds.

**3. The interface** — a single-page web GUI. Search, results grid, a video player that jumps straight to the selected shot, one-click submission to DRES.

## What you can do with it

- **Text search** — "a person playing an electric guitar in a dark room"
- **Image search** — upload a frame, get visually similar shots
- **Similarity search** — pivot from one shot to related ones
- **Shot-by-shot browsing** — step through any single video
- **Speech search** — search what people *say*, not just what's on screen (see below)
- **DRES submission** — send the video + time interval to the evaluation server

## Speech search (audio extension)

The core system only looks at pixels, which means it's blind to anything spoken but not shown — a question like *"what's the name of the actor who drove a cab in NYC?"* has its answer in the audio, nowhere in the frames.

So there's an optional transcription pass with [Whisper](https://github.com/openai/whisper): it pulls the audio from each video, transcribes it, and stores the text in a full-text index. A "Speech" search mode then finds videos by spoken content. It's additive — it doesn't touch the visual embeddings, and everything works fine without it.

![Detail and submission](docs/detail-submit.png)
*Searching "man playing guitar" surfaces guitarists across wildly different settings. Clicking a result opens the detail panel: the player jumps straight to the shot, and the start/end interval can be narrowed by hand before submitting.*

---

## Getting it running

### Requirements

- Python 3.11
- [ffmpeg](https://ffmpeg.org/) (video transcoding + audio extraction)
- The V3C1 video subset and its shot-boundary files (not included — it's a licensed dataset)

### Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Transcode the videos (once)

```bash
python scripts/transcode_videos.py \
  --input /path/to/v3c1_200_videos \
  --output data/videos_small
```

### 2. Build the index (once, a few hours on CPU)

```bash
cd backend
python feature_extractor.py \
  --videos /path/to/v3c1_200_videos \
  --scenes /path/to/scenes_v3c1_200.zip
cd ..
```

This populates `data/vbs.db` and `data/faiss.index`.

### 3. (Optional) Transcribe the audio

```bash
pip install openai-whisper
python scripts/transcribe_audio.py --videos /path/to/v3c1_200_videos --model base
```

Resumable — stop with Ctrl+C and it picks up where it left off.

### 4. Run it

Two terminals:

```bash
# Terminal 1 — the API
cd backend
uvicorn server:app --host 0.0.0.0 --port 8000

# Terminal 2 — serve the GUI
cd frontend
python -m http.server 3000
```

Then open `http://localhost:3000/index.html`.

> On CPU-only machines, set `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` before running — it avoids a segfault in model inference on some setups.

---

## Project layout

```
backend/
  feature_extractor.py   # offline pipeline: shots -> keyframes -> embeddings -> index
  search_engine.py       # search logic (text, image, similarity, speech)
  server.py              # FastAPI REST endpoints
  dres_client.py         # talks to the DRES evaluation server
frontend/
  index.html             # the whole GUI (HTML + CSS + JS in one file)
scripts/
  transcode_videos.py    # ffmpeg 480p conversion
  transcribe_audio.py    # Whisper transcription (optional)
requirements.txt
run.sh
```

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET  | `/api/search?q=&top_k=&mode=` | Text / semantic / hybrid / speech search |
| POST | `/api/search/image` | Image-upload similarity search |
| GET  | `/api/similar/{shot_id}` | Find similar shots |
| GET  | `/api/videos` | List all videos |
| GET  | `/api/videos/{id}/shots` | Browse all shots of a video |
| GET  | `/api/video/{id}` | Stream a video for the player |
| POST | `/api/dres/login` | Authenticate with DRES |
| GET  | `/api/dres/evaluations` | List active evaluations |
| POST | `/api/dres/set_evaluation` | Pick the active evaluation |
| GET  | `/api/dres/task` | Current active task |
| POST | `/api/dres/submit` | Submit an answer to DRES |

## Tech choices, briefly

- **SigLIP2** over CLIP — the sigmoid loss gives cleaner image-text alignment for retrieval, and it runs acceptably on CPU.
- **FAISS `IndexFlatIP`** — with ~14k vectors, an exact index is both simple and fast. Normalised vectors make inner product equal to cosine similarity. Falls back to NumPy if FAISS isn't available.
- **SQLite** — no server to run, plenty for this scale, and it gives FTS5 for free (which is what the speech search uses).
- **Single-file frontend** — no build step, no framework. For a tool this size it keeps things portable.

## DRES scoring, in short

Finding the right *video* isn't enough — the submitted time interval has to overlap the hidden target segment. Faster correct answers score higher (up to 1000 points), and wrong submissions carry a penalty. That temporal precision is why the GUI lets you narrow the start/end of a submission by hand.

## Known limits

- Search quality is only as good as the keyframe. If the key moment isn't near the centre of its shot, it can be missed — coarse segmentation on a few videos was a real source of misses.
- The Vimeo metadata wasn't part of the dataset I had, so metadata text search is effectively empty — the speech extension is what fills that gap.

## Acknowledgements

Built for the *Image and Video Analysis with Deep Learning* course. Uses the V3C1 dataset, SigLIP2 by Google, FAISS by Meta, and Whisper by OpenAI.
