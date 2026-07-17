#!/usr/bin/env python3
"""
Transcode original V3C videos to small 480p versions for fast GUI playback.
Uses ffmpeg. Run AFTER downloading the dataset.
"""

import os
import subprocess
import argparse
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


def transcode_video(src: str, dst: str, width: int = 854, height: int = 480,
                    crf: int = 28, preset: str = "fast"):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", src,
        "-vf", f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
               f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
        "-c:v", "libx264", "-crf", str(crf), "-preset", preset,
        "-c:a", "aac", "-b:a", "96k",
        "-movflags", "+faststart",
        dst
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        logger.error(f"ffmpeg error for {src}: {result.stderr[-200:]}")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Transcode V3C videos to 480p")
    parser.add_argument("--input", required=True, help="Input video directory")
    parser.add_argument("--output", default="data/videos_small",
                        help="Output directory (default: data/videos_small)")
    parser.add_argument("--width", type=int, default=854)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--crf", type=int, default=28, help="CRF quality (lower=better)")
    parser.add_argument("--preset", default="fast", help="x264 preset")
    parser.add_argument("--workers", type=int, default=2,
                        help="Parallel transcoding workers")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    video_files = (
        list(input_path.rglob("*.mp4")) +
        list(input_path.rglob("*.avi")) +
        list(input_path.rglob("*.mov")) +
        list(input_path.rglob("*.mkv"))
    )
    logger.info(f"Found {len(video_files)} videos to transcode.")

    from concurrent.futures import ThreadPoolExecutor, as_completed
    tasks = []
    for vf in video_files:
        dst = output_path / (vf.stem + ".mp4")
        if dst.exists():
            logger.info(f"[SKIP] {vf.stem} already transcoded")
            continue
        tasks.append((str(vf), str(dst)))

    def do_transcode(args_tuple):
        src, dst = args_tuple
        ok = transcode_video(src, dst, args.width, args.height, args.crf, args.preset)
        return src, ok

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(do_transcode, t): t for t in tasks}
        for i, future in enumerate(as_completed(futures), 1):
            src, ok = future.result()
            status = "OK" if ok else "FAIL"
            logger.info(f"[{i}/{len(tasks)}] [{status}] {Path(src).name}")

    logger.info("Transcoding complete.")


if __name__ == "__main__":
    main()
