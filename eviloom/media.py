"""Image and video helpers (ffmpeg / ffprobe / Pillow).

``video_duration`` and ``extract_frames`` are adapted from
``memqa/mem_processor/video/utils.py`` of ATM-Bench
(https://github.com/JingbiaoMei/ATM-Bench, MIT License).
"""

from __future__ import annotations

import base64
import io
import json
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence

log = logging.getLogger(__name__)

IMAGE_EXTENSIONS = (".bmp", ".dng", ".jpeg", ".jpg", ".png", ".tiff", ".webp")
VIDEO_EXTENSIONS = (".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm")


def find_media_file(root: Path, item_id: str, extensions: Sequence[str]) -> Optional[Path]:
    """``root/item_id`` if it exists, else ``root/<stem><ext>`` for the first matching extension."""
    candidate = root / item_id
    if candidate.exists():
        return candidate
    stem = Path(item_id).stem
    for extension in extensions:
        path = root / f"{stem}{extension}"
        if path.exists():
            return path
    return None


def resolve_media(item_id: str, image_dir: Path, video_dir: Path):
    """Return ``(modality, path)`` for a media item, preferring a video when both exist."""
    lowered = item_id.lower()
    declared = ("video" if lowered.endswith(VIDEO_EXTENSIONS)
                else "image" if lowered.endswith(IMAGE_EXTENSIONS) else "unknown")
    video = find_media_file(video_dir, item_id, VIDEO_EXTENSIONS)
    image = find_media_file(image_dir, item_id, IMAGE_EXTENSIONS)
    if declared == "video" and video:
        return "video", video
    if declared == "image" and image:
        return "image", image
    if video:
        return "video", video
    if image:
        return "image", image
    return None, None


def video_duration(video_path: Path) -> float:
    """Container duration in seconds according to ffprobe (0.0 when unknown)."""
    result = subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json",
                             "-show_format", "-show_streams", str(video_path)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        return 0.0
    try:
        return float(json.loads(result.stdout).get("format", {}).get("duration", 0))
    except (ValueError, TypeError, json.JSONDecodeError):
        return 0.0


def extract_frames(video_path: Path, num_frames: int, output_dir: Path,
                   strategy: str = "uniform") -> List[Path]:
    """Extract ``num_frames`` JPEG frames; ``uniform`` samples at i * d / (n + 1)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    duration = video_duration(video_path)
    if duration <= 0:
        log.warning("Could not determine duration for %s", video_path)
        duration, num_frames = 1.0, 1
    if strategy == "start_middle_end":
        timestamps = [0.1, duration / 2, duration - 0.1]
    else:
        timestamps = [i * duration / (num_frames + 1) for i in range(1, num_frames + 1)]
    frames: List[Path] = []
    for i, timestamp in enumerate(timestamps):
        frame_path = output_dir / f"frame_{i:03d}.jpg"
        subprocess.run(["ffmpeg", "-y", "-ss", str(timestamp), "-i", str(video_path),
                        "-vframes", "1", "-q:v", "2", str(frame_path)], capture_output=True, text=True)
        if frame_path.exists():
            frames.append(frame_path)
        else:
            log.warning("Failed to extract frame at %ss from %s", timestamp, video_path)
    return frames


def extract_first_frame(video_path: Path, output_dir: Path) -> Optional[Path]:
    """The frame at 0.1 s, used to embed a video in the visual index."""
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_path = output_dir / f"{video_path.stem}_frame.jpg"
    try:
        subprocess.run(["ffmpeg", "-y", "-ss", "0.1", "-i", str(video_path), "-vframes", "1",
                        "-q:v", "2", str(frame_path)], capture_output=True, check=False)
    except FileNotFoundError:
        return None
    return frame_path if frame_path.exists() else None


def encode_image(path: Path, long_edge: int, jpeg_quality: int) -> str:
    """Base64 JPEG of ``path`` with its longer side capped at ``long_edge`` (never upscaled)."""
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB")
        width, height = image.size
        longest = max(width, height)
        if longest > long_edge:
            scale = long_edge / longest
            image = image.resize((max(1, round(width * scale)), max(1, round(height * scale))),
                                 Image.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=jpeg_quality)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def encode_video_frames(path: Path, num_frames: int, strategy: str, long_edge: int,
                        jpeg_quality: int) -> List[str]:
    with tempfile.TemporaryDirectory() as temporary:
        frames = extract_frames(path, num_frames, Path(temporary), strategy)
        return [encode_image(frame, long_edge, jpeg_quality) for frame in frames]
