"""Video ingestion: extract frames and audio from video files."""

import cv2
import numpy as np
from pathlib import Path
from typing import Iterator
from dataclasses import dataclass


@dataclass
class Frame:
    """A single extracted video frame with metadata."""
    image: np.ndarray       # BGR image (OpenCV format)
    timestamp: float        # Seconds from start
    frame_idx: int          # Original frame number
    path: str | None = None # Path if saved to disk


def extract_frames(
    video_path: str | Path,
    fps: float = 2.0,
    max_resolution: int = 1280,
) -> Iterator[Frame]:
    """
    Extract frames from a video file at a given FPS.

    Args:
        video_path: Path to the video file.
        fps: Frames per second to extract.
        max_resolution: Downscale frames if wider than this.

    Yields:
        Frame objects with image data and timestamps.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = max(1, int(video_fps / fps))
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_interval == 0:
                # Downscale if needed
                h, w = frame.shape[:2]
                if w > max_resolution:
                    scale = max_resolution / w
                    frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

                timestamp = frame_idx / video_fps

                yield Frame(
                    image=frame,
                    timestamp=timestamp,
                    frame_idx=frame_idx,
                )

            frame_idx += 1
    finally:
        cap.release()


def extract_audio(video_path: str | Path, output_path: str | Path) -> Path:
    """
    Extract audio track from a video file as WAV.

    Args:
        video_path: Path to the video file.
        output_path: Where to save the audio.

    Returns:
        Path to the extracted audio file.
    """
    import subprocess

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vn",                    # No video
        "-acodec", "pcm_s16le",   # WAV format
        "-ar", "16000",           # 16kHz (Whisper expects this)
        "-ac", "1",               # Mono
        "-y",                     # Overwrite
        str(output_path),
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    return output_path
