"""
Media ingestion utilities.

Responsibilities:
  - Parse base64 data URLs (the agent's primary input contract).
  - Pass through still images.
  - Decode video bytes and sample frames at a fixed interval (default 0.5s),
    so the vision model analyses still images instead of raw video — this is the
    "extract frames at 0.5s intervals" strategy from the spec, used to keep the
    compute/token cost bounded.

Frame extraction uses OpenCV (cv2). Images are normalised, resized to a max edge
and re-encoded to JPEG data URLs to control token cost.
"""

from __future__ import annotations

import base64
import binascii
import re
import tempfile
from dataclasses import dataclass
from typing import List, Optional, Tuple

from config import MediaConfig

_DATA_URL_RE = re.compile(r"^data:(?P<mime>[\w/+.-]+)?(?P<b64>;base64)?,(?P<data>.*)$", re.DOTALL)


@dataclass
class Frame:
    """A single still to be sent to the vision model."""
    timestamp_s: float
    data_url: str          # 'data:image/jpeg;base64,...'


@dataclass
class MediaBundle:
    media_type: str        # 'image' | 'video'
    mime: str
    frames: List[Frame]
    duration_s: float


# --------------------------------------------------------------------------- #
# data URL parsing
# --------------------------------------------------------------------------- #
def parse_data_url(data_url: str) -> Tuple[str, bytes]:
    """Return (mime_type, raw_bytes) from a base64 data URL.

    Accepts plain base64 (no data: prefix) as a fallback.
    """
    match = _DATA_URL_RE.match(data_url.strip())
    if not match:
        # Maybe it's bare base64 without the data: prefix.
        try:
            return "application/octet-stream", base64.b64decode(data_url, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("Input is not a valid data URL or base64 string") from exc

    mime = match.group("mime") or "application/octet-stream"
    is_b64 = match.group("b64") is not None
    payload = match.group("data")
    if not is_b64:
        raise ValueError("Only base64-encoded data URLs are supported")
    try:
        raw = base64.b64decode(payload, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Failed to base64-decode data URL payload") from exc
    return mime, raw


def _detect_kind(mime: str, data_url: str) -> str:
    if mime.startswith("image/"):
        return "image"
    if mime.startswith("video/"):
        return "video"
    # Fallback: sniff common magic bytes for mp4 ('ftyp').
    if "ftyp" in data_url[:128]:
        return "video"
    return "image"


# --------------------------------------------------------------------------- #
# Image / frame encoding helpers
# --------------------------------------------------------------------------- #
def _encode_frame(bgr_image, cfg: MediaConfig) -> str:
    """Resize a BGR numpy image to max edge and return a JPEG data URL."""
    import cv2  # local import so the module imports even without cv2 present

    h, w = bgr_image.shape[:2]
    longest = max(h, w)
    if longest > cfg.max_frame_edge_px:
        scale = cfg.max_frame_edge_px / float(longest)
        bgr_image = cv2.resize(
            bgr_image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(".jpg", bgr_image, [int(cv2.IMWRITE_JPEG_QUALITY), cfg.jpeg_quality])
    if not ok:
        raise RuntimeError("cv2 failed to encode frame to JPEG")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _reencode_image_bytes(raw: bytes, cfg: MediaConfig) -> str:
    import cv2
    import numpy as np

    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image bytes")
    return _encode_frame(img, cfg)


# --------------------------------------------------------------------------- #
# Video frame sampling
# --------------------------------------------------------------------------- #
def _extract_video_frames(raw: bytes, cfg: MediaConfig) -> Tuple[List[Frame], float]:
    import cv2
    import os
    import tempfile

    # Write to a temp file and CLOSE it before OpenCV opens it.
    # On Windows a file cannot be opened by two handles at once, so we must
    # release Python's handle first (delete=False + manual cleanup).
    fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise RuntimeError(
                "OpenCV could not open the video stream. The codec may be "
                "unsupported by this OpenCV build (try re-encoding to H.264 mp4)."
            )

        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0:
            fps = 25.0
        duration_s = (total_frames / fps) if total_frames > 0 else 0.0

        step_frames = max(1, int(round(fps * cfg.frame_interval_s)))
        frames: List[Frame] = []
        idx = 0
        while True:
            if len(frames) >= cfg.max_frames:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                break
            ts = idx / fps
            frames.append(Frame(timestamp_s=round(ts, 3), data_url=_encode_frame(frame, cfg)))
            idx += step_frames
            if total_frames and idx >= total_frames:
                break
        cap.release()

        if duration_s == 0.0 and frames:
            duration_s = frames[-1].timestamp_s + cfg.frame_interval_s
        return frames, duration_s
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def load_media(data_url: str, cfg: Optional[MediaConfig] = None) -> MediaBundle:
    """Turn a base64 data URL (image or video) into a MediaBundle of frames."""
    cfg = cfg or MediaConfig()
    mime, raw = parse_data_url(data_url)
    kind = _detect_kind(mime, data_url)

    if kind == "image":
        frame = Frame(timestamp_s=0.0, data_url=_reencode_image_bytes(raw, cfg))
        return MediaBundle(media_type="image", mime=mime, frames=[frame], duration_s=0.0)

    frames, duration = _extract_video_frames(raw, cfg)
    if not frames:
        raise RuntimeError("No frames could be extracted from the video")
    return MediaBundle(media_type="video", mime=mime, frames=frames, duration_s=duration)


def batched(frames: List[Frame], size: int) -> List[List[Frame]]:
    """Split frames into contiguous temporal windows for batched vision calls."""
    return [frames[i : i + size] for i in range(0, len(frames), max(1, size))]
