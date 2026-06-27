"""
Shared scene-parsing layer.

The agent extracts frames once, then calls `parse_scenes` to turn them into a list
of validated FrameAnalysis objects. All three analyzers consume that same list, so
the (expensive) vision calls happen only once per media item.
"""

from __future__ import annotations

from typing import List

from config import Config
from media_processing import Frame, batched
from prompts import SCENE_SYSTEM_PROMPT, scene_user_prompt
from schemas import FrameAnalysis
from vision_client import VisionClient


def _coerce_frame_analysis(raw: dict, fallback_ts: float) -> FrameAnalysis:
    """Validate a single frame dict into FrameAnalysis, tolerating omissions."""
    raw = dict(raw or {})
    raw.setdefault("timestamp_s", fallback_ts)
    # Pydantic will drop/repair unknown enum values via defaults where possible.
    try:
        return FrameAnalysis.model_validate(raw)
    except Exception:
        # Minimal salvage: keep timestamp + notes so the timeline stays aligned.
        return FrameAnalysis(
            timestamp_s=float(raw.get("timestamp_s", fallback_ts)),
            scene_notes=str(raw.get("scene_notes", "parse_error")),
        )


def parse_scenes(
    frames: List[Frame],
    client: VisionClient,
    config: Config,
) -> List[FrameAnalysis]:
    """Run the vision model over all frames (batched) -> ordered FrameAnalysis list."""
    results: List[FrameAnalysis] = []
    for batch in batched(frames, config.media.frames_per_batch):
        user_text = scene_user_prompt(batch)
        image_urls = [f.data_url for f in batch]
        try:
            parsed = client.complete_json(
                SCENE_SYSTEM_PROMPT, user_text, image_data_urls=image_urls
            )
        except Exception:
            # On a hard failure, emit empty analyses so timestamps stay aligned.
            for f in batch:
                results.append(FrameAnalysis(timestamp_s=f.timestamp_s, scene_notes="api_error"))
            continue

        frame_dicts = parsed.get("frames") if isinstance(parsed, dict) else parsed
        if not isinstance(frame_dicts, list):
            frame_dicts = []

        # Align model output to our frames by position; backfill if model returned fewer.
        for i, f in enumerate(batch):
            raw = frame_dicts[i] if i < len(frame_dicts) else {}
            fa = _coerce_frame_analysis(raw, f.timestamp_s)
            # Trust our extracted timestamp over the model's echo.
            fa.timestamp_s = f.timestamp_s
            results.append(fa)

    results.sort(key=lambda x: x.timestamp_s)
    return results
