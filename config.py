"""
Central configuration for the Production Efficiency Agent.

All tunable parameters live here so the agent can be calibrated per plant/line
without touching the analysis logic. Values can be overridden via environment
variables or by passing a `Config` instance into the agent.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Optional


# --------------------------------------------------------------------------- #
# Vision model / API
# --------------------------------------------------------------------------- #
@dataclass
class VisionConfig:
    # OpenAI-compatible endpoint for the Qwen3-VL deployment.
    base_url: str = os.getenv("VLLM_BASE_URL", "http://89.169.112.191:8080/v1")
    model: str = os.getenv("VLLM_MODEL", "Qwen/Qwen3-VL-30B-A3B-Instruct-FP8")
    # The key is read from the environment (Bearer $VLLM_KEY) and never hardcoded.
    api_key: str = field(default_factory=lambda: os.getenv("VLLM_KEY", ""))

    request_timeout_s: int = int(os.getenv("VLLM_TIMEOUT", "180"))
    max_retries: int = int(os.getenv("VLLM_MAX_RETRIES", "3"))
    retry_backoff_s: float = float(os.getenv("VLLM_RETRY_BACKOFF", "2.0"))

    # Sampling parameters. Low temperature -> more deterministic structured output.
    temperature: float = 0.1
    max_tokens: int = 4096


# --------------------------------------------------------------------------- #
# Media / frame extraction
# --------------------------------------------------------------------------- #
@dataclass
class MediaConfig:
    # Sample one frame every N seconds from videos (the spec's 0.5s interval).
    frame_interval_s: float = float(os.getenv("FRAME_INTERVAL_S", "0.5"))
    # Longest edge the frame is resized to before encoding (controls token cost).
    max_frame_edge_px: int = int(os.getenv("MAX_FRAME_EDGE", "1024"))
    # JPEG quality for re-encoding extracted frames.
    jpeg_quality: int = int(os.getenv("FRAME_JPEG_QUALITY", "80"))
    # Hard cap on frames analysed per media item (safety against huge videos).
    max_frames: int = int(os.getenv("MAX_FRAMES", "240"))
    # Number of frames sent to the vision model per request (temporal window).
    frames_per_batch: int = int(os.getenv("FRAMES_PER_BATCH", "6"))


# --------------------------------------------------------------------------- #
# OEE / process parameters
# --------------------------------------------------------------------------- #
@dataclass
class OEEConfig:
    # Planned production time for the observed window. If None, the full observed
    # duration is treated as planned production time.
    planned_production_time_s: Optional[float] = None

    # Ideal cycle time (seconds per unit) per machine id. If a machine is missing
    # here, the agent estimates the ideal from the fastest sustained observed rate.
    ideal_cycle_time_s: Dict[str, float] = field(default_factory=dict)

    # A stop on the bottleneck shorter than this (seconds) is treated as a micro
    # stop / noise and merged, not counted as a discrete downtime event.
    min_stop_duration_s: float = 1.0

    # A machine is considered "stopped" if the model reports it stopped/idle in a
    # frame. Consecutive stopped frames form a stop event.
    # Cause-attribution lookahead/lookback window (seconds) around a stop to
    # inspect neighbouring machine states.
    cause_context_window_s: float = 2.0


# --------------------------------------------------------------------------- #
# Workforce parameters
# --------------------------------------------------------------------------- #
@dataclass
class WorkforceConfig:
    # Recommended operators per active workstation (used as a heuristic baseline).
    target_operators_per_station: float = 1.0
    # Shift boundaries (hour of day, 24h) used when a wall-clock start is given.
    shift_boundaries: Dict[str, str] = field(
        default_factory=lambda: {"A": "06:00", "B": "14:00", "C": "22:00"}
    )


# --------------------------------------------------------------------------- #
# Top-level config
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    vision: VisionConfig = field(default_factory=VisionConfig)
    media: MediaConfig = field(default_factory=MediaConfig)
    oee: OEEConfig = field(default_factory=OEEConfig)
    workforce: WorkforceConfig = field(default_factory=WorkforceConfig)

    def validate(self) -> None:
        if not self.vision.api_key:
            raise RuntimeError(
                "VLLM_KEY is not set. Export it before running: "
                "export VLLM_KEY=your_token_here"
            )
