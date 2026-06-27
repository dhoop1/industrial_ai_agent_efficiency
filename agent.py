"""
Production Efficiency Agent — orchestrator.

Pipeline:
  1. Decode the input data URL (image or video) and extract frames at 0.5s intervals.
  2. Run the vision model once over all frames -> List[FrameAnalysis].
  3. Run the requested analyzers (OEE / workforce / robotics) over the shared frames.
  4. Ask the model to synthesise a management-facing summary + prioritised
     recommendations (root cause -> action -> expected impact).

Usage:
    agent = ProductionEfficiencyAgent()
    report = agent.analyze(data_url, analyses=["oee", "workforce", "robotics"])
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import List, Optional

from analyzers.base import parse_scenes
from analyzers.oee import analyze_oee
from analyzers.robotics import analyze_robotics
from analyzers.workforce import analyze_workforce
from config import Config
from media_processing import load_media
from prompts import SYNTHESIS_SYSTEM_PROMPT, synthesis_user_prompt
from schemas import AgentReport, Recommendation
from vision_client import VisionClient

ALL_ANALYSES = ("oee", "workforce", "robotics")


class ProductionEfficiencyAgent:
    def __init__(self, config: Optional[Config] = None, client: Optional[VisionClient] = None):
        self.config = config or Config()
        self.config.validate()
        self.client = client or VisionClient(self.config.vision)

    # ------------------------------------------------------------------ #
    def analyze(
        self,
        data_url: str,
        analyses: Optional[List[str]] = None,
        source_label: str = "media",
        start_datetime: Optional[datetime] = None,
        coverage_granularity: str = "hour",
        synthesise: bool = True,
    ) -> AgentReport:
        analyses = [a.lower() for a in (analyses or list(ALL_ANALYSES))]

        # 1. + 2. Frames -> scene parsing (single vision pass).
        bundle = load_media(data_url, self.config.media)
        frames = parse_scenes(bundle.frames, self.client, self.config)

        report = AgentReport(
            source_label=source_label,
            media_type=bundle.media_type,
            frames_analysed=len(frames),
            observed_duration_s=round(bundle.duration_s, 2),
        )

        # 3. Analyzers.
        if "oee" in analyses:
            report.oee = analyze_oee(frames, self.config)
        if "workforce" in analyses:
            report.workforce = analyze_workforce(
                frames, self.config, start_datetime, coverage_granularity
            )
        if "robotics" in analyses:
            report.robotics = analyze_robotics(frames, self.config)

        # 4. Synthesis.
        if synthesise:
            self._synthesise(report)

        return report

    # ------------------------------------------------------------------ #
    def _synthesise(self, report: AgentReport) -> None:
        payload = report.model_dump(
            include={"oee", "workforce", "robotics", "observed_duration_s", "frames_analysed"},
            exclude_none=True,
        )
        # Drop the verbose per-sample timelines to keep the synthesis prompt small.
        if isinstance(payload.get("oee"), dict):
            payload["oee"].pop("timelines", None)

        results_json = json.dumps(payload, default=str)[:12000]
        try:
            parsed = self.client.complete_json(
                SYNTHESIS_SYSTEM_PROMPT, synthesis_user_prompt(results_json), max_tokens=2000
            )
        except Exception as exc:
            report.executive_summary = (
                "Automated synthesis unavailable (model call failed: "
                f"{type(exc).__name__}). Numeric results above are still valid."
            )
            return

        report.executive_summary = str(parsed.get("executive_summary", "")) if isinstance(
            parsed, dict
        ) else ""
        recs = parsed.get("recommendations", []) if isinstance(parsed, dict) else []
        for r in recs:
            try:
                report.recommendations.append(Recommendation.model_validate(r))
            except Exception:
                continue
