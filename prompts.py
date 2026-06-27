"""
Prompt templates for the vision model.

Two kinds of prompts:
  1. SCENE_PARSING: given a temporal window of frames, emit strict JSON describing
     machines, workers, robots and product/defects per frame.
  2. SYNTHESIS: given aggregated, numeric analysis results (text only), emit
     root-cause analysis and prioritised recommendations.

The scene-parsing prompt is deliberately strict about the output schema so the
results can be validated against schemas.FrameAnalysis.
"""

from __future__ import annotations

import json
from typing import List

from media_processing import Frame


SCENE_SYSTEM_PROMPT = """You are an industrial vision analyst for manufacturing lines.
You receive a short, time-ordered sequence of frames sampled from one camera over a
production line. Your job is to read each frame objectively and report what you SEE.

Rules:
- Be literal. Report only what is visible; never invent machines or people.
- Use STABLE ids for the same machine/robot across frames (e.g. 'M1', 'M2' ordered
  upstream->downstream by line_position when discernible; or descriptive ids like
  'filler', 'capper', 'palletizer').
- machine state: running (actively processing), stopped (halted/faulted),
  idle (powered, waiting, no work), maintenance (person servicing it), unknown.
- Watch for fault indicators: stack/andon light colour (red=fault, amber=warning),
  open guard doors, visible jams, accumulated/empty conveyors, spilled product.
- For workers: classify activity as working | walking | idle | inspecting |
  maintenance | absent, and attach the nearest station id when possible.
- For robots/cobots: report the action and whether it looks successful; if an error
  is visible, name it (missed_pick, misplacement, collision, drop, regrip, jam).
- Count good vs defective units in/around the line and list defect types if any.

Output STRICT JSON only. No prose, no markdown, no code fences."""


def scene_user_prompt(frames: List[Frame]) -> str:
    """Build the user text for a batch of frames; images are attached separately."""
    timestamps = [f.timestamp_s for f in frames]
    schema = {
        "frames": [
            {
                "timestamp_s": "<number, copy from the list below in order>",
                "machines": [
                    {
                        "machine_id": "str",
                        "state": "running|stopped|idle|maintenance|unknown",
                        "line_position": "int or null",
                        "units_visible": "int or null",
                        "fault_indicators": ["str"],
                        "confidence": "0..1",
                    }
                ],
                "workers": [
                    {
                        "worker_index": "int",
                        "station": "str or null",
                        "activity": "working|walking|idle|inspecting|maintenance|absent",
                        "confidence": "0..1",
                    }
                ],
                "robots": [
                    {
                        "robot_id": "str",
                        "action": "pick|place|weld|move|idle|error|unknown",
                        "success": "true|false|null",
                        "error_type": "str or null",
                        "confidence": "0..1",
                    }
                ],
                "products": {
                    "units_good": "int",
                    "units_defective": "int",
                    "defect_types": ["str"],
                    "rework_visible": "true|false",
                },
                "scene_notes": "short str",
            }
        ]
    }
    return (
        f"There are {len(frames)} frames attached, in chronological order.\n"
        f"Their timestamps in seconds are: {timestamps}.\n"
        "Analyse EACH frame and return one entry per frame in the same order.\n"
        "Return JSON exactly matching this schema (keep ids consistent across frames):\n"
        f"{json.dumps(schema, indent=2)}"
    )


# --------------------------------------------------------------------------- #
# Synthesis prompts (text-only reasoning over aggregated metrics)
# --------------------------------------------------------------------------- #
SYNTHESIS_SYSTEM_PROMPT = """You are a senior manufacturing operations consultant.
You receive structured, quantitative results from an automated video analysis of a
production line (OEE breakdown, downtime causes, workforce coverage, robotics errors).

Produce a concise, decision-oriented analysis for plant management:
- Identify the few drivers that explain most of the lost efficiency (Pareto thinking).
- For each, give a clear root cause and a concrete, low-maintenance recommendation.
- Prefer interventions that do not depend on recurring manual updates.
- Be explicit about uncertainty: the input is estimated from sampled video frames.
- Do NOT invent numbers that are not in the provided data.

Output STRICT JSON only, matching the requested schema."""


def synthesis_user_prompt(results_json: str) -> str:
    schema = {
        "executive_summary": "3-5 sentence summary for management",
        "recommendations": [
            {
                "area": "OEE|Workforce|Robotics",
                "finding": "what the data shows",
                "root_cause": "most likely cause",
                "recommendation": "specific action",
                "expected_impact": "qualitative or estimated quantitative impact",
                "priority": "high|medium|low",
            }
        ],
    }
    return (
        "Here are the aggregated analysis results (JSON):\n"
        f"{results_json}\n\n"
        "Write the management-facing synthesis. Return JSON exactly matching:\n"
        f"{json.dumps(schema, indent=2)}"
    )
