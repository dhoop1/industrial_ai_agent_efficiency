"""
Robotics learning-feedback analyzer.

From per-frame robot observations it derives:
  - actions and error events per robot
  - repeated error patterns (clustered by robot + error type)
  - actionable feedback for each recurring error
  - broader optimisation opportunities

The feedback strings are designed to be fed back into a robot programming / RL
loop (e.g. as reward-shaping notes or teach-pendant adjustments).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

from config import Config
from schemas import FrameAnalysis, RobotErrorPattern, RoboticsResult


# Canned, domain-grounded feedback per common error class. Kept generic so it
# applies across pick-and-place / welding / palletising cells.
_FEEDBACK_LIBRARY: Dict[str, str] = {
    "missed_pick": (
        "Recurring missed picks: re-run grasp calibration and verify part presence "
        "sensing before the pick; add a vision re-check and a single retry with a "
        "small approach-offset before declaring failure."
    ),
    "misplacement": (
        "Placement drift: recalibrate the place frame against the fixture datum and "
        "add closed-loop visual servoing on the final approach to correct pose error."
    ),
    "collision": (
        "Collisions detected: review the planned path and safety margins; enable "
        "speed-and-separation monitoring and tighten the collision model around "
        "neighbouring fixtures."
    ),
    "drop": (
        "Dropped parts: increase grip force within part limits or switch end-effector "
        "compliance; verify payload/CoG settings and reduce acceleration on transfer."
    ),
    "regrip": (
        "Frequent regrips indicate unstable first grasp: refine grasp-point selection "
        "and part presentation; consider a centring fixture upstream."
    ),
    "jam": (
        "Jams at the cell: inspect part feeding and orientation; add a jam-clear macro "
        "and upstream singulation to stabilise infeed."
    ),
}


def _feedback_for(error_type: str) -> str:
    key = (error_type or "").strip().lower()
    return _FEEDBACK_LIBRARY.get(
        key,
        f"Recurring '{error_type}' errors: capture failing cases, review the relevant "
        "motion/perception step, and add a guarded retry with logging for RL feedback.",
    )


def analyze_robotics(frames: List[FrameAnalysis], config: Config) -> RoboticsResult:
    if not frames:
        return RoboticsResult()

    robots_seen: set = set()
    total_actions = 0
    total_errors = 0
    # (robot_id, error_type) -> list of timestamps
    error_index: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    actions_per_robot: Dict[str, int] = defaultdict(int)

    for fa in frames:
        for r in fa.robots:
            robots_seen.add(r.robot_id)
            if r.action and r.action not in ("unknown",):
                total_actions += 1
                actions_per_robot[r.robot_id] += 1
            is_error = (r.success is False) or bool(r.error_type) or r.action == "error"
            if is_error:
                total_errors += 1
                etype = r.error_type or "unspecified_error"
                error_index[(r.robot_id, etype.strip().lower())].append(fa.timestamp_s)

    patterns: List[RobotErrorPattern] = []
    for (rid, etype), times in error_index.items():
        patterns.append(
            RobotErrorPattern(
                robot_id=rid,
                error_type=etype,
                occurrences=len(times),
                example_timestamps_s=sorted(times)[:5],
                suggested_feedback=_feedback_for(etype),
            )
        )
    # Recurring first.
    patterns.sort(key=lambda p: p.occurrences, reverse=True)

    error_rate = (total_errors / total_actions) if total_actions > 0 else 0.0

    # Optimisation opportunities (heuristic, grounded in the observed data).
    opportunities: List[str] = []
    if error_rate > 0.1:
        opportunities.append(
            f"Overall robot error rate is high ({error_rate * 100:.0f}%). Prioritise the "
            "top recurring failure mode before adding new automation scope."
        )
    repeated = [p for p in patterns if p.occurrences >= 3]
    if repeated:
        top = repeated[0]
        opportunities.append(
            f"'{top.error_type}' on {top.robot_id} repeats {top.occurrences}x — a strong "
            "candidate for a targeted fix with measurable payback."
        )
    busy = sorted(actions_per_robot.items(), key=lambda x: x[1], reverse=True)
    if len(busy) >= 2 and busy[0][1] > 2 * max(1, busy[-1][1]):
        opportunities.append(
            f"Load imbalance: '{busy[0][0]}' performs far more actions than '{busy[-1][0]}'. "
            "Rebalancing tasks could raise overall cell throughput."
        )
    if not opportunities:
        opportunities.append(
            "No dominant robotics issue observed in this sample; continue monitoring and "
            "log edge cases for the learning loop."
        )

    return RoboticsResult(
        robots_observed=sorted(robots_seen),
        total_actions=total_actions,
        total_errors=total_errors,
        error_rate=round(error_rate, 4),
        error_patterns=patterns,
        optimization_opportunities=opportunities,
    )
