"""
OEE analyzer.

Computes Overall Equipment Effectiveness from a list of FrameAnalysis objects:

    OEE = Availability x Performance x Quality

What vision can measure reliably vs. what it can only estimate is made explicit:
  - Availability: derived directly from the bottleneck machine's running/stopped
    time across sampled frames. (Most reliable.)
  - Quality: derived from the DEFECT RATIO across frames (ratios are robust to the
    double-counting that affects absolute counts from sampled video).
  - Performance: estimated from observed throughput vs. ideal cycle time when an
    ideal cycle time is available; otherwise flagged as requiring MES/PLC data and
    not fabricated.

Downtime on the bottleneck is split into discrete stop events and each is
attributed to a root cause by inspecting neighbouring machines around the stop.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from config import Config
from schemas import (
    FrameAnalysis,
    MachineState,
    MachineTimeline,
    OEEResult,
    StopCause,
    StopEvent,
)

# States that count as "not producing" on the bottleneck.
_NON_PRODUCING = {
    MachineState.STOPPED,
    MachineState.IDLE,
    MachineState.MAINTENANCE,
    MachineState.UNKNOWN,
}


# --------------------------------------------------------------------------- #
# Timeline construction
# --------------------------------------------------------------------------- #
def _build_timelines(frames: List[FrameAnalysis]) -> Dict[str, MachineTimeline]:
    timelines: Dict[str, MachineTimeline] = {}
    positions: Dict[str, List[int]] = defaultdict(list)

    for fa in frames:
        for m in fa.machines:
            tl = timelines.get(m.machine_id)
            if tl is None:
                tl = MachineTimeline(machine_id=m.machine_id, samples=[])
                timelines[m.machine_id] = tl
            tl.samples.append((fa.timestamp_s, m.state.value))
            if m.line_position is not None:
                positions[m.machine_id].append(m.line_position)

    # Resolve a stable line position as the mode of observed positions.
    for mid, tl in timelines.items():
        if positions[mid]:
            tl.line_position = max(set(positions[mid]), key=positions[mid].count)
    return timelines


def _running_ratio(tl: MachineTimeline) -> float:
    if not tl.samples:
        return 0.0
    running = sum(1 for _, s in tl.samples if s == MachineState.RUNNING.value)
    return running / len(tl.samples)


# --------------------------------------------------------------------------- #
# Bottleneck selection
# --------------------------------------------------------------------------- #
def _select_bottleneck(
    timelines: Dict[str, MachineTimeline], config: Config
) -> Tuple[Optional[str], str]:
    """Pick the constraining machine and explain why.

    Priority:
      1. Slowest machine by configured ideal cycle time (largest = bottleneck).
      2. Otherwise the machine with the highest running ratio — a true bottleneck
         is rarely starved/blocked and therefore runs the most.
    This is a heuristic and should be validated against line layout / takt data.
    """
    if not timelines:
        return None, "No machines were detected."

    ideal = config.oee.ideal_cycle_time_s
    configured = {mid: ideal[mid] for mid in timelines if mid in ideal}
    if configured:
        mid = max(configured, key=configured.get)
        return (
            mid,
            f"Selected by configured ideal cycle time "
            f"({configured[mid]:.2f}s/unit is the slowest step).",
        )

    ratios = {mid: _running_ratio(tl) for mid, tl in timelines.items()}
    mid = max(ratios, key=ratios.get)
    return (
        mid,
        f"Estimated from utilisation: '{mid}' runs the highest share of time "
        f"({ratios[mid] * 100:.0f}%), consistent with being the line constraint. "
        "Validate against takt/layout data.",
    )


# --------------------------------------------------------------------------- #
# Stop events on the bottleneck
# --------------------------------------------------------------------------- #
def _frame_interval(frames: List[FrameAnalysis]) -> float:
    if len(frames) < 2:
        return 0.5
    deltas = [
        frames[i + 1].timestamp_s - frames[i].timestamp_s for i in range(len(frames) - 1)
    ]
    deltas = [d for d in deltas if d > 0]
    return min(deltas) if deltas else 0.5


def _bottleneck_state_at(fa: FrameAnalysis, bid: str) -> Optional[MachineState]:
    for m in fa.machines:
        if m.machine_id == bid:
            return m.state
    return None


def _detect_stop_events(
    frames: List[FrameAnalysis], bid: str, interval: float, config: Config
) -> List[StopEvent]:
    events: List[StopEvent] = []
    open_start: Optional[float] = None
    last_ts = 0.0

    for fa in frames:
        state = _bottleneck_state_at(fa, bid)
        non_producing = state in _NON_PRODUCING or state is None
        if non_producing and open_start is None:
            open_start = fa.timestamp_s
        elif not non_producing and open_start is not None:
            events.append(StopEvent(machine_id=bid, start_s=open_start, end_s=fa.timestamp_s))
            open_start = None
        last_ts = fa.timestamp_s

    if open_start is not None:
        events.append(StopEvent(machine_id=bid, start_s=open_start, end_s=last_ts + interval))

    # Drop micro-stops shorter than the configured minimum.
    return [e for e in events if e.duration_s >= config.oee.min_stop_duration_s]


# --------------------------------------------------------------------------- #
# Root-cause attribution
# --------------------------------------------------------------------------- #
def _frames_in_window(frames: List[FrameAnalysis], start: float, end: float) -> List[FrameAnalysis]:
    return [fa for fa in frames if start <= fa.timestamp_s <= end]


def _attribute_cause(
    event: StopEvent,
    frames: List[FrameAnalysis],
    timelines: Dict[str, MachineTimeline],
    bottleneck_pos: Optional[int],
    config: Config,
) -> None:
    w = config.oee.cause_context_window_s
    window = _frames_in_window(frames, event.start_s - w, event.end_s + w)
    if not window:
        event.cause = StopCause.UNKNOWN
        return

    # Aggregate signals over the window.
    self_fault = False
    self_maintenance = False
    operator_at_bottleneck = False
    upstream_down: Optional[str] = None
    downstream_down: Optional[str] = None
    input_shortage = False

    for fa in window:
        for m in fa.machines:
            if m.machine_id == event.machine_id:
                if m.fault_indicators or m.state == MachineState.STOPPED:
                    # a red light or visible jam on the bottleneck itself
                    if any(
                        "red" in fi.lower() or "jam" in fi.lower() or "fault" in fi.lower()
                        for fi in m.fault_indicators
                    ):
                        self_fault = True
                if m.state == MachineState.MAINTENANCE:
                    self_maintenance = True
            else:
                if bottleneck_pos is not None and m.line_position is not None:
                    if m.line_position < bottleneck_pos and m.state in (
                        MachineState.STOPPED,
                        MachineState.IDLE,
                    ):
                        upstream_down = m.machine_id
                    if m.line_position > bottleneck_pos and m.state == MachineState.STOPPED:
                        downstream_down = m.machine_id

        for wk in fa.workers:
            if wk.station == event.machine_id and wk.activity in ("maintenance", "inspecting"):
                operator_at_bottleneck = True
        if fa.products and fa.products.units_good == 0 and "empty" in fa.scene_notes.lower():
            input_shortage = True

    # Priority of attribution (most specific first).
    if self_maintenance or (operator_at_bottleneck and not self_fault):
        event.cause = StopCause.MAINTENANCE if self_maintenance else StopCause.OPERATOR_STOP
        event.cause_detail = "Service/operator activity observed at the bottleneck."
    elif self_fault:
        event.cause = StopCause.BREAKDOWN_SELF
        event.cause_detail = "Fault indicator (red light / jam) on the bottleneck."
    elif upstream_down:
        event.cause = StopCause.STARVATION
        event.responsible_machine_id = upstream_down
        event.cause_detail = f"Upstream machine '{upstream_down}' was down -> no input."
    elif downstream_down:
        event.cause = StopCause.BLOCKAGE
        event.responsible_machine_id = downstream_down
        event.cause_detail = f"Downstream machine '{downstream_down}' was down -> output blocked."
    elif input_shortage:
        event.cause = StopCause.INPUT_SHORTAGE
        event.cause_detail = "No input units present at the step."
    else:
        event.cause = StopCause.UNKNOWN
        event.cause_detail = "No distinguishing neighbouring signal in the window."


# --------------------------------------------------------------------------- #
# Quality / performance estimation
# --------------------------------------------------------------------------- #
def _estimate_quality(frames: List[FrameAnalysis]) -> Tuple[float, int, int, int]:
    good = sum(fa.products.units_good for fa in frames if fa.products)
    defective = sum(fa.products.units_defective for fa in frames if fa.products)
    rework = sum(1 for fa in frames if fa.products and fa.products.rework_visible)
    total = good + defective
    quality = (good / total) if total > 0 else 1.0
    return quality, good, defective, rework


def _estimate_performance(
    bid: str,
    run_time_s: float,
    good: int,
    defective: int,
    config: Config,
) -> Tuple[float, Optional[float], str]:
    ideal = config.oee.ideal_cycle_time_s.get(bid)
    produced = good + defective
    if ideal and run_time_s > 0 and produced > 0:
        # Performance = ideal time the units "should" have taken / actual run time.
        perf = min(1.0, (ideal * produced) / run_time_s)
        return perf, ideal, (
            f"Performance from ideal cycle {ideal:.2f}s x {produced} est. units "
            f"vs {run_time_s:.0f}s run time."
        )
    return 1.0, ideal, (
        "Performance could not be measured from video alone (no ideal cycle time and/or "
        "no reliable unit count). Reported OEE excludes a speed-loss term; integrate "
        "MES/PLC line-speed data to capture performance losses."
    )


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def analyze_oee(frames: List[FrameAnalysis], config: Config) -> OEEResult:
    if not frames:
        return OEEResult(observed_duration_s=0.0, planned_production_time_s=0.0)

    interval = _frame_interval(frames)
    duration = (frames[-1].timestamp_s - frames[0].timestamp_s) + interval
    planned = config.oee.planned_production_time_s or duration

    timelines = _build_timelines(frames)
    bid, rationale = _select_bottleneck(timelines, config)

    result = OEEResult(
        observed_duration_s=round(duration, 2),
        planned_production_time_s=round(planned, 2),
        bottleneck_machine_id=bid,
        bottleneck_rationale=rationale,
        timelines=list(timelines.values()),
    )
    if bid is None:
        return result

    bottleneck_pos = timelines[bid].line_position

    # Stop events + cause attribution.
    events = _detect_stop_events(frames, bid, interval, config)
    for e in events:
        _attribute_cause(e, frames, timelines, bottleneck_pos, config)
    result.stop_events = events

    downtime = sum(e.duration_s for e in events)
    run_time = max(0.0, planned - downtime)
    availability = (run_time / planned) if planned > 0 else 0.0

    by_cause: Dict[str, float] = defaultdict(float)
    for e in events:
        by_cause[e.cause.value] += e.duration_s

    quality, good, defective, rework = _estimate_quality(frames)
    performance, ideal_cycle, perf_notes = _estimate_performance(
        bid, run_time, good, defective, config
    )

    result.run_time_s = round(run_time, 2)
    result.downtime_s = round(downtime, 2)
    result.availability = round(availability, 4)
    result.performance = round(performance, 4)
    result.quality = round(quality, 4)
    result.oee = round(availability * performance * quality, 4)
    result.total_units = good + defective
    result.good_units = good
    result.defective_units = defective
    result.rework_units_est = rework
    result.downtime_by_cause_s = {k: round(v, 2) for k, v in by_cause.items()}
    result.speed_loss_notes = perf_notes

    if ideal_cycle is not None:
        timelines[bid].estimated_ideal_cycle_s = ideal_cycle

    return result
