"""
Workforce coverage analyzer.

From the per-frame worker observations it derives:
  - operator count over time (avg / peak)
  - coverage bucketed by hour / shift / day / week when a wall-clock start time is
    supplied (relative video timestamps are mapped to real time)
  - activity distribution (working / walking / idle / inspecting / maintenance)
  - a recommended operator count based on active workstations
  - under/over-staffed buckets
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from statistics import mean
from typing import Dict, List, Optional

from config import Config
from schemas import CoverageBucket, FrameAnalysis, WorkforceResult


def _shift_for_time(dt: datetime, boundaries: Dict[str, str]) -> str:
    """Map a datetime to a shift label using HH:MM boundaries."""
    parsed = sorted(
        ((name, datetime.strptime(b, "%H:%M").time()) for name, b in boundaries.items()),
        key=lambda x: x[1],
    )
    t = dt.time()
    current = parsed[-1][0]  # default to the last shift (wraps past midnight)
    for name, start in parsed:
        if t >= start:
            current = name
    return f"Shift {current}"


def _bucket_label(
    ts: float, start_dt: Optional[datetime], granularity: str, boundaries: Dict[str, str]
) -> str:
    if start_dt is None:
        # No wall clock: bucket by elapsed minute window.
        minute = int(ts // 60)
        return f"min {minute:02d}"
    dt = start_dt + timedelta(seconds=ts)
    if granularity == "hour":
        return dt.strftime("%Y-%m-%d %H:00")
    if granularity == "shift":
        return f"{dt.strftime('%Y-%m-%d')} {_shift_for_time(dt, boundaries)}"
    if granularity == "day":
        return dt.strftime("%Y-%m-%d (%a)")
    if granularity == "week":
        iso = dt.isocalendar()
        return f"{iso[0]}-W{iso[1]:02d}"
    return dt.strftime("%Y-%m-%d %H:00")


def analyze_workforce(
    frames: List[FrameAnalysis],
    config: Config,
    start_datetime: Optional[datetime] = None,
    granularity: str = "hour",
) -> WorkforceResult:
    if not frames:
        return WorkforceResult()

    per_frame_counts: List[int] = []
    activity_counts: Dict[str, int] = defaultdict(int)
    bucket_counts: Dict[str, List[int]] = defaultdict(list)
    bucket_stations: Dict[str, List[int]] = defaultdict(list)

    for fa in frames:
        present = [w for w in fa.workers if w.activity != "absent"]
        n = len(present)
        per_frame_counts.append(n)
        for w in present:
            activity_counts[w.activity] += 1
        stations = {m.machine_id for m in fa.machines}
        label = _bucket_label(
            fa.timestamp_s, start_datetime, granularity, config.workforce.shift_boundaries
        )
        bucket_counts[label].append(n)
        bucket_stations[label].append(len(stations))

    avg_workers = mean(per_frame_counts) if per_frame_counts else 0.0
    peak_workers = max(per_frame_counts) if per_frame_counts else 0

    total_activities = sum(activity_counts.values()) or 1
    activity_dist = {k: round(v / total_activities, 4) for k, v in activity_counts.items()}

    # Recommended operators: active stations x target ratio (averaged over frames).
    avg_active_stations = mean(
        [len({m.machine_id for m in fa.machines}) for fa in frames]
    ) if frames else 0.0
    recommended = round(avg_active_stations * config.workforce.target_operators_per_station, 1)

    buckets: List[CoverageBucket] = []
    understaffed: List[str] = []
    overstaffed: List[str] = []
    for label, counts in bucket_counts.items():
        b_avg = mean(counts)
        b_stations = mean(bucket_stations[label]) if bucket_stations[label] else 0.0
        b_recommended = b_stations * config.workforce.target_operators_per_station
        ratio = (b_avg / b_recommended) if b_recommended > 0 else 1.0
        buckets.append(
            CoverageBucket(
                label=label,
                avg_workers=round(b_avg, 2),
                min_workers=min(counts),
                max_workers=max(counts),
                active_stations=round(b_stations, 2),
                coverage_ratio=round(ratio, 2),
            )
        )
        if ratio < 0.8:
            understaffed.append(label)
        elif ratio > 1.3:
            overstaffed.append(label)

    buckets.sort(key=lambda b: b.label)

    idle_pct = activity_dist.get("idle", 0.0) + activity_dist.get("walking", 0.0)
    movement_notes = (
        f"{idle_pct * 100:.0f}% of observed worker-frames were idle or in transit. "
        + (
            "High non-value movement suggests reviewing station layout and material "
            "presentation (spaghetti/yamazumi analysis)."
            if idle_pct > 0.35
            else "Movement profile looks reasonable; most time is value-adding."
        )
    )

    return WorkforceResult(
        avg_workers=round(avg_workers, 2),
        peak_workers=peak_workers,
        recommended_operators=recommended,
        coverage_by_bucket=buckets,
        activity_distribution=activity_dist,
        movement_notes=movement_notes,
        understaffed_buckets=understaffed,
        overstaffed_buckets=overstaffed,
    )
