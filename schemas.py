"""
Structured data models (Pydantic) shared across the agent.

These define the contract between:
  - the vision model's per-frame JSON output  -> FrameAnalysis
  - the analyzers' aggregated results         -> OEEResult / WorkforceResult / RoboticsResult
  - the final synthesised deliverable         -> AgentReport
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Per-frame observations (produced by the vision model)
# --------------------------------------------------------------------------- #
class MachineState(str, Enum):
    RUNNING = "running"
    STOPPED = "stopped"
    IDLE = "idle"          # powered but not processing (e.g. waiting)
    MAINTENANCE = "maintenance"
    UNKNOWN = "unknown"


class StopCause(str, Enum):
    BREAKDOWN_SELF = "breakdown_self"        # the machine itself failed
    STARVATION = "starvation"                # no input from upstream
    BLOCKAGE = "blockage"                    # downstream cannot accept output
    MAINTENANCE = "maintenance"              # planned/unplanned maintenance
    OPERATOR_STOP = "operator_stop"          # operator manually stopped the line
    INPUT_SHORTAGE = "input_shortage"        # missing raw material / components
    CHANGEOVER = "changeover"                # setup / product changeover
    UNKNOWN = "unknown"


class MachineObservation(BaseModel):
    machine_id: str = Field(..., description="Stable label, e.g. 'M1', 'filler', 'capper'")
    state: MachineState = MachineState.UNKNOWN
    # Position in the line if discernible (1 = most upstream).
    line_position: Optional[int] = None
    units_visible: Optional[int] = Field(
        None, description="Count of in-process units at/around this machine"
    )
    fault_indicators: List[str] = Field(
        default_factory=list,
        description="e.g. ['red stack light', 'open guard door', 'jam visible']",
    )
    confidence: float = 0.5


class WorkerObservation(BaseModel):
    worker_index: int = Field(..., description="Per-frame index for the detected person")
    station: Optional[str] = Field(None, description="Nearest machine/station id")
    activity: str = Field(
        "unknown",
        description="working | walking | idle | inspecting | maintenance | absent",
    )
    confidence: float = 0.5


class RobotObservation(BaseModel):
    robot_id: str
    action: str = Field("unknown", description="pick | place | weld | move | idle | error")
    success: Optional[bool] = Field(
        None, description="True if action appears completed correctly"
    )
    error_type: Optional[str] = Field(
        None, description="e.g. 'missed_pick', 'misplacement', 'collision', 'drop'"
    )
    confidence: float = 0.5


class ProductObservation(BaseModel):
    units_good: int = 0
    units_defective: int = 0
    defect_types: List[str] = Field(default_factory=list)
    # Whether any rework activity is visible in the frame.
    rework_visible: bool = False


class FrameAnalysis(BaseModel):
    """The vision model returns one of these per analysed frame."""
    timestamp_s: float
    machines: List[MachineObservation] = Field(default_factory=list)
    workers: List[WorkerObservation] = Field(default_factory=list)
    robots: List[RobotObservation] = Field(default_factory=list)
    products: ProductObservation = Field(default_factory=ProductObservation)
    scene_notes: str = ""


# --------------------------------------------------------------------------- #
# Aggregated analyzer results
# --------------------------------------------------------------------------- #
class StopEvent(BaseModel):
    machine_id: str
    start_s: float
    end_s: float
    cause: StopCause = StopCause.UNKNOWN
    cause_detail: str = ""
    responsible_machine_id: Optional[str] = None  # e.g. the upstream machine that starved it

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)


class MachineTimeline(BaseModel):
    machine_id: str
    line_position: Optional[int] = None
    # (timestamp_s, state) samples in chronological order.
    samples: List[tuple] = Field(default_factory=list)
    estimated_throughput_uph: Optional[float] = None  # units per hour
    estimated_ideal_cycle_s: Optional[float] = None
    observed_cycle_s: Optional[float] = None


class OEEResult(BaseModel):
    observed_duration_s: float
    planned_production_time_s: float

    bottleneck_machine_id: Optional[str] = None
    bottleneck_rationale: str = ""

    availability: float = 0.0
    performance: float = 0.0
    quality: float = 0.0
    oee: float = 0.0

    run_time_s: float = 0.0
    downtime_s: float = 0.0

    total_units: int = 0
    good_units: int = 0
    defective_units: int = 0
    rework_units_est: int = 0

    stop_events: List[StopEvent] = Field(default_factory=list)
    downtime_by_cause_s: Dict[str, float] = Field(default_factory=dict)
    timelines: List[MachineTimeline] = Field(default_factory=list)
    speed_loss_notes: str = ""


class CoverageBucket(BaseModel):
    label: str                       # e.g. "08:00-09:00", "Shift A", "Mon"
    avg_workers: float
    min_workers: int
    max_workers: int
    active_stations: float
    coverage_ratio: float            # avg_workers / recommended


class WorkforceResult(BaseModel):
    avg_workers: float = 0.0
    peak_workers: int = 0
    recommended_operators: float = 0.0
    coverage_by_bucket: List[CoverageBucket] = Field(default_factory=list)
    activity_distribution: Dict[str, float] = Field(default_factory=dict)  # activity -> %
    movement_notes: str = ""
    understaffed_buckets: List[str] = Field(default_factory=list)
    overstaffed_buckets: List[str] = Field(default_factory=list)


class RobotErrorPattern(BaseModel):
    robot_id: str
    error_type: str
    occurrences: int
    example_timestamps_s: List[float] = Field(default_factory=list)
    suggested_feedback: str = ""


class RoboticsResult(BaseModel):
    robots_observed: List[str] = Field(default_factory=list)
    total_actions: int = 0
    total_errors: int = 0
    error_rate: float = 0.0
    error_patterns: List[RobotErrorPattern] = Field(default_factory=list)
    optimization_opportunities: List[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Final deliverable
# --------------------------------------------------------------------------- #
class Recommendation(BaseModel):
    area: str                        # "OEE" | "Workforce" | "Robotics"
    finding: str
    root_cause: str
    recommendation: str
    expected_impact: str = ""
    priority: str = "medium"         # high | medium | low


class AgentReport(BaseModel):
    source_label: str
    media_type: str
    frames_analysed: int
    observed_duration_s: float

    oee: Optional[OEEResult] = None
    workforce: Optional[WorkforceResult] = None
    robotics: Optional[RoboticsResult] = None

    executive_summary: str = ""
    recommendations: List[Recommendation] = Field(default_factory=list)
