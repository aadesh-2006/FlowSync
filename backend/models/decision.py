"""Domain models and Pydantic contracts for the Decision Engine layer."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

ApproachId = Literal["north", "south", "east", "west"]
VALID_APPROACHES: list[ApproachId] = ["north", "south", "east", "west"]


class VehicleCounts(BaseModel):
    """Categorized vehicle counts for an approach."""

    car: int = Field(default=0, ge=0, description="Passenger cars")
    motorcycle: int = Field(default=0, ge=0, description="Motorcycles / two-wheelers")
    bus: int = Field(default=0, ge=0, description="Buses")
    truck: int = Field(default=0, ge=0, description="Commercial trucks / heavy vehicles")

    @property
    def total(self) -> int:
        return self.car + self.motorcycle + self.bus + self.truck


class ApproachTrafficContext(BaseModel):
    """Traffic state context for a single intersection approach."""

    approach_id: ApproachId = Field(description="Approach arm identifier ('north', 'south', 'east', 'west')")
    counts: VehicleCounts = Field(default_factory=VehicleCounts, description="Vehicle counts by category")
    waiting_time_sec: float = Field(default=0.0, ge=0.0, description="Elapsed seconds since this approach was last served")
    has_emergency: bool = Field(default=False, description="Whether an active emergency vehicle is detected on this approach")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Perception confidence / quality indicator")
    is_degraded: bool = Field(default=False, description="Whether this approach feed is marked degraded or unreliable")


class IntersectionTrafficContext(BaseModel):
    """Aggregated traffic context representing all 4 approaches of the intersection."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc), description="Context creation timestamp (UTC)")
    approaches: Dict[ApproachId, ApproachTrafficContext] = Field(description="Traffic context mapped by approach ID")
    is_degraded: bool = Field(default=False, description="True if intersection-wide perception is unreliable or degraded")


class ValidationResult(BaseModel):
    """Outcome of Safety Validator check on a proposed SignalDecision."""

    is_valid: bool = Field(description="True if the decision passed all safety constraints")
    violations: List[str] = Field(default_factory=list, description="List of violated safety rules, if any")
    reason: str = Field(default="All safety rules passed", description="Human-readable summary of validation status")


class SignalDecision(BaseModel):
    """Validated traffic signal timing decision output by the Decision Engine.

    This contract is passed forward to future simulation/actuator layers (TraCI / SUMO).
    Raw YOLO objects and internal decision matrices are completely decoupled.
    """

    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc), description="Decision timestamp (UTC)")
    selected_approach: ApproachId = Field(description="Primary approach selected for next green service")
    green_allocations: Dict[ApproachId, float] = Field(
        description="Allocated green duration in seconds for each approach (respecting min/max bounds)"
    )
    priority_scores: Dict[ApproachId, float] = Field(
        description="Calculated effective priority scores for each approach"
    )
    is_emergency: bool = Field(default=False, description="True if decision is an emergency preemption")
    emergency_approach: Optional[ApproachId] = Field(default=None, description="Approach containing the emergency vehicle")
    clearance_sec: float = Field(default=3.0, ge=0.0, description="Safe clearance/stabilization duration before phase switch")
    strategy: str = Field(
        default="adaptive_priority",
        description="Applied strategy: 'adaptive_priority', 'emergency_preemption', 'safe_fixed_fallback'",
    )
    is_validated: bool = Field(default=False, description="True if verified by the Safety Validator")
    validation_result: Optional[ValidationResult] = Field(default=None, description="Detailed validation report")
    explanation: str = Field(default="", description="Human-readable rationale for this decision")
