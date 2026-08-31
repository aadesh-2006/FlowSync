"""Data contracts and schemas for the continuous perception-to-control loop."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class LoopConfig(BaseModel):
    """Configuration parameters for the continuous control loop."""

    decision_interval_sec: float = Field(
        default=10.0,
        gt=0.0,
        description="Elapsed simulation seconds between decision evaluations",
    )
    min_hold_time_sec: float = Field(
        default=15.0,
        gt=0.0,
        description="Minimum green duration an approach must hold before preemption is allowed",
    )
    hysteresis_threshold: float = Field(
        default=5.0,
        ge=0.0,
        description="Priority margin required to switch corridors over extending active green",
    )
    step_delay_sec: float = Field(
        default=0.05,
        ge=0.0,
        description="Real-world sleep duration between simulation steps in live background mode",
    )


class StepResult(BaseModel):
    """Telemetry report for a single step in the continuous control loop."""

    step_index: int = Field(description="Sequential step index")
    simulation_time: float = Field(description="SUMO simulation time in seconds")
    active_approach: str = Field(description="Currently green approach ('north', 'south', 'east', 'west')")
    tls_phase: int = Field(description="Active SUMO traffic light phase index")
    action: str = Field(
        description="Control action: 'INITIALIZE', 'HOLD_CURRENT_SIGNAL', 'EXTEND_CURRENT_GREEN', 'SWITCH_PHASE', 'VALIDATION_REJECTED', 'DEGRADED_FALLBACK'"
    )
    decision_evaluated: bool = Field(default=False, description="True if Decision Engine ran on this step")
    remaining_green_sec: float = Field(default=0.0, description="Seconds of planned green remaining for active phase")
    vehicle_count: int = Field(default=0, description="Active vehicles in SUMO network")
    decision_summary: Optional[Dict[str, Any]] = Field(default=None, description="Decision summary if evaluated")
    explanation: str = Field(default="", description="Human-readable step rationale")


class LoopStatusResponse(BaseModel):
    """Current operational state of the continuous control loop."""

    is_running: bool = Field(description="True if continuous background loop is running")
    state: str = Field(description="Loop state: 'idle', 'running', 'holding', 'switching', 'degraded', 'error'")
    current_step: int = Field(default=0, description="Total simulation steps executed")
    simulation_time: float = Field(default=0.0, description="Current SUMO simulation time in seconds")
    active_approach: Optional[str] = Field(default=None, description="Approach currently holding green")
    current_tls_phase: Optional[int] = Field(default=None, description="Current SUMO traffic light phase")
    remaining_green_sec: float = Field(default=0.0, description="Remaining planned green duration for active phase")
    decision_interval_sec: float = Field(default=10.0, description="Configured decision interval in seconds")
    total_decisions_evaluated: int = Field(default=0, description="Total times Decision Engine was evaluated")
    total_switches_actuated: int = Field(default=0, description="Total corridor phase transitions actuated")
    consecutive_errors: int = Field(default=0, description="Consecutive failure count")
    latest_step_result: Optional[StepResult] = Field(default=None, description="Telemetry from most recent step")


class StartLoopRequest(BaseModel):
    """Payload to start continuous background control loop."""

    decision_interval_sec: float = Field(default=10.0, ge=1.0, le=60.0)
    min_hold_time_sec: float = Field(default=15.0, ge=5.0, le=60.0)
    step_delay_sec: float = Field(default=0.05, ge=0.0, le=2.0)
    gui: bool = Field(default=False, description="Launch sumo-gui if starting simulation")


class RunStepsRequest(BaseModel):
    """Payload to execute N deterministic steps in the control loop."""

    steps: int = Field(default=10, ge=1, le=500, description="Number of simulation steps to advance")
