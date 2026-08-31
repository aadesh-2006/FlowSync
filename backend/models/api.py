"""API domain contracts and request/response models for FlowSync."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class SystemStatusResponse(BaseModel):
    """Overall system operational status."""

    status: str = Field(description="System state: 'idle', 'running', 'degraded', 'error'")
    version: str = Field(description="API service version")
    simulation_active: bool = Field(description="True if SUMO TraCI instance is currently connected")
    total_cycles_executed: int = Field(description="Total end-to-end control cycles completed")
    last_cycle_timestamp: Optional[datetime] = Field(default=None, description="Timestamp of the most recent cycle")
    latest_decision: Optional[Dict[str, Any]] = Field(default=None, description="Summary of the latest signal decision")
    latest_context_summary: Optional[Dict[str, Any]] = Field(default=None, description="Summary of current traffic density")


class SimulationStatusResponse(BaseModel):
    """Detailed telemetry from the SUMO simulation layer."""

    is_running: bool = Field(description="True if SUMO process is active and TraCI socket is open")
    simulation_time: float = Field(default=0.0, description="Current simulation time in seconds")
    traffic_light_id: Optional[str] = Field(default=None, description="ID of primary controlled junction signal ('C')")
    current_phase: Optional[int] = Field(default=None, description="Current active phase index (0=NS green, 2=EW green)")
    current_state: Optional[str] = Field(default=None, description="Current light state string (e.g. 'GGGggrrrrrGGGggrrrrr')")
    vehicle_count: int = Field(default=0, description="Number of vehicles currently navigating the network")
    active_vehicles: List[str] = Field(default_factory=list, description="IDs of active vehicles")


class StartSimulationRequest(BaseModel):
    """Request payload to initialize the SUMO simulation."""

    gui: bool = Field(default=False, description="If True, launch sumo-gui instead of headless sumo")


class RunCycleRequest(BaseModel):
    """Request payload to trigger one or more controlled traffic cycles."""

    cycles: int = Field(default=1, ge=1, le=50, description="Number of sequential control cycles to execute")
    advance_steps: int = Field(default=5, ge=1, le=60, description="Simulation steps to advance per cycle")


class CycleExecutionReport(BaseModel):
    """Execution telemetry for a single control cycle."""

    cycle_index: int = Field(description="Sequence index of the cycle")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc), description="Cycle execution timestamp")
    selected_approach: str = Field(description="Approach chosen for green priority")
    allocated_green_sec: float = Field(description="Allocated green time in seconds")
    strategy: str = Field(description="Applied strategy: 'adaptive_priority', 'emergency_preemption', 'safe_fixed_fallback'")
    is_validated: bool = Field(description="True if passed Safety Validator")
    applied_to_simulation: bool = Field(description="True if sent to SUMO; False if rejected by safety validation")
    simulation_phase_before: Optional[int] = Field(default=None, description="SUMO phase before actuation")
    simulation_phase_after: Optional[int] = Field(default=None, description="SUMO phase after actuation")
    active_vehicles_after: int = Field(default=0, description="Vehicle count in SUMO following actuation")
    simulation_time_after: float = Field(default=0.0, description="Simulation time in seconds following actuation")
    explanation: str = Field(default="", description="Decision Engine rationale")


class RunCycleResponse(BaseModel):
    """Response containing execution results for all requested control cycles."""

    status: str = Field(description="Execution status ('success', 'partial', 'failed')")
    cycles_executed: int = Field(description="Number of cycles executed")
    results: List[CycleExecutionReport] = Field(default_factory=list, description="Detailed cycle execution reports")
