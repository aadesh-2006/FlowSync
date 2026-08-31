"""Central Application Service / Orchestrator for FlowSync.

Coordinates the complete end-to-end flow:
Perception -> Traffic Context -> Decision Engine -> Safety Validator -> Signal Actuator -> SUMO
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from backend.decision.engine import DecisionEngine, DecisionEngineConfig
from backend.models.api import (
    CycleExecutionReport,
    RunCycleResponse,
    SimulationStatusResponse,
    SystemStatusResponse,
)
from backend.models.decision import (
    ApproachId,
    IntersectionTrafficContext,
    SignalDecision,
    VALID_APPROACHES,
)
from backend.models.perception import TrafficObservation
from backend.perception.adapter import build_intersection_context
from backend.perception.pipeline import TrafficPerceptionPipeline
from backend.simulation.client import SUMOSimulator
from backend.simulation.signal_actuator import SignalActuator

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SUMO_CONFIG = PROJECT_ROOT / "simulation" / "intersection.sumocfg"
DEFAULT_TEST_IMAGE = PROJECT_ROOT / "data" / "videos" / "sample_bus.jpg"


class FlowSyncService:
    """Orchestrates end-to-end traffic perception, decision making, and simulation actuation.

    Maintains a single, coherent application state and avoids redundant SUMO lifecycles.
    """

    def __init__(
        self,
        sumo_config_path: Path | str | None = None,
        perception_pipeline: Optional[TrafficPerceptionPipeline] = None,
        decision_engine: Optional[DecisionEngine] = None,
        signal_actuator: Optional[SignalActuator] = None,
    ) -> None:
        self.config_path = Path(sumo_config_path or DEFAULT_SUMO_CONFIG)

        # Domain layer components (isolated, decoupled)
        self.sim = SUMOSimulator(config_path=self.config_path, gui=False)
        self.actuator = signal_actuator or SignalActuator(yellow_duration_steps=3)
        self.perception = perception_pipeline or TrafficPerceptionPipeline()
        self.decision_engine = decision_engine or DecisionEngine()

        # Continuous Traffic Controller (Milestone 6)
        from backend.services.continuous_controller import ContinuousTrafficController
        self.controller = ContinuousTrafficController(
            simulator=self.sim,
            signal_actuator=self.actuator,
            perception_pipeline=self.perception,
            decision_engine=self.decision_engine,
        )

        # Coherent application state
        self._lock = threading.Lock()
        self._waiting_times: Dict[ApproachId, float] = {app_id: 0.0 for app_id in VALID_APPROACHES}
        self._total_cycles_executed: int = 0
        self._latest_context: Optional[IntersectionTrafficContext] = None
        self._latest_decision: Optional[SignalDecision] = None
        self._last_cycle_timestamp: Optional[datetime] = None
        self._history: List[CycleExecutionReport] = []

    # --- Simulation Lifecycle Management ---

    def start_simulation(self, gui: bool = False) -> None:
        """Start the SUMO simulation instance if not already running."""
        with self._lock:
            if self.sim.is_running:
                logger.info("SUMO simulation is already running (reusing existing process).")
                return

            if gui != self.sim.gui:
                self.sim = SUMOSimulator(config_path=self.config_path, gui=gui)
                self.controller.sim = self.sim

            self.sim.start()
            logger.info("SUMO simulation started successfully.")

    def stop_simulation(self) -> None:
        """Stop and cleanly terminate the SUMO TraCI connection."""
        with self._lock:
            if self.controller.is_running:
                self.controller.stop_background_loop()
            if self.sim.is_running:
                self.sim.close()
                logger.info("SUMO simulation terminated cleanly.")

    def shutdown(self) -> None:
        """Application shutdown hook: release simulation resources."""
        self.controller.stop_background_loop()
        self.stop_simulation()

    # --- Continuous Loop Controls (Milestone 6) ---

    def start_continuous_loop(
        self,
        decision_interval_sec: float = 10.0,
        min_hold_time_sec: float = 15.0,
        step_delay_sec: float = 0.05,
        gui: bool = False,
    ) -> None:
        """Start the continuous perception-to-control loop in a managed background thread."""
        with self._lock:
            if self.controller.is_running:
                logger.warning("Continuous control loop is already active.")
                return

            self.controller.config.decision_interval_sec = decision_interval_sec
            self.controller.config.min_hold_time_sec = min_hold_time_sec
            self.controller.config.step_delay_sec = step_delay_sec

            if not self.sim.is_running:
                self.start_simulation(gui=gui)

            self.controller.start_background_loop()

    def stop_continuous_loop(self) -> None:
        """Stop the continuous background control loop."""
        self.controller.stop_background_loop()

    def get_loop_status(self):
        """Query real-time continuous loop status and telemetry."""
        return self.controller.get_status()

    def step_continuous_loop(self, steps: int = 1):
        """Advance the continuous control loop by N discrete simulation steps."""
        return self.controller.run_steps(num_steps=steps)

    # --- Telemetry & State Queries ---

    def get_system_status(self) -> SystemStatusResponse:
        """Query high-level system status and recent execution telemetry."""
        with self._lock:
            sim_active = self.sim.is_running
            status = "running" if sim_active else "idle"
            if self._latest_context and self._latest_context.is_degraded:
                status = "degraded"

            latest_dec_dict = (
                {
                    "selected_approach": self._latest_decision.selected_approach,
                    "strategy": self._latest_decision.strategy,
                    "green_allocations": self._latest_decision.green_allocations,
                    "is_validated": self._latest_decision.is_validated,
                    "explanation": self._latest_decision.explanation,
                }
                if self._latest_decision
                else None
            )

            context_summary = None
            if self._latest_context:
                context_summary = {
                    app_id: app_ctx.counts.model_dump()
                    for app_id, app_ctx in self._latest_context.approaches.items()
                }

            return SystemStatusResponse(
                status=status,
                version="0.1.0",
                simulation_active=sim_active,
                total_cycles_executed=self._total_cycles_executed,
                last_cycle_timestamp=self._last_cycle_timestamp,
                latest_decision=latest_dec_dict,
                latest_context_summary=context_summary,
            )

    def get_simulation_status(self) -> SimulationStatusResponse:
        """Query detailed telemetry from the active simulation layer."""
        with self._lock:
            if not self.sim.is_running:
                return SimulationStatusResponse(
                    is_running=False,
                    simulation_time=0.0,
                    traffic_light_id="C",
                    current_phase=None,
                    current_state=None,
                    vehicle_count=0,
                    active_vehicles=[],
                )

            tls_id = "C"
            try:
                sim_time = self.sim.get_time()
                phase = self.sim.get_traffic_light_phase(tls_id)
                state = self.sim.get_traffic_light_state(tls_id)
                veh_count = self.sim.get_vehicle_count()
                veh_ids = self.sim.get_vehicle_ids()
            except Exception as exc:
                logger.error("Error reading simulation telemetry: %s", exc)
                return SimulationStatusResponse(
                    is_running=False,
                    simulation_time=0.0,
                    traffic_light_id=tls_id,
                )

            return SimulationStatusResponse(
                is_running=True,
                simulation_time=sim_time,
                traffic_light_id=tls_id,
                current_phase=phase,
                current_state=state,
                vehicle_count=veh_count,
                active_vehicles=veh_ids,
            )

    # --- End-to-End Control Cycle ---

    def run_control_cycle(
        self,
        approach_observations: Optional[Dict[ApproachId, TrafficObservation]] = None,
        advance_steps: int = 5,
    ) -> CycleExecutionReport:
        """Execute one complete end-to-end traffic control cycle.

        1. Obtain perception observations.
        2. Assemble traffic context with accumulated waiting times.
        3. Decision Engine computes optimal priority and green allocations.
        4. Safety Validator checks proposal.
        5. If valid, Signal Actuator commands SUMO traffic light safely.
        6. Advance simulation forward.
        7. Update waiting times and state.

        Args:
            approach_observations: Optional precomputed observations per approach.
                If None, uses real perception pipeline on default reference asset.
            advance_steps: Simulation steps to step forward after signal actuation.

        Returns:
            CycleExecutionReport with detailed telemetry.
        """
        with self._lock:
            # Ensure simulation is running
            if not self.sim.is_running:
                self.sim.start()

            tls_id = "C"
            phase_before = self.sim.get_traffic_light_phase(tls_id)

            # 1. Perception Layer -> Produce TrafficObservation
            if approach_observations is None:
                approach_observations = self._generate_perception_observations()

            # 2. Assemble Traffic Context
            context = build_intersection_context(
                observations_by_approach=approach_observations,
                waiting_times=self._waiting_times.copy(),
            )
            self._latest_context = context

            # 3. Decision Engine & Safety Validation
            decision = self.decision_engine.decide(context)
            self._latest_decision = decision

            # 4. Actuation Decision Gate
            applied = False
            phase_after = phase_before

            if decision.is_validated:
                # Validated: Send safe actuation command to SUMO
                actuation_info = self.actuator.apply_decision(decision, self.sim, tls_id=tls_id)
                phase_after = actuation_info.get("phase_after", phase_before)
                applied = True

                # Advance simulation steps under the active signal
                for _ in range(advance_steps):
                    self.sim.step()

                # 5. Update waiting times based on elapsed duration
                served = decision.selected_approach
                allocated_dur = decision.green_allocations.get(served, 15.0)
                for app_id in VALID_APPROACHES:
                    if app_id == served:
                        self._waiting_times[app_id] = 0.0
                    else:
                        self._waiting_times[app_id] += float(allocated_dur)
            else:
                logger.error(
                    "Safety validation FAILED for proposed decision! Command NOT sent to SUMO. Reason: %s",
                    decision.validation_result.reason if decision.validation_result else "Unknown",
                )

            # Query simulation state after actuation
            veh_count_after = self.sim.get_vehicle_count()
            sim_time_after = self.sim.get_time()

            self._total_cycles_executed += 1
            now_utc = datetime.now(timezone.utc)
            self._last_cycle_timestamp = now_utc

            report = CycleExecutionReport(
                cycle_index=self._total_cycles_executed,
                timestamp=now_utc,
                selected_approach=decision.selected_approach,
                allocated_green_sec=decision.green_allocations.get(decision.selected_approach, 0.0),
                strategy=decision.strategy,
                is_validated=decision.is_validated,
                applied_to_simulation=applied,
                simulation_phase_before=phase_before,
                simulation_phase_after=phase_after,
                active_vehicles_after=veh_count_after,
                simulation_time_after=sim_time_after,
                explanation=decision.explanation,
            )

            self._history.append(report)
            return report

    def run_multiple_cycles(self, count: int = 1, advance_steps: int = 5) -> RunCycleResponse:
        """Execute a sequence of control cycles."""
        results: List[CycleExecutionReport] = []
        for _ in range(count):
            report = self.run_control_cycle(advance_steps=advance_steps)
            results.append(report)

        return RunCycleResponse(
            status="success",
            cycles_executed=len(results),
            results=results,
        )

    def reset_state(self) -> None:
        """Reset cycle counters, waiting times, and decision histories."""
        with self._lock:
            self._waiting_times = {app_id: 0.0 for app_id in VALID_APPROACHES}
            self._total_cycles_executed = 0
            self._latest_context = None
            self._latest_decision = None
            self._last_cycle_timestamp = None
            self._history.clear()
            self.decision_engine.reset_history()
            self.controller.reset_state()

    # --- Internal Helpers ---

    def _generate_perception_observations(self) -> Dict[ApproachId, TrafficObservation]:
        """Obtain real perception observations using local reference asset."""
        obs_map: Dict[ApproachId, TrafficObservation] = {}

        if DEFAULT_TEST_IMAGE.exists():
            base_obs = self.perception.process_image(DEFAULT_TEST_IMAGE)
            obs_map["north"] = base_obs
        else:
            # Blank zero observation fallback if asset unavailable
            black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            obs = self.perception.process_frame(black_frame, frame_id=0, force_process=True)
            if obs:
                obs_map["north"] = obs

        return obs_map
