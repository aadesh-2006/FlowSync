"""Continuous Perception-to-Control Loop for FlowSync.

Orchestrates the temporal loop:
[Frame / Input Stream]
        ↓ (Perception Frequency e.g. 5 FPS via FrameSampler)
[YOLO Detection & Tracking]
        ↓
[Traffic Context Accumulator & Smoother]
        ↓ (Control Decision Interval e.g. every 10s of simulation time)
[Decision Engine Evaluation & Hysteresis Check]
        ↓
[Safety Validation]
        ↓ (Safe Yellow Transition if corridor switch required)
[Signal Actuator -> SUMO TraCI]
        ↓ (Advance Simulation Step)
[Repeat]
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from backend.decision.engine import DecisionEngine
from backend.models.decision import (
    ApproachId,
    IntersectionTrafficContext,
    SignalDecision,
    VALID_APPROACHES,
)
from backend.models.loop import LoopConfig, LoopStatusResponse, StepResult
from backend.models.perception import TrafficObservation
from backend.perception.adapter import build_intersection_context
from backend.perception.pipeline import TrafficPerceptionPipeline
from backend.simulation.client import SUMOSimulator
from backend.simulation.signal_actuator import SignalActuator

logger = logging.getLogger(__name__)


class ContinuousTrafficController:
    """Manages continuous perception ingestion, temporal context accumulation,

    interval-gated decision calculation, and safe signal holding in SUMO.
    """

    def __init__(
        self,
        simulator: SUMOSimulator,
        signal_actuator: SignalActuator,
        perception_pipeline: Optional[TrafficPerceptionPipeline] = None,
        decision_engine: Optional[DecisionEngine] = None,
        config: Optional[LoopConfig] = None,
    ) -> None:
        self.sim = simulator
        self.actuator = signal_actuator
        self.perception = perception_pipeline or TrafficPerceptionPipeline()
        self.decision_engine = decision_engine or DecisionEngine()
        self.config = config or LoopConfig()

        # Threading and lifecycle flags
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # Loop state tracking
        self.current_step: int = 0
        self.active_approach: str = "north"
        self.current_tls_phase: int = 0
        self.phase_start_time: float = 0.0
        self.planned_duration: float = 30.0

        self.last_decision_sim_time: float = -999.0
        self.waiting_times: Dict[ApproachId, float] = {aid: 0.0 for aid in VALID_APPROACHES}

        self.total_decisions_evaluated: int = 0
        self.total_switches_actuated: int = 0
        self.consecutive_errors: int = 0

        self.latest_decision: Optional[SignalDecision] = None
        self.latest_context: Optional[IntersectionTrafficContext] = None
        self.latest_step_result: Optional[StepResult] = None
        self.history: List[StepResult] = []

    @property
    def is_running(self) -> bool:
        """True if the background loop thread is active."""
        return self._thread is not None and self._thread.is_alive()

    # --- Step-by-Step Execution Engine ---

    def execute_step(
        self,
        observation_override: Optional[Dict[ApproachId, TrafficObservation]] = None,
    ) -> StepResult:
        """Execute one discrete control loop step.

        Synchronization Model:
        - 1 call to execute_step = 1 second of SUMO simulation progression.
        - Perception ingestion occurs every step (accumulating in the temporal context smoother).
        - Decision evaluation occurs only when the decision interval has elapsed AND
          minimum green duration is satisfied.

        Args:
            observation_override: Optional explicit observations per approach (used for deterministic testing).

        Returns:
            StepResult documenting actions taken on this step.
        """
        with self._lock:
            # 1. Ensure simulation is active
            if not self.sim.is_running:
                self.sim.start()
                self.current_tls_phase = self.sim.get_traffic_light_phase("C")
                self.phase_start_time = self.sim.get_time()

            tls_id = "C"
            current_sim_time = self.sim.get_time()
            self.current_step += 1

            # 2. Ingest Perception
            observations = observation_override
            if observations is None:
                observations = self._collect_perception_observations()

            # 3. Update Traffic Context & Waiting Times
            context = build_intersection_context(
                observations_by_approach=observations,
                waiting_times=self.waiting_times.copy(),
            )
            self.latest_context = context

            # Calculate phase timers
            time_in_current_phase = current_sim_time - self.phase_start_time
            remaining_green = max(0.0, self.planned_duration - time_in_current_phase)
            time_since_last_decision = current_sim_time - self.last_decision_sim_time

            # 4. Check Decision Interval & Hold Criteria
            action = "HOLD_CURRENT_SIGNAL"
            decision_evaluated = False
            decision_summary = None
            explanation = f"Holding active green on approach '{self.active_approach}' ({remaining_green:.1f}s remaining)."

            # Evaluate decision if:
            # a) Initial startup (last_decision_sim_time < 0) OR
            # b) Decision interval has elapsed AND minimum hold time has passed
            can_evaluate = (self.last_decision_sim_time < 0.0) or (
                time_since_last_decision >= self.config.decision_interval_sec
                and time_in_current_phase >= self.config.min_hold_time_sec
            )

            if can_evaluate:
                decision_evaluated = True
                self.total_decisions_evaluated += 1
                self.last_decision_sim_time = current_sim_time

                try:
                    # 5. Evaluate Decision Engine
                    candidate_decision = self.decision_engine.decide(context)
                    self.latest_decision = candidate_decision
                    decision_summary = {
                        "selected_approach": candidate_decision.selected_approach,
                        "strategy": candidate_decision.strategy,
                        "is_validated": candidate_decision.is_validated,
                        "green_allocations": candidate_decision.green_allocations,
                    }

                    if not candidate_decision.is_validated:
                        action = "VALIDATION_REJECTED"
                        explanation = f"Decision rejected by Safety Validator: {candidate_decision.validation_result.reason if candidate_decision.validation_result else ''}."
                        self.consecutive_errors += 1
                    else:
                        self.consecutive_errors = 0
                        candidate_approach = candidate_decision.selected_approach

                        # 6. Check Decision Hysteresis / Stability
                        if candidate_approach == self.active_approach:
                            # Same approach: Extend green allocation without yellow switching
                            new_duration = candidate_decision.green_allocations.get(candidate_approach, 30.0)
                            self.planned_duration = new_duration
                            self.sim.set_phase_duration(tls_id, new_duration)
                            action = "EXTEND_CURRENT_GREEN"
                            explanation = f"Extended green on approach '{self.active_approach}' (new duration={new_duration:.1f}s)."
                        else:
                            # Corridor switch requested: Check hysteresis stability
                            curr_priority = candidate_decision.priority_scores.get(self.active_approach, 0.0)
                            cand_priority = candidate_decision.priority_scores.get(candidate_approach, 0.0)
                            priority_margin = cand_priority - curr_priority

                            # If remaining green is significant and margin is below threshold, hold current green
                            if remaining_green > 5.0 and priority_margin < self.config.hysteresis_threshold:
                                action = "HOLD_CURRENT_SIGNAL"
                                explanation = (
                                    f"Hysteresis filter held approach '{self.active_approach}'; "
                                    f"margin ({priority_margin:.1f}) < threshold ({self.config.hysteresis_threshold:.1f})."
                                )
                            else:
                                # Execute safe switch with yellow clearance
                                actuation = self.actuator.apply_decision(
                                    candidate_decision, self.sim, tls_id=tls_id
                                )
                                self.total_switches_actuated += 1
                                self.active_approach = candidate_approach
                                self.phase_start_time = self.sim.get_time()
                                self.planned_duration = candidate_decision.green_allocations.get(candidate_approach, 30.0)
                                self.current_tls_phase = actuation.get("phase_after", self.sim.get_traffic_light_phase(tls_id))
                                action = "SWITCH_PHASE"
                                explanation = (
                                    f"Switched green to approach '{candidate_approach}' "
                                    f"(allocated={self.planned_duration:.1f}s, yellow clearance applied={actuation.get('yellow_clearance_applied')})."
                                )

                except Exception as exc:
                    logger.error("Error evaluating decision cycle on step %d: %s", self.current_step, exc)
                    action = "ERROR_FALLBACK"
                    explanation = f"Exception during decision evaluation: {exc}. Retaining current signal safely."
                    self.consecutive_errors += 1

            # 7. Advance Simulation Step
            self.sim.step()
            new_sim_time = self.sim.get_time()
            self.current_tls_phase = self.sim.get_traffic_light_phase(tls_id)
            vehicle_count = self.sim.get_vehicle_count()

            # 8. Update Waiting Times for unserved approaches
            for aid in VALID_APPROACHES:
                if aid == self.active_approach:
                    self.waiting_times[aid] = 0.0
                else:
                    self.waiting_times[aid] += 1.0

            result = StepResult(
                step_index=self.current_step,
                simulation_time=new_sim_time,
                active_approach=self.active_approach,
                tls_phase=self.current_tls_phase,
                action=action,
                decision_evaluated=decision_evaluated,
                remaining_green_sec=max(0.0, self.planned_duration - (new_sim_time - self.phase_start_time)),
                vehicle_count=vehicle_count,
                decision_summary=decision_summary,
                explanation=explanation,
            )

            self.latest_step_result = result
            self.history.append(result)
            return result

    def run_steps(
        self,
        num_steps: int,
        observation_sequence: Optional[List[Dict[ApproachId, TrafficObservation]]] = None,
    ) -> List[StepResult]:
        """Execute a deterministic sequence of N control steps.

        Args:
            num_steps: Number of steps to advance.
            observation_sequence: Optional per-step observations for scenario testing.

        Returns:
            List of StepResult telemetry objects.
        """
        results: List[StepResult] = []
        for i in range(num_steps):
            obs = observation_sequence[i] if observation_sequence and i < len(observation_sequence) else None
            res = self.execute_step(observation_override=obs)
            results.append(res)
        return results

    # --- Background Loop Execution ---

    def start_background_loop(self) -> None:
        """Start the continuous control loop in a managed background daemon thread."""
        with self._lock:
            if self.is_running:
                logger.warning("Continuous control loop is already running.")
                return

            if not self.sim.is_running:
                self.sim.start()

            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop_worker,
                name="FlowSync-ControlLoop",
                daemon=True,
            )
            self._thread.start()
            logger.info("Continuous control loop background thread started.")

    def stop_background_loop(self, timeout_sec: float = 5.0) -> None:
        """Signal the background loop to stop and wait for clean thread termination."""
        if not self.is_running:
            return

        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=timeout_sec)
            self._thread = None
        logger.info("Continuous control loop background thread stopped cleanly.")

    def _run_loop_worker(self) -> None:
        """Worker executing steps continuously until signaled to stop."""
        logger.info("Continuous control loop worker running...")
        while not self._stop_event.is_set():
            try:
                self.execute_step()
                if self.config.step_delay_sec > 0:
                    time.sleep(self.config.step_delay_sec)
            except Exception as exc:
                logger.error("Unhandled exception in control loop worker: %s", exc)
                time.sleep(0.5)

    # --- State & Telemetry ---

    def get_status(self) -> LoopStatusResponse:
        """Query real-time status of the continuous control loop."""
        with self._lock:
            sim_time = self.sim.get_time() if self.sim.is_running else 0.0
            remaining = max(0.0, self.planned_duration - (sim_time - self.phase_start_time))

            state = "idle"
            if self.is_running:
                state = "running"
                if self.consecutive_errors > 2:
                    state = "error"
                elif self.latest_context and self.latest_context.is_degraded:
                    state = "degraded"

            return LoopStatusResponse(
                is_running=self.is_running,
                state=state,
                current_step=self.current_step,
                simulation_time=sim_time,
                active_approach=self.active_approach,
                current_tls_phase=self.current_tls_phase,
                remaining_green_sec=remaining,
                decision_interval_sec=self.config.decision_interval_sec,
                total_decisions_evaluated=self.total_decisions_evaluated,
                total_switches_actuated=self.total_switches_actuated,
                consecutive_errors=self.consecutive_errors,
                latest_step_result=self.latest_step_result,
            )

    def reset_state(self) -> None:
        """Reset internal counters, timers, and history."""
        with self._lock:
            self.current_step = 0
            self.active_approach = "north"
            self.current_tls_phase = 0
            self.phase_start_time = 0.0
            self.planned_duration = 30.0
            self.last_decision_sim_time = -999.0
            self.waiting_times = {aid: 0.0 for aid in VALID_APPROACHES}
            self.total_decisions_evaluated = 0
            self.total_switches_actuated = 0
            self.consecutive_errors = 0
            self.latest_decision = None
            self.latest_context = None
            self.latest_step_result = None
            self.history.clear()
            self.decision_engine.reset_history()

    def _collect_perception_observations(self) -> Dict[ApproachId, TrafficObservation]:
        """Obtain real perception observations using reference asset."""
        from pathlib import Path
        import numpy as np

        ref_image = Path(__file__).resolve().parent.parent.parent / "data" / "videos" / "sample_bus.jpg"
        obs_map: Dict[ApproachId, TrafficObservation] = {}

        if ref_image.exists():
            obs = self.perception.process_image(ref_image)
            obs_map["north"] = obs
        else:
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            obs = self.perception.process_frame(blank, frame_id=self.current_step, force_process=True)
            if obs:
                obs_map["north"] = obs

        return obs_map
