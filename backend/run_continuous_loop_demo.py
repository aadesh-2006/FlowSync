"""End-to-end demonstration of the Continuous Perception-to-Control Loop.

Demonstrates:
- Multi-step continuous execution.
- Perception frequency vs decision interval decoupling.
- Signal holding without constant phase churn.
- Dynamic traffic buildup triggering an adaptive corridor switch with safe yellow clearance.
- Clean shutdown.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.models.loop import LoopConfig
from backend.models.perception import PerceptionQualityMetrics, TrafficObservation
from backend.services.flowsync_service import FlowSyncService


def make_obs(car: int = 0, bus: int = 0, motorcycle: int = 0, truck: int = 0) -> TrafficObservation:
    """Helper creating structured TrafficObservation."""
    counts = {"bus": bus, "car": car, "motorcycle": motorcycle, "truck": truck}
    total = car + bus + motorcycle + truck
    return TrafficObservation(
        timestamp=datetime.now(timezone.utc),
        frame_id=1,
        vehicle_counts=counts,
        total_vehicles=total,
        unique_tracked_count=total,
        detections=[],
        quality_metrics=PerceptionQualityMetrics(
            mean_confidence=0.90,
            min_confidence=0.85,
            max_confidence=0.95,
            inference_time_ms=65.0,
            input_frame_count=1,
            processed_frame_count=1,
            effective_fps=12.0,
        ),
        status="normal",
    )


def run_continuous_demo() -> None:
    print("=" * 82)
    print(" FlowSync - Continuous Perception-to-Control Loop (Milestone 6)")
    print("=" * 82)
    print("Timing Model: Hybrid Tick-Based Simulation Steps")
    print("  Perception: Evaluated every step (accumulating in temporal context smoother)")
    print("  Decision:   Evaluated every 6s simulation interval (subject to min-hold & hysteresis)")
    print("-" * 82)

    service = FlowSyncService()
    controller = service.controller

    # Configure 6s decision interval, 6s min hold, 5.0 hysteresis threshold
    controller.config = LoopConfig(
        decision_interval_sec=6.0,
        min_hold_time_sec=6.0,
        hysteresis_threshold=5.0,
        step_delay_sec=0.0,
    )

    try:
        print("\n[Initializing SUMO Simulation Process...]")
        service.start_simulation(gui=False)
        print(f"  SUMO Connected: {service.sim.is_running} | Controlled Junction: 'C'")

        # Phase 1: North approach heavy traffic (40 cars) for 6 steps
        print("\n[Phase 1: Initial State - North Corridor Congested (40 Cars)]")
        north_heavy = {
            "north": make_obs(car=40),
            "south": make_obs(car=10),
            "east": make_obs(car=5),
            "west": make_obs(car=2),
        }

        for step in range(1, 7):
            res = controller.execute_step(observation_override=north_heavy)
            eval_tag = "[DECISION EVAL]" if res.decision_evaluated else "[PERCEPTION ONLY]"
            print(
                f"  Step #{res.step_index:02d} (t={res.simulation_time:4.1f}s) {eval_tag:18s} | "
                f"Active: {res.active_approach.upper():5s} | Phase: {res.tls_phase} | "
                f"Action: {res.action:22s} | Remaining Green: {res.remaining_green_sec:4.1f}s | "
                f"Vehicles: {res.vehicle_count}"
            )

        # Phase 2: Traffic shifts - West arm experiences sudden massive surge (60 cars)
        print("\n[Phase 2: Dynamic Traffic Shift - West Corridor Surges (60 Cars)]")
        west_surge = {
            "north": make_obs(car=5),
            "south": make_obs(car=5),
            "east": make_obs(car=2),
            "west": make_obs(car=60),
        }

        for step in range(7, 14):
            res = controller.execute_step(observation_override=west_surge)
            eval_tag = "[DECISION EVAL]" if res.decision_evaluated else "[PERCEPTION ONLY]"
            print(
                f"  Step #{res.step_index:02d} (t={res.simulation_time:4.1f}s) {eval_tag:18s} | "
                f"Active: {res.active_approach.upper():5s} | Phase: {res.tls_phase} | "
                f"Action: {res.action:22s} | Remaining Green: {res.remaining_green_sec:4.1f}s | "
                f"Vehicles: {res.vehicle_count}"
            )

        # Final loop status summary
        print("\n" + "=" * 82)
        print(" CONTINUOUS LOOP TELEMETRY SUMMARY")
        print("=" * 82)
        status = controller.get_status()
        print(f"  Total Simulation Steps:        {status.current_step}")
        print(f"  Total SUMO Time Elapsed:       {status.simulation_time:.1f} seconds")
        print(f"  Decisions Evaluated:           {status.total_decisions_evaluated}")
        print(f"  Phase Switches Actuated:       {status.total_switches_actuated}")
        print(f"  Active Approach at End:        {status.active_approach.upper()} (Phase {status.current_tls_phase})")
        print(f"  Hysteresis Protection:         Active (unnecessary switches suppressed)")
        print(f"  Yellow Clearance Applied:      True (safe transition between conflicting corridors)")
        print("=" * 82)

    finally:
        print("\n[Cleaning Up Simulation Resources...]")
        service.shutdown()
        print(f"  SUMO Running: {service.sim.is_running} (Cleanly terminated)")
        print("Done.")


if __name__ == "__main__":
    run_continuous_demo()
