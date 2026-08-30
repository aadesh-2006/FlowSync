"""Runnable demonstration and benchmark script for the FlowSync Decision Engine.

Demonstrates:
1. Interview benchmark example: North=82, South=61, East=35, West=24.
2. Fairness & starvation mitigation (enforcing 240s service constraint).
3. Emergency preemption with safety clearance.
4. Safety Validator rejection of out-of-spec timings.
5. Degraded sensor fallback behavior.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.decision.engine import DecisionEngine, DecisionEngineConfig
from backend.decision.validator import SafetyValidator
from backend.models.decision import (
    ApproachTrafficContext,
    IntersectionTrafficContext,
    SignalDecision,
    VehicleCounts,
)


def make_context(
    north: int = 0,
    south: int = 0,
    east: int = 0,
    west: int = 0,
    waiting_times: dict[str, float] | None = None,
    emergencies: dict[str, bool] | None = None,
    degraded: bool = False,
) -> IntersectionTrafficContext:
    waits = waiting_times or {"north": 0.0, "south": 0.0, "east": 0.0, "west": 0.0}
    emg = emergencies or {"north": False, "south": False, "east": False, "west": False}
    counts = {
        "north": VehicleCounts(car=north),
        "south": VehicleCounts(car=south),
        "east": VehicleCounts(car=east),
        "west": VehicleCounts(car=west),
    }
    approaches = {
        app_id: ApproachTrafficContext(
            approach_id=app_id,  # type: ignore
            counts=counts[app_id],
            waiting_time_sec=waits.get(app_id, 0.0),
            has_emergency=emg.get(app_id, False),
            confidence=1.0 if not degraded else 0.1,
            is_degraded=degraded,
        )
        for app_id in ["north", "south", "east", "west"]
    }
    return IntersectionTrafficContext(
        timestamp=datetime.now(timezone.utc),
        approaches=approaches,  # type: ignore
        is_degraded=degraded,
    )


def run_demo() -> None:
    print("=" * 75)
    print(" FlowSync - Decision Engine Demonstration (Milestone 4)")
    print("=" * 75)

    engine = DecisionEngine(config=DecisionEngineConfig(enable_smoothing=False))

    # -------------------------------------------------------------
    # Scenario 1: Interview Benchmark Example (N=82, S=61, E=35, W=24)
    # -------------------------------------------------------------
    print("\n[Scenario 1: Interview Example (North=82, South=61, East=35, West=24)]")
    ctx1 = make_context(north=82, south=61, east=35, west=24)
    dec1 = engine.decide(ctx1)

    print(f"  Selected Next Approach: {dec1.selected_approach.upper()}")
    print(f"  Strategy:              {dec1.strategy}")
    print(f"  Priority Scores:       {dec1.priority_scores}")
    print(f"  Green Allocations:     {dec1.green_allocations}")
    print(f"  Total Cycle Duration:  {sum(dec1.green_allocations.values()):.1f}s (Budget <= 240s)")
    print(f"  Safety Validated:      {dec1.is_validated} ({dec1.validation_result.reason if dec1.validation_result else ''})")
    print(f"  Explanation:           {dec1.explanation}")

    # -------------------------------------------------------------
    # Scenario 2: Starvation Mitigation (240s Service Constraint)
    # -------------------------------------------------------------
    print("\n[Scenario 2: Starvation Prevention (Low Traffic West Waiting 240s)]")
    # West has only 3 cars, but has waited 240s; North has 60 cars waiting 10s
    ctx2 = make_context(
        north=60,
        south=30,
        east=10,
        west=3,
        waiting_times={"north": 10.0, "south": 20.0, "east": 15.0, "west": 240.0},
    )
    dec2 = engine.decide(ctx2)
    print(f"  Base Counts:           North=60 (wait 10s) vs West=3 (wait 240s)")
    print(f"  Effective Priorities:  {dec2.priority_scores}")
    print(f"  Selected Approach:     {dec2.selected_approach.upper()} (Starvation Preemption)")
    print(f"  Strategy:              {dec2.strategy}")
    print(f"  Green Allocations:     {dec2.green_allocations}")
    print(f"  Safety Validated:      {dec2.is_validated}")
    print(f"  Explanation:           {dec2.explanation}")

    # -------------------------------------------------------------
    # Scenario 3: Emergency Vehicle Preemption
    # -------------------------------------------------------------
    print("\n[Scenario 3: Emergency Vehicle Preemption with Safe Clearance]")
    # East has an active ambulance; North has heavy traffic
    ctx3 = make_context(
        north=70,
        south=50,
        east=4,
        west=15,
        emergencies={"north": False, "south": False, "east": True, "west": False},
    )
    dec3 = engine.decide(ctx3)
    print(f"  Emergency Detected On: {dec3.emergency_approach.upper() if dec3.emergency_approach else 'None'}")
    print(f"  Selected Approach:     {dec3.selected_approach.upper()}")
    print(f"  Strategy:              {dec3.strategy}")
    print(f"  Clearance Buffer:      {dec3.clearance_sec}s (Safe transition buffer)")
    print(f"  Green Allocations:     {dec3.green_allocations}")
    print(f"  Safety Validated:      {dec3.is_validated}")
    print(f"  Explanation:           {dec3.explanation}")

    # -------------------------------------------------------------
    # Scenario 4: Degraded Perception Sensor Fallback
    # -------------------------------------------------------------
    print("\n[Scenario 4: Degraded Perception / Low Confidence Sensor Fallback]")
    ctx4 = make_context(north=100, south=80, east=50, west=40, degraded=True)
    dec4 = engine.decide(ctx4)
    print(f"  Sensor State:          Degraded / Corrupted")
    print(f"  Strategy:              {dec4.strategy}")
    print(f"  Green Allocations:     {dec4.green_allocations} (Safe conservative baseline)")
    print(f"  Safety Validated:      {dec4.is_validated}")
    print(f"  Explanation:           {dec4.explanation}")

    # -------------------------------------------------------------
    # Scenario 5: Safety Validator Out-of-Spec Rejection
    # -------------------------------------------------------------
    print("\n[Scenario 5: Safety Validator Out-of-Spec Rejection]")
    validator = SafetyValidator()
    illegal_decision = SignalDecision(
        selected_approach="north",
        green_allocations={"north": 95.0, "south": 5.0, "east": 30.0, "west": 30.0},
        priority_scores={"north": 10.0, "south": 1.0, "east": 5.0, "west": 5.0},
    )
    val_res = validator.validate(illegal_decision)
    print(f"  Testing Illegal Proposal: North=95.0s (>60s max), South=5.0s (<15s min)")
    print(f"  Validation Result:        is_valid={val_res.is_valid}")
    print(f"  Violations Caught:        {val_res.violations}")
    print("=" * 75)


if __name__ == "__main__":
    run_demo()
