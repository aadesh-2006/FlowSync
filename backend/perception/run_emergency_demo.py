"""Demonstration script for Emergency Vehicle and Light Perception (Milestone 7).

Demonstrates:
1. Ambulance + Light ON  -> Emergency Priority Granted (TRUE)
2. Ambulance + Light OFF -> Normal Civilian Priority (FALSE)
3. Ambulance + Light UNKNOWN -> Priority Withheld for Safety (FALSE)
4. Confidence Gating: High vehicle confidence + low light confidence -> UNKNOWN (FALSE)
5. Temporal Stability: Noise suppression across tracked frames.
6. Context Integration: Emergency status cleanly flows to Decision Engine without TraCI coupling.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.decision.engine import DecisionEngine
from backend.models.perception import PerceptionQualityMetrics, TrafficObservation
from backend.perception.adapter import build_intersection_context
from backend.perception.emergency import EmergencyPerceptionModule


def run_demo() -> None:
    print("=" * 82)
    print(" FlowSync - Emergency Vehicle & Light Perception Demonstration (Milestone 7)")
    print("=" * 82)
    print("Core Rule: Emergency vehicle type alone NEVER grants priority.")
    print("           Emergency priority is active ONLY when:")
    print("           Emergency-capable vehicle AND emergency light confirmed ON.")
    print("-" * 82)

    module = EmergencyPerceptionModule(
        min_vehicle_confidence=0.50,
        min_light_confidence=0.60,
    )

    # 1. Ambulance + Light ON
    print("\n[Scenario 1: Ambulance with Emergency Beacon ON]")
    meta_on = {"emergency_type": "ambulance", "type_confidence": 0.95, "light_state": "ON", "light_confidence": 0.92}
    module.evaluate_vehicle("bus", 0.95, track_id=101, metadata=meta_on)
    res_on = module.evaluate_vehicle("bus", 0.95, track_id=101, metadata=meta_on)
    print(f"  Vehicle Type:         {res_on.vehicle_type.upper()}")
    print(f"  Emergency Capable:    {res_on.is_emergency_capable}")
    print(f"  Light State:          {res_on.light_state} (Confidence: {res_on.light_confidence:.2f})")
    print(f"  Emergency Priority:   {res_on.is_emergency_active} [ACTIVE]")
    print(f"  Rationale:            {res_on.status_reason}")

    # 2. Ambulance + Light OFF
    print("\n[Scenario 2: Ambulance with Emergency Beacon OFF (Normal Civilian Mode)]")
    meta_off = {"emergency_type": "ambulance", "type_confidence": 0.95, "light_state": "OFF", "light_confidence": 0.88}
    res_off = module.evaluate_vehicle("bus", 0.95, track_id=102, metadata=meta_off)
    print(f"  Vehicle Type:         {res_off.vehicle_type.upper()}")
    print(f"  Emergency Capable:    {res_off.is_emergency_capable}")
    print(f"  Light State:          {res_off.light_state} (Confidence: {res_off.light_confidence:.2f})")
    print(f"  Emergency Priority:   {res_off.is_emergency_active} [WITHHELD]")
    print(f"  Rationale:            {res_off.status_reason}")

    # 3. Ambulance + Light UNKNOWN
    print("\n[Scenario 3: Ambulance with Light State UNKNOWN (Occluded / Ambiguous)]")
    meta_unk = {"emergency_type": "ambulance", "type_confidence": 0.95, "light_state": "UNKNOWN", "light_confidence": 0.0}
    res_unk = module.evaluate_vehicle("bus", 0.95, track_id=103, metadata=meta_unk)
    print(f"  Vehicle Type:         {res_unk.vehicle_type.upper()}")
    print(f"  Emergency Capable:    {res_unk.is_emergency_capable}")
    print(f"  Light State:          {res_unk.light_state}")
    print(f"  Emergency Priority:   {res_unk.is_emergency_active} [WITHHELD]")
    print(f"  Rationale:            {res_unk.status_reason}")

    # 4. Confidence Filtering: High vehicle conf + Low light conf
    print("\n[Scenario 4: High Vehicle Confidence (0.99) but Low Light Confidence (0.25)]")
    meta_low = {"emergency_type": "ambulance", "type_confidence": 0.99, "light_state": "ON", "light_confidence": 0.25}
    res_low = module.evaluate_vehicle("bus", 0.99, track_id=104, metadata=meta_low)
    print(f"  Vehicle Confidence:   {res_low.vehicle_confidence:.2f}")
    print(f"  Light Confidence:     {res_low.light_confidence:.2f} (Threshold: 0.60)")
    print(f"  Effective State:      {res_low.light_state}")
    print(f"  Emergency Priority:   {res_low.is_emergency_active} [REJECTED]")
    print(f"  Rationale:            {res_low.status_reason}")

    # 5. Temporal Confirmation and Noise Filtering
    print("\n[Scenario 5: Multi-Frame Temporal Filtering (Track ID #200)]")
    print("  Frame 1: Light ON (accumulating confirmation...)")
    t1 = module.evaluate_vehicle("car", 0.90, track_id=200, metadata=meta_on)
    print(f"    State: {t1.light_state} | Active: {t1.is_emergency_active}")

    print("  Frame 2: Light ON (2nd consecutive frame -> confirmed)")
    t2 = module.evaluate_vehicle("car", 0.90, track_id=200, metadata=meta_on)
    print(f"    State: {t2.light_state} | Active: {t2.is_emergency_active}")

    print("  Frame 3: Single noisy OFF frame (latch prevents rapid toggling)")
    noisy_meta = {"emergency_type": "ambulance", "type_confidence": 0.90, "light_state": "OFF", "light_confidence": 0.85}
    t3 = module.evaluate_vehicle("car", 0.90, track_id=200, metadata=noisy_meta)
    print(f"    State: {t3.light_state} | Active: {t3.is_emergency_active} (Hysteresis latch holds ON)")

    # 6. Structured Traffic Context -> Decision Engine Integration
    print("\n[Scenario 6: Flow into Structured Traffic Context & Decision Engine]")
    obs_north = TrafficObservation(
        frame_id=1,
        vehicle_counts={"car": 25, "bus": 2, "motorcycle": 0, "truck": 0},
        total_vehicles=27,
        has_emergency=False,
        quality_metrics=PerceptionQualityMetrics(mean_confidence=0.88),
    )
    obs_west = TrafficObservation(
        frame_id=1,
        vehicle_counts={"car": 2, "bus": 0, "motorcycle": 0, "truck": 0},
        total_vehicles=2,
        has_emergency=True,
        emergency_vehicles=[res_on],
        quality_metrics=PerceptionQualityMetrics(mean_confidence=0.90),
    )
    context = build_intersection_context(
        observations_by_approach={"north": obs_north, "west": obs_west},
    )

    print(f"  North Corridor Traffic: 27 Vehicles | Emergency: {context.approaches['north'].has_emergency}")
    print(f"  West Corridor Traffic:  02 Vehicles | Emergency: {context.approaches['west'].has_emergency}")

    engine = DecisionEngine()
    decision = engine.decide(context)

    print("\n  Decision Engine Evaluation Result:")
    print(f"    Selected Corridor:    {decision.selected_approach.upper()}")
    print(f"    Strategy:             {decision.strategy}")
    print(f"    Green Allocation:     {decision.green_allocations[decision.selected_approach]:.1f}s")
    print(f"    Safety Validated:     {decision.is_validated}")
    print(f"    TraCI Coupling:       None (Clean Pydantic domain boundary)")

    print("\n" + "=" * 82)
    print(" DEMONSTRATION COMPLETE")
    print("=" * 82)


if __name__ == "__main__":
    run_demo()
