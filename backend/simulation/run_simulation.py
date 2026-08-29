"""Demonstration and verification script for the FlowSync SUMO + TraCI integration.

Runs a real SUMO simulation through TraCI, demonstrating:
1. Connection establishment.
2. Step-by-step simulation advancement.
3. Reading traffic light status and active vehicle telemetry.
4. Programmatically switching traffic light phases via TraCI.
5. Observing traffic continuation after the signal phase change.
6. Clean connection termination.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.simulation.client import SUMOSimulator


def run_demo(gui: bool = False, total_steps: int = 25) -> None:
    """Run the SUMO TraCI verification sequence."""
    config_path = PROJECT_ROOT / "simulation" / "intersection.sumocfg"

    print("=" * 70)
    print(" FlowSync - SUMO + TraCI Simulation Verification (Milestone 2B)")
    print("=" * 70)
    print(f"Configuration file: {config_path}")
    print(f"Execution mode: {'GUI (sumo-gui)' if gui else 'Headless (sumo)'}")
    print(f"Total planned steps: {total_steps}")
    print("-" * 70)

    sim = SUMOSimulator(config_path=config_path, gui=gui, step_length=1.0)

    try:
        print("[1/6] Starting SUMO and connecting via TraCI...")
        sim.start()
        print("  -> Connected successfully.")

        tls_ids = sim.get_traffic_light_ids()
        print(f"  -> Detected Traffic Lights: {tls_ids}")
        if not tls_ids:
            raise RuntimeError("No traffic lights found in the network!")

        tls_id = tls_ids[0]

        print("\n[2/6] Running initial simulation steps (Phase 0: North-South Green)...")
        for step in range(1, 11):
            sim_time = sim.step()
            phase = sim.get_traffic_light_phase(tls_id)
            state = sim.get_traffic_light_state(tls_id)
            veh_count = sim.get_vehicle_count()
            veh_ids = sim.get_vehicle_ids()

            print(
                f"  Step {step:02d} (t={sim_time:.1f}s) | "
                f"TLS '{tls_id}' Phase: {phase} | "
                f"State: {state} | "
                f"Active Vehicles: {veh_count} {veh_ids}"
            )

        print("\n[3/6] Inspecting vehicle telemetry...")
        active_vehs = sim.get_active_vehicles()
        for veh in active_vehs[:3]:  # Print sample telemetry
            print(
                f"  Vehicle [{veh['vehicle_id']}]: speed={veh['speed']} m/s, "
                f"lane={veh['lane_id']}, pos={veh['lane_position']}m"
            )

        # Demonstrate changing traffic light phase
        print("\n[4/6] Demonstrating TraCI traffic light phase change...")
        initial_phase = sim.get_traffic_light_phase(tls_id)
        initial_state = sim.get_traffic_light_state(tls_id)
        print(f"  Before Change -> Phase: {initial_phase}, State: {initial_state}")

        # Switch to Phase 2 (East-West Green)
        target_phase = 2
        print(f"  -> Sending TraCI command: setPhase('{tls_id}', {target_phase})...")
        sim.set_traffic_light_phase(tls_id, target_phase)

        # Step forward to apply and verify
        sim.step()
        new_phase = sim.get_traffic_light_phase(tls_id)
        new_state = sim.get_traffic_light_state(tls_id)
        print(f"  After Change  -> Phase: {new_phase}, State: {new_state}")

        assert new_phase == target_phase, f"Expected phase {target_phase}, got {new_phase}"
        print("  -> CONFIRMED: Traffic light phase successfully altered via TraCI!")

        print(f"\n[5/6] Continuing simulation through step {total_steps} under new phase...")
        for step in range(12, total_steps + 1):
            sim_time = sim.step()
            phase = sim.get_traffic_light_phase(tls_id)
            state = sim.get_traffic_light_state(tls_id)
            veh_count = sim.get_vehicle_count()
            print(
                f"  Step {step:02d} (t={sim_time:.1f}s) | "
                f"TLS '{tls_id}' Phase: {phase} | "
                f"State: {state} | "
                f"Active Vehicles: {veh_count}"
            )

        print("\n[6/6] Closing TraCI connection cleanly...")
        sim.close()
        print("  -> Simulation shut down cleanly. All checks PASSED.")
        print("=" * 70)

    except Exception as exc:
        print(f"\n[ERROR] Simulation run failed: {exc}")
        sim.close()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FlowSync TraCI Simulation Demo")
    parser.add_argument("--gui", action="store_true", help="Launch simulation with SUMO-GUI")
    parser.add_argument("--steps", type=int, default=25, help="Number of simulation steps to run")
    args = parser.parse_args()

    run_demo(gui=args.gui, total_steps=args.steps)
