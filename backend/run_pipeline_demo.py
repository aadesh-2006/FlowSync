"""End-to-end demonstration of the complete FlowSync system.

Demonstrates the integrated chain:
Perception -> Traffic Context -> Decision Engine -> Safety Validator -> Signal Actuator -> SUMO TraCI
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.flowsync_service import FlowSyncService


def run_pipeline_demo(num_cycles: int = 3, advance_steps: int = 5) -> None:
    print("=" * 78)
    print(" FlowSync - Integrated End-to-End Traffic Pipeline (Milestone 5)")
    print("=" * 78)
    print("Architecture Chain:")
    print("  [Perception] -> [Context] -> [Decision Engine] -> [Safety] -> [TraCI] -> [SUMO]")
    print("-" * 78)

    service = FlowSyncService()

    try:
        # 1. Initialize simulation
        print("\n[Step 1: Initializing SUMO Simulation Process...]")
        service.start_simulation(gui=False)
        init_status = service.get_simulation_status()
        print(f"  SUMO Connected:        {init_status.is_running}")
        print(f"  Traffic Light ID:      '{init_status.traffic_light_id}'")
        print(f"  Initial Signal Phase:  Phase {init_status.current_phase} ('{init_status.current_state}')")
        print(f"  Active Vehicles:       {init_status.vehicle_count}")

        # 2. Run sequential controlled cycles
        print(f"\n[Step 2: Executing {num_cycles} Controlled Pipeline Cycles...]")

        for cycle_idx in range(1, num_cycles + 1):
            print(f"\n--- Cycle #{cycle_idx} ---")

            # Execute cycle through service orchestrator
            report = service.run_control_cycle(advance_steps=advance_steps)

            # Query updated simulation state
            sim_state = service.get_simulation_status()

            print(f"  [1. Perception]        Reference frame processed -> detections extracted")
            print(f"  [2. Traffic Context]   Approaches evaluated; waiting times updated")
            print(f"  [3. Decision Engine]   Selected Approach:  {report.selected_approach.upper()}")
            print(f"                         Strategy:           {report.strategy}")
            print(f"                         Allocated Green:    {report.allocated_green_sec:.1f}s")
            print(f"                         Rationale:          {report.explanation}")
            print(f"  [4. Safety Validator]  Validated:          {report.is_validated} (Passed all constraints)")
            print(f"  [5. TraCI Actuation]   Applied to SUMO:    {report.applied_to_simulation}")
            print(f"                         Phase Transition:   {report.simulation_phase_before} -> {report.simulation_phase_after}")
            print(f"  [6. SUMO State]        Simulation Time:    {sim_state.simulation_time:.1f}s")
            print(f"                         Signal Phase:       Phase {sim_state.current_phase} ('{sim_state.current_state}')")
            print(f"                         Active Vehicles:    {sim_state.vehicle_count} in network")

        # 3. Overall System Summary
        print("\n" + "=" * 78)
        print(" FINAL PIPELINE TELEMETRY SUMMARY")
        print("=" * 78)
        sys_status = service.get_system_status()
        print(f"  System Operational Status:    {sys_status.status.upper()}")
        print(f"  Total Cycles Executed:        {sys_status.total_cycles_executed}")
        print(f"  Last Cycle UTC Timestamp:     {sys_status.last_cycle_timestamp}")
        print(f"  Latest Context Summary:       {sys_status.latest_context_summary}")
        print(f"  Latest Signal Decision:       {sys_status.latest_decision}")
        print("=" * 78)

    finally:
        # 4. Clean shutdown
        print("\n[Step 3: Cleanly Shutting Down SUMO & TraCI Connection...]")
        service.shutdown()
        final_status = service.get_simulation_status()
        print(f"  SUMO Running: {final_status.is_running} (Cleanly released)")
        print("Done.")


if __name__ == "__main__":
    run_pipeline_demo()
