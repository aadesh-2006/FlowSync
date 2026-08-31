"""Translates abstract SignalDecision objects into safe SUMO phase actuations.

Decouples the Decision Engine (which determines WHAT timing to allocate) from
the Simulation Layer (which handles HOW the signal is safely commanded in SUMO,
including yellow clearance intervals).
"""

from __future__ import annotations

import logging
from typing import Any, Dict
from backend.models.decision import ApproachId, SignalDecision
from backend.simulation.client import SUMOSimulator

logger = logging.getLogger(__name__)

# Mapping from approach to primary SUMO green phase index for intersection 'C'
# Phase 0: North-South Green  (GGGggrrrrrGGGggrrrrr)
# Phase 1: North-South Yellow (yyyyyrrrrryyyyyrrrrr)
# Phase 2: East-West Green    (rrrrrGGGggrrrrrGGGgg)
# Phase 3: East-West Yellow   (rrrrryyyyyrrrrryyyyy)
APPROACH_TO_GREEN_PHASE: Dict[ApproachId, int] = {
    "north": 0,
    "south": 0,
    "east": 2,
    "west": 2,
}

YELLOW_CLEARANCE_PHASE: Dict[int, int] = {
    0: 1,  # After Phase 0 (NS Green), use Phase 1 (NS Yellow)
    2: 3,  # After Phase 2 (EW Green), use Phase 3 (EW Yellow)
}


class SignalActuator:
    """Safe signal actuator for Eclipse SUMO traffic lights."""

    def __init__(self, yellow_duration_steps: int = 3) -> None:
        """Initialize the actuator.

        Args:
            yellow_duration_steps: Simulation steps (seconds) to hold yellow clearance during phase switches.
        """
        self.yellow_duration_steps = max(1, int(yellow_duration_steps))

    def apply_decision(
        self,
        decision: SignalDecision,
        sim: SUMOSimulator,
        tls_id: str = "C",
    ) -> Dict[str, Any]:
        """Apply a validated SignalDecision to the SUMO traffic light safely.

        If switching between conflicting corridors (e.g. NS Green -> EW Green),
        the actuator commands intermediate yellow clearance steps to allow
        approaching vehicles to clear or safely stop before activating the new green.

        Args:
            decision: Validated SignalDecision contract.
            sim: Active SUMOSimulator instance.
            tls_id: Traffic light ID to command (default 'C').

        Returns:
            Dictionary containing actuation details (phase before, phase after, clearance applied).
        """
        if not sim.is_running:
            raise RuntimeError("Cannot actuate traffic light: SUMO simulation is not running.")

        target_green_phase = APPROACH_TO_GREEN_PHASE.get(decision.selected_approach, 0)
        allocated_green = decision.green_allocations.get(decision.selected_approach, 30.0)

        phase_before = sim.get_traffic_light_phase(tls_id)
        yellow_applied = False

        if phase_before == target_green_phase:
            # Already in desired green phase: maintain/extend phase duration
            sim.set_phase_duration(tls_id, allocated_green)
            logger.info(
                "Approach '%s' already active (Phase %d). Duration maintained for %.1fs.",
                decision.selected_approach,
                target_green_phase,
                allocated_green,
            )
        else:
            # Need to transition between corridors
            # Check if current phase is a green phase requiring yellow clearance
            if phase_before in YELLOW_CLEARANCE_PHASE:
                yellow_phase = YELLOW_CLEARANCE_PHASE[phase_before]
                logger.info(
                    "Switching phase from %d to %d: activating yellow clearance (Phase %d) for %d steps.",
                    phase_before,
                    target_green_phase,
                    yellow_phase,
                    self.yellow_duration_steps,
                )
                sim.set_traffic_light_phase(tls_id, yellow_phase)
                yellow_applied = True

                # Advance simulation by yellow clearance interval
                for _ in range(self.yellow_duration_steps):
                    sim.step()

            # Now switch to the target green phase
            sim.set_traffic_light_phase(tls_id, target_green_phase)
            sim.set_phase_duration(tls_id, allocated_green)
            logger.info(
                "Target green phase %d activated for approach '%s' (duration=%.1fs).",
                target_green_phase,
                decision.selected_approach,
                allocated_green,
            )

        phase_after = sim.get_traffic_light_phase(tls_id)

        return {
            "tls_id": tls_id,
            "phase_before": phase_before,
            "phase_after": phase_after,
            "target_green_phase": target_green_phase,
            "allocated_green_sec": allocated_green,
            "yellow_clearance_applied": yellow_applied,
        }
