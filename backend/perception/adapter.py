"""Adapter converting Perception TrafficObservations into IntersectionTrafficContext."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, Optional

from backend.models.decision import (
    ApproachId,
    ApproachTrafficContext,
    IntersectionTrafficContext,
    VALID_APPROACHES,
    VehicleCounts,
)
from backend.models.perception import TrafficObservation


def observation_to_approach_context(
    obs: TrafficObservation,
    approach_id: ApproachId,
    waiting_time_sec: float = 0.0,
    has_emergency: bool = False,
) -> ApproachTrafficContext:
    """Convert a single perception TrafficObservation into an ApproachTrafficContext.

    Args:
        obs: Observation produced by TrafficPerceptionPipeline.
        approach_id: Target approach arm ('north', 'south', 'east', 'west').
        waiting_time_sec: Elapsed seconds since this approach was last served.
        has_emergency: Emergency vehicle flag.

    Returns:
        ApproachTrafficContext contract.
    """
    counts = VehicleCounts(
        car=obs.vehicle_counts.get("car", 0),
        motorcycle=obs.vehicle_counts.get("motorcycle", 0),
        bus=obs.vehicle_counts.get("bus", 0),
        truck=obs.vehicle_counts.get("truck", 0),
    )

    is_degraded = (obs.status == "degraded") or (
        obs.total_vehicles > 0 and obs.quality_metrics.mean_confidence < 0.2
    )

    return ApproachTrafficContext(
        approach_id=approach_id,
        counts=counts,
        waiting_time_sec=max(0.0, float(waiting_time_sec)),
        has_emergency=has_emergency,
        confidence=obs.quality_metrics.mean_confidence if obs.total_vehicles > 0 else 1.0,
        is_degraded=is_degraded,
    )


def build_intersection_context(
    observations_by_approach: Dict[ApproachId, TrafficObservation],
    waiting_times: Optional[Dict[ApproachId, float]] = None,
    emergencies: Optional[Dict[ApproachId, bool]] = None,
) -> IntersectionTrafficContext:
    """Assemble a unified IntersectionTrafficContext from approach observations.

    Args:
        observations_by_approach: Map of approach ID to its respective TrafficObservation.
        waiting_times: Map of approach ID to accumulated waiting time.
        emergencies: Map of approach ID to active emergency vehicle flags.

    Returns:
        Unified IntersectionTrafficContext.
    """
    waits = waiting_times or {}
    emgs = emergencies or {}
    approaches: Dict[ApproachId, ApproachTrafficContext] = {}

    any_degraded = False

    for app_id in VALID_APPROACHES:
        if app_id in observations_by_approach:
            obs = observations_by_approach[app_id]
            is_emergency = emgs.get(app_id) if (app_id in emgs) else obs.has_emergency
            app_ctx = observation_to_approach_context(
                obs=obs,
                approach_id=app_id,
                waiting_time_sec=waits.get(app_id, 0.0),
                has_emergency=is_emergency,
            )
        else:
            # Fallback zero-count observation if approach feed is missing
            app_ctx = ApproachTrafficContext(
                approach_id=app_id,
                counts=VehicleCounts(),
                waiting_time_sec=waits.get(app_id, 0.0),
                has_emergency=emgs.get(app_id, False),
                confidence=1.0,
                is_degraded=False,
            )

        if app_ctx.is_degraded:
            any_degraded = True

        approaches[app_id] = app_ctx

    return IntersectionTrafficContext(
        timestamp=datetime.now(timezone.utc),
        approaches=approaches,
        is_degraded=any_degraded,
    )
