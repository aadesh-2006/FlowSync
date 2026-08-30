"""Vehicle weighting and traffic priority scoring logic.

Single source of truth for converting heterogeneous vehicle counts into
weighted traffic priority scores (PCU-inspired prototype weighting).
"""

from __future__ import annotations

from typing import Dict
from pydantic import BaseModel, Field

from backend.models.decision import ApproachId, ApproachTrafficContext, VehicleCounts


class VehicleWeights(BaseModel):
    """Configurable weights representing vehicle road impact / Passenger Car Units (PCU).

    Note: These are initial prototype weights for simulation and can be tuned
    using empirical traffic datasets.
    """

    car: float = Field(default=1.0, ge=0.0, description="Standard passenger vehicle weight")
    motorcycle: float = Field(default=0.5, ge=0.0, description="Two-wheeler / motorbike weight")
    bus: float = Field(default=2.5, ge=0.0, description="Heavy transit bus weight")
    truck: float = Field(default=2.5, ge=0.0, description="Heavy commercial truck weight")


def compute_base_traffic_score(
    counts: VehicleCounts,
    weights: VehicleWeights | None = None,
) -> float:
    """Calculate the weighted traffic priority score for a single approach.

    Formula:
        Score = (N_car * W_car) + (N_bike * W_bike) + (N_bus * W_bus) + (N_truck * W_truck)

    Args:
        counts: VehicleCounts instance with non-negative integer counts.
        weights: Configurable weights (defaults to standard prototype weights).

    Returns:
        Weighted density/priority score as a float (>= 0.0).
    """
    w = weights or VehicleWeights()
    score = (
        (counts.car * w.car)
        + (counts.motorcycle * w.motorcycle)
        + (counts.bus * w.bus)
        + (counts.truck * w.truck)
    )
    return round(score, 4)


compute_traffic_score = compute_base_traffic_score


def compute_all_base_scores(
    approaches: Dict[ApproachId, ApproachTrafficContext],
    weights: VehicleWeights | None = None,
) -> Dict[ApproachId, float]:
    """Compute base traffic density scores for all approaches in an intersection."""
    w = weights or VehicleWeights()
    return {
        approach_id: compute_base_traffic_score(context.counts, w)
        for approach_id, context in approaches.items()
    }
