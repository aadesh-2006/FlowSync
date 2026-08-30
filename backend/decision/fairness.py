"""Fairness and starvation prevention mechanisms.

Ensures that lower-density approaches are not indefinitely starved by continuously
high-density roads, enforcing a configurable 240-second maximum service interval constraint.
"""

from __future__ import annotations

from typing import Dict, Tuple
from pydantic import BaseModel, Field

from backend.models.decision import ApproachId, ApproachTrafficContext


class FairnessConfig(BaseModel):
    """Configuration parameters for fairness and starvation prevention.

    Note: The 240-second service interval is an initial prototype parameter
    for the simulation and does not represent an official municipal regulation.
    """

    max_service_interval_sec: float = Field(
        default=240.0,
        gt=0.0,
        description="Maximum seconds an approach can wait before guaranteed service",
    )
    waiting_penalty_factor: float = Field(
        default=0.25,
        ge=0.0,
        description="Score boost added per second of waiting time",
    )
    critical_starvation_boost: float = Field(
        default=500.0,
        gt=0.0,
        description="Massive priority bonus applied if waiting time exceeds max service interval",
    )


def compute_effective_priority(
    base_score: float,
    waiting_time_sec: float,
    has_emergency: bool = False,
    config: FairnessConfig | None = None,
) -> Tuple[float, bool]:
    """Calculate effective priority combining base vehicle density, waiting time, and emergency status.

    Args:
        base_score: Raw weighted vehicle density score.
        waiting_time_sec: Seconds since this approach was last served green.
        has_emergency: Whether an active emergency vehicle is present.
        config: Fairness configuration.

    Returns:
        Tuple of (effective_priority_score, starvation_boost_applied).
    """
    cfg = config or FairnessConfig()
    starvation_applied = False

    # Base formula: Base Traffic Score + (Waiting Time * Penalty Factor)
    effective_score = base_score + (waiting_time_sec * cfg.waiting_penalty_factor)

    # Enforce 240-second service constraint: guarantee preemption if starved
    if waiting_time_sec >= cfg.max_service_interval_sec:
        effective_score += cfg.critical_starvation_boost
        starvation_applied = True

    # Emergency vehicles override standard priority
    if has_emergency:
        effective_score += 10000.0

    return round(effective_score, 4), starvation_applied


def compute_all_effective_priorities(
    base_scores: Dict[ApproachId, float],
    approaches: Dict[ApproachId, ApproachTrafficContext],
    config: FairnessConfig | None = None,
) -> Tuple[Dict[ApproachId, float], Dict[ApproachId, bool]]:
    """Compute effective priorities and starvation flags for all approaches."""
    cfg = config or FairnessConfig()
    effective_scores: Dict[ApproachId, float] = {}
    starvation_flags: Dict[ApproachId, bool] = {}

    for app_id, base_score in base_scores.items():
        ctx = approaches[app_id]
        score, starved = compute_effective_priority(
            base_score=base_score,
            waiting_time_sec=ctx.waiting_time_sec,
            has_emergency=ctx.has_emergency,
            config=cfg,
        )
        effective_scores[app_id] = score
        starvation_flags[app_id] = starved

    return effective_scores, starvation_flags
