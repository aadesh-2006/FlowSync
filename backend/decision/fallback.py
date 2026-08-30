"""Fallback strategies for degraded perception scenarios."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict
from pydantic import BaseModel, Field

from backend.models.decision import (
    ApproachId,
    IntersectionTrafficContext,
    SignalDecision,
    VALID_APPROACHES,
    ValidationResult,
)


class FallbackConfig(BaseModel):
    """Configuration for safe fixed fallback timing when perception data is degraded."""

    fallback_green_sec: float = Field(
        default=30.0,
        gt=0.0,
        description="Safe conservative green duration per approach during sensor degradation",
    )
    fallback_clearance_sec: float = Field(
        default=3.0,
        gt=0.0,
        description="Clearance interval duration",
    )


def create_safe_fallback_decision(
    context: IntersectionTrafficContext,
    reason: str = "Perception data is marked degraded or unreliable",
    config: FallbackConfig | None = None,
) -> SignalDecision:
    """Generate a safe, conservative fixed-time signal decision when perception is degraded.

    Prevents erratic or aggressive adaptive decisions based on corrupt/low-confidence data.

    Args:
        context: Current intersection context.
        reason: Specific explanation of sensor degradation.
        config: Fallback timing parameters.

    Returns:
        Safe SignalDecision configured with baseline fixed timings.
    """
    cfg = config or FallbackConfig()
    approaches = list(context.approaches.keys()) if context.approaches else VALID_APPROACHES

    # Allocate equal conservative green durations to all approaches
    green_allocations: Dict[ApproachId, float] = {
        app_id: cfg.fallback_green_sec for app_id in approaches
    }
    priority_scores: Dict[ApproachId, float] = {
        app_id: 0.0 for app_id in approaches
    }

    # Select the approach that has waited the longest, or default to the first
    if context.approaches:
        selected_approach = max(
            context.approaches.keys(),
            key=lambda aid: context.approaches[aid].waiting_time_sec,
        )
    else:
        selected_approach = approaches[0]

    return SignalDecision(
        timestamp=datetime.now(timezone.utc),
        selected_approach=selected_approach,
        green_allocations=green_allocations,
        priority_scores=priority_scores,
        is_emergency=False,
        emergency_approach=None,
        clearance_sec=cfg.fallback_clearance_sec,
        strategy="safe_fixed_fallback",
        is_validated=False,
        validation_result=None,
        explanation=f"SAFE FALLBACK ACTIVATED: {reason}. Operating in conservative fixed-cycle mode.",
    )
