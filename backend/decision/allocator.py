"""Green-time allocation logic for traffic signal control.

Converts effective priority scores into bounded green time durations respecting
minimum green, maximum green, and the 240-second maximum service interval.
"""

from __future__ import annotations

from typing import Dict
from pydantic import BaseModel, Field

from backend.models.decision import ApproachId


class AllocatorConfig(BaseModel):
    """Configurable boundaries for signal timing allocation.

    Note: These are initial prototype parameters for simulation demonstration.
    """

    min_green_sec: float = Field(
        default=15.0,
        gt=0.0,
        description="Minimum green duration required for pedestrian and clearance safety",
    )
    max_green_sec: float = Field(
        default=60.0,
        gt=0.0,
        description="Maximum green duration allowed per approach phase to prevent monopolization",
    )
    cycle_budget_sec: float = Field(
        default=240.0,
        gt=0.0,
        description="Maximum total service cycle budget across all 4 approaches (4 * 60s = 240s)",
    )


def allocate_green_times(
    priorities: Dict[ApproachId, float],
    config: AllocatorConfig | None = None,
) -> Dict[ApproachId, float]:
    """Allocate green time to each approach based on relative priority.

    Algorithm:
    1. Identify the highest priority score (P_max).
    2. If all priorities are 0 (empty intersection), assign min_green_sec to all approaches.
    3. Otherwise, allocate the highest-priority approach up to max_green_sec.
    4. Allocate remaining approaches proportionally:
           Duration_i = round( (P_i / P_max) * max_green_sec )
    5. Clamp each duration within [min_green_sec, max_green_sec].

    Args:
        priorities: Dictionary mapping each ApproachId to its effective priority score.
        config: Allocator boundary configuration.

    Returns:
        Dictionary mapping ApproachId to allocated green time in seconds.
    """
    cfg = config or AllocatorConfig()
    max_priority = max(priorities.values()) if priorities else 0.0

    allocations: Dict[ApproachId, float] = {}

    # Case: Empty intersection or zero priority across all arms
    if max_priority <= 0.0:
        return {app_id: cfg.min_green_sec for app_id in priorities.keys()}

    for app_id, score in priorities.items():
        # Proportional calculation relative to highest priority
        ratio = max(0.0, score) / max_priority
        raw_green = ratio * cfg.max_green_sec
        rounded_green = round(raw_green)

        # Clamp strictly within [min_green_sec, max_green_sec]
        clamped_green = max(cfg.min_green_sec, min(cfg.max_green_sec, float(rounded_green)))
        allocations[app_id] = clamped_green

    # Safety check: Ensure total cycle does not exceed cycle budget
    total_allocated = sum(allocations.values())
    if total_allocated > cfg.cycle_budget_sec:
        # Scale down proportionally if necessary, maintaining min_green bounds
        scale = cfg.cycle_budget_sec / total_allocated
        allocations = {
            app_id: max(cfg.min_green_sec, round(t * scale, 1))
            for app_id, t in allocations.items()
        }

    return allocations
