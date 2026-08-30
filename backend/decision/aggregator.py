"""Rolling-window traffic context aggregation and smoothing.

Prevents rapid oscillations and erratic signal adjustments by smoothing instantaneous
YOLO frame counts over a configurable temporal window (moving average).
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict
from pydantic import BaseModel, Field

from backend.models.decision import (
    ApproachId,
    ApproachTrafficContext,
    IntersectionTrafficContext,
    VehicleCounts,
)


class SmootherConfig(BaseModel):
    """Configuration for temporal context smoothing."""

    window_size: int = Field(default=5, ge=1, description="Number of recent observations to smooth across")


class TrafficContextSmoother:
    """Maintains a rolling window of recent counts per approach to prevent frame-spike jitters."""

    def __init__(self, config: SmootherConfig | None = None) -> None:
        self.config = config or SmootherConfig()
        self._history: Dict[ApproachId, Deque[VehicleCounts]] = {
            "north": deque(maxlen=self.config.window_size),
            "south": deque(maxlen=self.config.window_size),
            "east": deque(maxlen=self.config.window_size),
            "west": deque(maxlen=self.config.window_size),
        }

    def reset(self) -> None:
        """Clear all historical observation buffers."""
        for q in self._history.values():
            q.clear()

    def smooth(self, context: IntersectionTrafficContext) -> IntersectionTrafficContext:
        """Ingest a new raw context observation and return a temporally smoothed context.

        Args:
            context: Raw instantaneous intersection context.

        Returns:
            New IntersectionTrafficContext with smoothed vehicle counts.
        """
        smoothed_approaches: Dict[ApproachId, ApproachTrafficContext] = {}

        for approach_id, app_ctx in context.approaches.items():
            if approach_id not in self._history:
                self._history[approach_id] = deque(maxlen=self.config.window_size)

            # Record raw counts
            self._history[approach_id].append(app_ctx.counts)
            history_list = list(self._history[approach_id])

            # Calculate rolling mean across categories
            smoothed_car = int(round(sum(c.car for c in history_list) / len(history_list)))
            smoothed_motorcycle = int(round(sum(c.motorcycle for c in history_list) / len(history_list)))
            smoothed_bus = int(round(sum(c.bus for c in history_list) / len(history_list)))
            smoothed_truck = int(round(sum(c.truck for c in history_list) / len(history_list)))

            smoothed_counts = VehicleCounts(
                car=smoothed_car,
                motorcycle=smoothed_motorcycle,
                bus=smoothed_bus,
                truck=smoothed_truck,
            )

            # Clone context with smoothed counts and preserve current waiting time / emergency status
            smoothed_approaches[approach_id] = ApproachTrafficContext(
                approach_id=approach_id,
                counts=smoothed_counts,
                waiting_time_sec=app_ctx.waiting_time_sec,
                has_emergency=app_ctx.has_emergency,
                confidence=app_ctx.confidence,
                is_degraded=app_ctx.is_degraded,
            )

        return IntersectionTrafficContext(
            timestamp=context.timestamp,
            approaches=smoothed_approaches,
            is_degraded=context.is_degraded,
        )
