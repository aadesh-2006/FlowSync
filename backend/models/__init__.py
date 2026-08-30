"""Data and contract models for FlowSync."""

from backend.models.health import HealthResponse
from backend.models.perception import (
    BoundingBox,
    DetectedVehicle,
    PerceptionQualityMetrics,
    PlateInfo,
    TrafficObservation,
)

__all__ = [
    "HealthResponse",
    "BoundingBox",
    "PlateInfo",
    "DetectedVehicle",
    "PerceptionQualityMetrics",
    "TrafficObservation",
]
