"""Perception package.

Contains vehicle detection, tracking, frame sampling, plate reader interface,
and context mapping adapter.
"""

from backend.perception.adapter import (
    build_intersection_context,
    observation_to_approach_context,
)
from backend.perception.detector import DEFAULT_VEHICLE_CLASSES, YOLOVehicleDetector
from backend.perception.pipeline import TrafficPerceptionPipeline
from backend.perception.plate_reader import PlateReaderInterface, StubPlateReader
from backend.perception.sampler import FrameSampler

__all__ = [
    "DEFAULT_VEHICLE_CLASSES",
    "YOLOVehicleDetector",
    "FrameSampler",
    "PlateReaderInterface",
    "StubPlateReader",
    "TrafficPerceptionPipeline",
    "observation_to_approach_context",
    "build_intersection_context",
]
