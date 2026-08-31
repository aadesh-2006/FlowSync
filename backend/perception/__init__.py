"""Perception package for FlowSync.

Contains YOLO vehicle detection, frame sampling, vehicle tracking,
license plate decoupling interfaces, and emergency vehicle/light perception.
"""

from backend.perception.adapter import (
    build_intersection_context,
    observation_to_approach_context,
)
from backend.perception.detector import (
    DEFAULT_VEHICLE_CLASSES,
    YOLOVehicleDetector,
)
from backend.perception.emergency import (
    EMERGENCY_CAPABLE_TYPES,
    EmergencyLightDetector,
    EmergencyPerceptionModule,
    EmergencyTemporalFilter,
    EmergencyVehicleClassifier,
)
from backend.perception.pipeline import TrafficPerceptionPipeline
from backend.perception.plate_reader import PlateReaderInterface, StubPlateReader
from backend.perception.sampler import FrameSampler

__all__ = [
    "YOLOVehicleDetector",
    "FrameSampler",
    "PlateReaderInterface",
    "StubPlateReader",
    "TrafficPerceptionPipeline",
    "DEFAULT_VEHICLE_CLASSES",
    "EMERGENCY_CAPABLE_TYPES",
    "EmergencyVehicleClassifier",
    "EmergencyLightDetector",
    "EmergencyTemporalFilter",
    "EmergencyPerceptionModule",
    "observation_to_approach_context",
    "build_intersection_context",
]
