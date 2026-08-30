"""Perception package.

Contains vehicle detection, tracking, and traffic density extraction modules
(YOLO detection and tracking pipeline, frame sampling, and plate reader interface).
"""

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
]
