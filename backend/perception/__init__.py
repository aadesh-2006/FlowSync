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
from backend.perception.plate_detector import (
    PlateDetectorInterface,
    VehiclePlateAssociator,
)
from backend.perception.plate_ocr import (
    INDIAN_BH_PLATE_REGEX,
    INDIAN_STANDARD_PLATE_REGEX,
    IndianPlateNormalizer,
    PlateOCRInterface,
    RuleBasedPlateOCR,
)
from backend.perception.plate_reader import (
    ModularPlateReader,
    PlateReaderInterface,
    StubPlateReader,
)
from backend.perception.sampler import FrameSampler
from backend.perception.temporal_plate_tracker import TemporalPlateTracker

__all__ = [
    "YOLOVehicleDetector",
    "FrameSampler",
    "PlateReaderInterface",
    "StubPlateReader",
    "ModularPlateReader",
    "PlateDetectorInterface",
    "VehiclePlateAssociator",
    "PlateOCRInterface",
    "RuleBasedPlateOCR",
    "IndianPlateNormalizer",
    "TemporalPlateTracker",
    "INDIAN_STANDARD_PLATE_REGEX",
    "INDIAN_BH_PLATE_REGEX",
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
