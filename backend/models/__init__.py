"""Data and contract models for FlowSync."""

from backend.models.api import (
    CycleExecutionReport,
    RunCycleRequest,
    RunCycleResponse,
    SimulationStatusResponse,
    StartSimulationRequest,
    SystemStatusResponse,
)
from backend.models.decision import (
    ApproachId,
    ApproachTrafficContext,
    IntersectionTrafficContext,
    SignalDecision,
    VALID_APPROACHES,
    ValidationResult,
    VehicleCounts,
)
from backend.models.health import HealthResponse
from backend.models.loop import (
    LoopConfig,
    LoopStatusResponse,
    RunStepsRequest,
    StartLoopRequest,
    StepResult,
)
from backend.models.perception import (
    BoundingBox,
    DetectedVehicle,
    EmergencyInfo,
    EmergencyLightState,
    EmergencyVehicleType,
    PerceptionQualityMetrics,
    PlateDetection,
    PlateInfo,
    PlateOCRResult,
    PlateRecognitionStatus,
    TrafficObservation,
)

__all__ = [
    "HealthResponse",
    "BoundingBox",
    "PlateInfo",
    "PlateDetection",
    "PlateOCRResult",
    "PlateRecognitionStatus",
    "DetectedVehicle",
    "EmergencyInfo",
    "EmergencyVehicleType",
    "EmergencyLightState",
    "PerceptionQualityMetrics",
    "TrafficObservation",
    "ApproachId",
    "VALID_APPROACHES",
    "VehicleCounts",
    "ApproachTrafficContext",
    "IntersectionTrafficContext",
    "ValidationResult",
    "SignalDecision",
    "SystemStatusResponse",
    "SimulationStatusResponse",
    "StartSimulationRequest",
    "RunCycleRequest",
    "CycleExecutionReport",
    "RunCycleResponse",
    "LoopConfig",
    "StepResult",
    "LoopStatusResponse",
    "StartLoopRequest",
    "RunStepsRequest",
]
