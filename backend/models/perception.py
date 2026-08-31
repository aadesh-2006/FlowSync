"""Domain contracts and Pydantic schemas for the perception layer."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

EmergencyVehicleType = Literal["ambulance", "police", "fire_engine", "emergency_response", "none"]
EmergencyLightState = Literal["ON", "OFF", "UNKNOWN"]


class BoundingBox(BaseModel):
    """Bounding box coordinates in pixels [x1, y1, x2, y2]."""

    x1: float = Field(description="Top-left X coordinate")
    y1: float = Field(description="Top-left Y coordinate")
    x2: float = Field(description="Bottom-right X coordinate")
    y2: float = Field(description="Bottom-right Y coordinate")

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height


PlateRecognitionStatus = Literal["CONFIRMED", "UNCERTAIN", "UNKNOWN"]


class PlateDetection(BaseModel):
    """Spatial bounding box and detection score of an identified number plate."""

    bbox: BoundingBox = Field(description="Bounding box coordinates of the plate")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Plate detector confidence")
    frame_id: int = Field(default=0, description="Frame index where plate was located")


class PlateOCRResult(BaseModel):
    """Textual OCR recognition details for a cropped plate."""

    raw_text: Optional[str] = Field(default=None, description="Raw OCR output prior to normalization")
    normalized_text: Optional[str] = Field(default=None, description="Cleaned, standardized alphanumeric registration")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Recognition confidence score")
    status: PlateRecognitionStatus = Field(default="UNKNOWN", description="Validation status: 'CONFIRMED', 'UNCERTAIN', 'UNKNOWN'")
    explanation: str = Field(default="", description="Diagnostic details regarding the OCR extraction")


class PlateInfo(BaseModel):
    """Unified vehicle-plate association contract.

    Tracking ID remains the primary short-term identity.
    Number plate serves as an auxiliary identity signal.
    Plate detection failure NEVER invalidates or removes a vehicle from traffic counts.
    """

    raw_text: Optional[str] = Field(default=None, description="Raw OCR string")
    normalized_text: Optional[str] = Field(default=None, description="Cleaned Indian registration format")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Combined detection/OCR confidence score")
    status: str = Field(
        default="UNKNOWN",
        description="Recognition state: 'CONFIRMED', 'UNCERTAIN', 'UNKNOWN', or 'unsupported_in_milestone_3'",
    )
    bbox: Optional[BoundingBox] = Field(default=None, description="Plate bounding box within vehicle")
    observation_count: int = Field(default=0, description="Consecutive frames plate was consistently identified")
    is_confirmed: bool = Field(default=False, description="True ONLY IF status == 'CONFIRMED'")

    @property
    def plate_text(self) -> Optional[str]:
        """Backwards compatibility alias returning recognized registration."""
        return self.normalized_text or self.raw_text


class EmergencyInfo(BaseModel):
    """Emergency vehicle and emergency beacon light status.

    Core Rule:
    Vehicle type ALONE does NOT grant emergency priority.
    Emergency priority is active ONLY when:
        is_emergency_capable == True AND light_state == 'ON'
    with sufficient confidence and temporal confirmation.

    If light_state is 'OFF' or 'UNKNOWN', is_emergency_active MUST be False.
    """

    vehicle_type: EmergencyVehicleType = Field(
        default="none",
        description="Classified emergency category: 'ambulance', 'police', 'fire_engine', 'emergency_response', 'none'",
    )
    is_emergency_capable: bool = Field(
        default=False,
        description="True if vehicle belongs to an emergency response category",
    )
    light_state: EmergencyLightState = Field(
        default="UNKNOWN",
        description="Emergency light / strobe state: 'ON', 'OFF', or 'UNKNOWN'",
    )
    vehicle_confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Confidence of vehicle emergency-type classification",
    )
    light_confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Confidence score of the emergency light detection",
    )
    is_emergency_active: bool = Field(
        default=False,
        description="True ONLY if emergency-capable AND light_state == 'ON' with confirmed confidence",
    )
    status_reason: str = Field(
        default="",
        description="Diagnostic explanation of the emergency classification",
    )


class DetectedVehicle(BaseModel):
    """Individual vehicle detection in a frame."""

    class_name: str = Field(description="Vehicle category: 'car', 'motorcycle', 'bus', 'truck'")
    confidence: float = Field(description="Detection confidence score between 0.0 and 1.0")
    bbox: BoundingBox = Field(description="Pixel bounding box coordinates")
    track_id: Optional[int] = Field(
        default=None,
        description="Persistent vehicle identity across frames from tracker (e.g. ByteTrack)",
    )
    plate: Optional[PlateInfo] = Field(
        default=None,
        description="Associated license plate information, if available.",
    )
    emergency: Optional[EmergencyInfo] = Field(
        default=None,
        description="Associated emergency status and light state.",
    )


class PerceptionQualityMetrics(BaseModel):
    """Quality and telemetry metrics from perception processing."""

    mean_confidence: float = Field(default=0.0, description="Average confidence of detected vehicles")
    min_confidence: float = Field(default=0.0, description="Minimum detection confidence")
    max_confidence: float = Field(default=0.0, description="Maximum detection confidence")
    inference_time_ms: float = Field(default=0.0, description="Inference execution duration in milliseconds")
    input_frame_count: int = Field(default=0, description="Total input frames ingested by sampler")
    processed_frame_count: int = Field(default=0, description="Total frames passed through YOLO inference")
    effective_fps: float = Field(default=0.0, description="Measured processing frames per second")


class TrafficObservation(BaseModel):
    """Structured perception observation for a single sampled frame.

    Serves as the clean data contract passed to downstream components
    (Traffic Context / Decision Engine). Raw YOLO objects are never exposed.
    """

    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timestamp of observation in UTC",
    )
    frame_id: int = Field(description="Identifier or sequence index of the sampled frame")
    vehicle_counts: Dict[str, int] = Field(
        default_factory=lambda: {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0},
        description="Vehicle count breakdown by standard categories. Always non-negative.",
    )
    total_vehicles: int = Field(default=0, description="Total active vehicles in the current frame")
    unique_tracked_count: int = Field(
        default=0,
        description="Cumulative count of distinct tracked vehicle IDs observed over the stream",
    )
    detections: List[DetectedVehicle] = Field(
        default_factory=list,
        description="List of detected vehicle instances",
    )
    quality_metrics: PerceptionQualityMetrics = Field(
        default_factory=PerceptionQualityMetrics,
        description="Data quality, confidence statistics, and timing",
    )
    status: str = Field(
        default="normal",
        description="Perception health status ('normal', 'degraded', 'empty')",
    )
    has_emergency: bool = Field(
        default=False,
        description="True if at least one active emergency vehicle (capable + light ON) is present",
    )
    emergency_vehicles: List[EmergencyInfo] = Field(
        default_factory=list,
        description="List of detected emergency-capable vehicle statuses",
    )
