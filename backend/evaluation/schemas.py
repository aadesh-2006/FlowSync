"""Data contracts and schemas for the perception evaluation framework."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from backend.models.perception import BoundingBox


class GroundTruthBox(BaseModel):
    """Ground truth bounding box with annotated vehicle category."""

    bbox: BoundingBox
    class_name: str
    track_id: Optional[int] = None


class GroundTruthEmergency(BaseModel):
    """Ground truth emergency vehicle and beacon annotation."""

    is_emergency_capable: bool = False
    vehicle_type: str = "none"
    light_state: str = "OFF"  # "ON", "OFF", "UNKNOWN"
    is_emergency_active: bool = False


class GroundTruthPlate(BaseModel):
    """Ground truth license plate annotation."""

    bbox: Optional[BoundingBox] = None
    plate_text: Optional[str] = None


class GroundTruthSample(BaseModel):
    """Single labelled ground truth frame / image."""

    sample_id: str
    image_path: str
    boxes: List[GroundTruthBox] = Field(default_factory=list)
    emergency: Optional[GroundTruthEmergency] = None
    plate: Optional[GroundTruthPlate] = None


class ClassMetric(BaseModel):
    """Per-category detection metric."""

    class_name: str
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int
    gt_count: int


class DetectionMetrics(BaseModel):
    """Aggregate and per-class vehicle detection evaluation metrics."""

    evaluated: bool = True
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    total_tp: int = 0
    total_fp: int = 0
    total_fn: int = 0
    per_class: Dict[str, ClassMetric] = Field(default_factory=dict)
    status_note: str = ""


class TrackingMetrics(BaseModel):
    """Tracking evaluation metrics (evaluated only when track ground truth exists)."""

    evaluated: bool = False
    id_switches: Optional[int] = None
    idf1: Optional[float] = None
    status_note: str = "NOT EVALUATED (Tracking ground truth unavailable for this dataset)"


class EmergencyMetrics(BaseModel):
    """Emergency vehicle and light state evaluation metrics."""

    evaluated: bool = False
    type_accuracy: Optional[float] = None
    light_state_accuracy: Optional[float] = None
    decision_precision: Optional[float] = None
    decision_recall: Optional[float] = None
    decision_f1: Optional[float] = None
    status_note: str = "NOT EVALUATED (Dedicated emergency-light ground truth requires curated dataset)"


class PlateMetrics(BaseModel):
    """License plate detection and OCR evaluation metrics."""

    evaluated: bool = False
    detection_f1: Optional[float] = None
    ocr_exact_match: Optional[float] = None
    char_accuracy: Optional[float] = None
    normalization_accuracy: Optional[float] = None
    status_note: str = "NOT EVALUATED (Requires Indian plate annotated dataset)"


class RuntimeMetrics(BaseModel):
    """Execution telemetry and hardware benchmarking."""

    sample_count: int = 0
    total_duration_sec: float = 0.0
    avg_inference_ms: float = 0.0
    effective_fps: float = 0.0
    device: str = "cpu"
    model_name: str = "yolov8n.pt"


class EvaluationConfig(BaseModel):
    """Configuration for an evaluation run."""

    dataset_name: str = "FlowSync-Evaluation-Subset"
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.50
    sample_limit: Optional[int] = None
    evaluate_detection: bool = True
    evaluate_emergency: bool = False
    evaluate_plate: bool = False
    evaluate_tracking: bool = False


class EvaluationReport(BaseModel):
    """Comprehensive machine-readable perception evaluation report."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    dataset_name: str
    evaluation_type: str = "REAL_BASELINE"  # "FIXTURE_VERIFICATION" or "REAL_BASELINE"
    config: EvaluationConfig
    detection: DetectionMetrics
    tracking: TrackingMetrics
    emergency: EmergencyMetrics
    plate: PlateMetrics
    runtime: RuntimeMetrics
