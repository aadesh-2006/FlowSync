"""FlowSync Dataset & Perception Evaluation Framework."""

from backend.evaluation.metrics import (
    compute_character_accuracy,
    compute_iou,
    compute_ocr_exact_match,
    compute_precision_recall_f1,
    evaluate_detections,
    evaluate_emergency_predictions,
    levenshtein_distance,
)
from backend.evaluation.runner import EvaluationRunner
from backend.evaluation.schemas import (
    ClassMetric,
    DetectionMetrics,
    EmergencyMetrics,
    EvaluationConfig,
    EvaluationReport,
    GroundTruthBox,
    GroundTruthEmergency,
    GroundTruthPlate,
    GroundTruthSample,
    PlateMetrics,
    RuntimeMetrics,
    TrackingMetrics,
)

__all__ = [
    "compute_iou",
    "compute_precision_recall_f1",
    "evaluate_detections",
    "evaluate_emergency_predictions",
    "compute_ocr_exact_match",
    "compute_character_accuracy",
    "levenshtein_distance",
    "EvaluationRunner",
    "GroundTruthBox",
    "GroundTruthEmergency",
    "GroundTruthPlate",
    "GroundTruthSample",
    "ClassMetric",
    "DetectionMetrics",
    "TrackingMetrics",
    "EmergencyMetrics",
    "PlateMetrics",
    "RuntimeMetrics",
    "EvaluationConfig",
    "EvaluationReport",
]
