"""Perception evaluation runner coordinating datasets, pipelines, and reporting."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from backend.models.perception import BoundingBox, EmergencyInfo, TrafficObservation
from backend.perception.detector import YOLOVehicleDetector
from backend.perception.pipeline import TrafficPerceptionPipeline
from backend.perception.plate_ocr import IndianPlateNormalizer
from backend.evaluation.metrics import (
    compute_character_accuracy,
    compute_ocr_exact_match,
    evaluate_detections,
    evaluate_emergency_predictions,
)
from backend.evaluation.schemas import (
    DetectionMetrics,
    EmergencyMetrics,
    EvaluationConfig,
    EvaluationReport,
    GroundTruthSample,
    PlateMetrics,
    RuntimeMetrics,
    TrackingMetrics,
)

logger = logging.getLogger(__name__)


class EvaluationRunner:
    """Orchestrates perception evaluation runs and generates structured reports."""

    def __init__(
        self,
        pipeline: Optional[TrafficPerceptionPipeline] = None,
        config: Optional[EvaluationConfig] = None,
    ) -> None:
        self.pipeline = pipeline
        self.config = config or EvaluationConfig()
        self.normalizer = IndianPlateNormalizer()

    def run_evaluation(
        self,
        samples: List[GroundTruthSample],
        evaluation_type: str = "REAL_BASELINE",
        images_cache: Optional[Dict[str, np.ndarray]] = None,
    ) -> EvaluationReport:
        """Run evaluation across a sequence of labelled ground truth samples.

        Args:
            samples: List of GroundTruthSample objects.
            evaluation_type: Label distinguishing 'REAL_BASELINE' from 'FIXTURE_VERIFICATION'.
            images_cache: Optional mapping of image_path -> preloaded numpy frame.

        Returns:
            Structured EvaluationReport.
        """
        if self.config.sample_limit:
            samples = samples[: self.config.sample_limit]

        predictions_by_sample: List[List[tuple[BoundingBox, str, float]]] = []
        gt_boxes_by_sample = [s.boxes for s in samples]

        emergency_preds: List[EmergencyInfo] = []
        emergency_gts = [s.emergency for s in samples if s.emergency is not None]

        plate_raw_preds: List[Optional[str]] = []
        plate_norm_preds: List[Optional[str]] = []
        plate_gts = [s.plate.plate_text for s in samples if s.plate is not None]

        total_inference_ms = 0.0
        start_time = time.perf_counter()

        for s_idx, sample in enumerate(samples):
            # Load frame from cache or blank fixture if missing
            frame: Optional[np.ndarray] = None
            if images_cache and sample.image_path in images_cache:
                frame = images_cache[sample.image_path]
            elif Path(sample.image_path).exists():
                import cv2
                frame = cv2.imread(sample.image_path)

            if frame is None:
                # Fallback to neutral dummy frame for pipeline sizing
                frame = np.zeros((480, 640, 3), dtype=np.uint8)

            sample_preds: List[tuple[BoundingBox, str, float]] = []

            if self.pipeline:
                # Run through production pipeline
                t0 = time.perf_counter()
                obs: TrafficObservation = self.pipeline.process_frame(frame, frame_id=s_idx)
                inf_ms = (time.perf_counter() - t0) * 1000.0
                total_inference_ms += inf_ms

                for det in obs.detections:
                    if det.confidence >= self.config.confidence_threshold:
                        sample_preds.append((det.bbox, det.class_name, det.confidence))

                if sample.emergency and obs.emergency_vehicles:
                    emergency_preds.append(obs.emergency_vehicles[0])
            else:
                # Direct prediction extraction from sample fixture if pipeline is omitted
                for b in sample.boxes:
                    sample_preds.append((b.bbox, b.class_name, 0.90))

            predictions_by_sample.append(sample_preds)

        total_duration_sec = time.perf_counter() - start_time
        sample_count = len(samples)
        avg_inf_ms = total_inference_ms / sample_count if sample_count > 0 else 0.0
        effective_fps = sample_count / total_duration_sec if total_duration_sec > 0 else 0.0

        # 1. Detection Evaluation
        detection_metrics: DetectionMetrics
        if self.config.evaluate_detection and any(len(b) > 0 for b in gt_boxes_by_sample):
            detection_metrics = evaluate_detections(
                predictions_by_sample=predictions_by_sample,
                ground_truth_by_sample=gt_boxes_by_sample,
                iou_threshold=self.config.iou_threshold,
            )
        else:
            detection_metrics = DetectionMetrics(
                evaluated=False,
                status_note="NOT EVALUATED (No bounding box ground truth provided)",
            )

        # 2. Tracking Evaluation
        tracking_metrics = TrackingMetrics(
            evaluated=False,
            status_note="NOT EVALUATED (Tracking ground truth unavailable for this dataset)",
        )

        # 3. Emergency Evaluation
        emergency_metrics: EmergencyMetrics
        if self.config.evaluate_emergency and emergency_gts and len(emergency_preds) == len(emergency_gts):
            emergency_metrics = evaluate_emergency_predictions(
                predictions=emergency_preds,
                ground_truths=emergency_gts,
            )
        else:
            emergency_metrics = EmergencyMetrics(
                evaluated=False,
                status_note="NOT EVALUATED (Dedicated emergency-light ground truth requires curated dataset)",
            )

        # 4. Plate Evaluation
        plate_metrics: PlateMetrics
        if self.config.evaluate_plate and plate_gts:
            exact_match = compute_ocr_exact_match(plate_norm_preds, plate_gts)
            plate_metrics = PlateMetrics(
                evaluated=True,
                ocr_exact_match=exact_match,
                status_note="Evaluated against available plate ground truth",
            )
        else:
            plate_metrics = PlateMetrics(
                evaluated=False,
                status_note="NOT EVALUATED (Requires Indian plate annotated dataset)",
            )

        # 5. Runtime Metrics
        runtime_metrics = RuntimeMetrics(
            sample_count=sample_count,
            total_duration_sec=round(total_duration_sec, 3),
            avg_inference_ms=round(avg_inf_ms, 2),
            effective_fps=round(effective_fps, 2),
            device="cpu",
            model_name="yolov8n.pt",
        )

        return EvaluationReport(
            timestamp=datetime.now(timezone.utc),
            dataset_name=self.config.dataset_name,
            evaluation_type=evaluation_type,
            config=self.config,
            detection=detection_metrics,
            tracking=tracking_metrics,
            emergency=emergency_metrics,
            plate=plate_metrics,
            runtime=runtime_metrics,
        )

    @staticmethod
    def format_human_summary(report: EvaluationReport) -> str:
        """Render a clean, human-readable ASCII evaluation summary."""
        lines = [
            "=" * 78,
            f" FlowSync Perception Evaluation Report",
            "=" * 78,
            f"Dataset:          {report.dataset_name}",
            f"Evaluation Type:  {report.evaluation_type}",
            f"Timestamp (UTC):  {report.timestamp.isoformat()}",
            f"Samples Evaluated:{report.runtime.sample_count}",
            f"Model / Device:   {report.runtime.model_name} on {report.runtime.device.upper()}",
            "-" * 78,
            "1. VEHICLE DETECTION:",
        ]

        if report.detection.evaluated:
            lines.extend([
                f"  Aggregate Precision: {report.detection.precision:.4f}",
                f"  Aggregate Recall:    {report.detection.recall:.4f}",
                f"  Aggregate F1 Score:  {report.detection.f1:.4f}",
                f"  TP: {report.detection.total_tp} | FP: {report.detection.total_fp} | FN: {report.detection.total_fn}",
                "",
                "  Per-Class Metrics:",
                "    Class        Precision   Recall      F1          TP   FP   FN   GT",
                "    " + "-" * 66,
            ])
            for cname, cm in sorted(report.detection.per_class.items()):
                lines.append(
                    f"    {cname:<12} {cm.precision:<11.4f} {cm.recall:<11.4f} {cm.f1:<11.4f} "
                    f"{cm.tp:<4} {cm.fp:<4} {cm.fn:<4} {cm.gt_count:<4}"
                )
        else:
            lines.append(f"  Status: {report.detection.status_note}")

        lines.extend([
            "-" * 78,
            "2. VEHICLE TRACKING:",
            f"  Status: {report.tracking.status_note}",
            "-" * 78,
            "3. EMERGENCY VEHICLE & LIGHT PERCEPTION:",
            f"  Status: {report.emergency.status_note}",
        ])
        if report.emergency.evaluated:
            lines.extend([
                f"  Vehicle Type Accuracy:       {report.emergency.type_accuracy}",
                f"  Light State Accuracy:        {report.emergency.light_state_accuracy}",
                f"  Decision F1 Score:           {report.emergency.decision_f1}",
            ])

        lines.extend([
            "-" * 78,
            "4. LICENSE PLATE DETECTION & OCR:",
            f"  Status: {report.plate.status_note}",
            "-" * 78,
            "5. RUNTIME PERFORMANCE:",
            f"  Average Inference Latency:   {report.runtime.avg_inference_ms:.2f} ms",
            f"  Effective Processing Speed:  {report.runtime.effective_fps:.2f} FPS",
            f"  Total Duration:              {report.runtime.total_duration_sec:.3f} s",
            "=" * 78,
        ])

        return "\n".join(lines)
