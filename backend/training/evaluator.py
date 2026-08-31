"""Model evaluation comparator evaluating Pretrained vs Fine-Tuned YOLO on the same held-out test set."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from pydantic import BaseModel, Field

from backend.models.perception import BoundingBox
from backend.perception.detector import YOLOVehicleDetector
from backend.evaluation.metrics import evaluate_detections
from backend.evaluation.schemas import DetectionMetrics, GroundTruthBox
from backend.training.config import ID_TO_CLASS

logger = logging.getLogger(__name__)


class ModelComparisonRow(BaseModel):
    metric_name: str
    baseline_value: float
    finetuned_value: float
    delta: float


class ModelComparisonReport(BaseModel):
    """Side-by-side comparative evaluation of pretrained vs fine-tuned models."""

    test_samples_count: int
    baseline_model: str
    finetuned_model: str
    baseline_metrics: DetectionMetrics
    finetuned_metrics: DetectionMetrics
    baseline_latency_ms: float
    finetuned_latency_ms: float
    comparison_rows: List[ModelComparisonRow] = Field(default_factory=list)


class ModelComparator:
    """Evaluates two YOLO models on the same held-out test split."""

    @classmethod
    def evaluate_model_on_test_split(
        cls,
        model_path: str,
        test_images: List[Path],
        test_labels: List[Path],
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.50,
    ) -> Tuple[DetectionMetrics, float]:
        """Run inference across test set and return DetectionMetrics and average latency ms."""
        detector = YOLOVehicleDetector(model_name=model_path, confidence_threshold=confidence_threshold)

        all_predictions: List[List[Tuple[BoundingBox, str, float]]] = []
        all_ground_truths: List[List[GroundTruthBox]] = []

        total_latency_ms = 0.0
        sample_count = len(test_images)

        for img_path, lbl_path in zip(test_images, test_labels):
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            h, w = img.shape[:2]

            # Parse ground truth from YOLO format: <cls_id> <xc> <yc> <bw> <bh>
            gts: List[GroundTruthBox] = []
            if lbl_path.exists():
                for line in lbl_path.read_text(encoding="utf-8").strip().splitlines():
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cid = int(parts[0])
                        xc, yc, bw, bh = map(float, parts[1:])
                        cname = ID_TO_CLASS.get(cid, "car")

                        x1 = (xc - (bw / 2.0)) * w
                        y1 = (yc - (bh / 2.0)) * h
                        x2 = (xc + (bw / 2.0)) * w
                        y2 = (yc + (bh / 2.0)) * h

                        gts.append(GroundTruthBox(bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2), class_name=cname))

            # Run detection & measure latency
            t0 = time.perf_counter()
            detections, lat_ms = detector.detect_and_track(img, persist=False)
            total_latency_ms += lat_ms

            preds = [(d.bbox, d.class_name, d.confidence) for d in detections]
            all_predictions.append(preds)
            all_ground_truths.append(gts)

        metrics = evaluate_detections(all_predictions, all_ground_truths, iou_threshold=iou_threshold)
        avg_latency = total_latency_ms / sample_count if sample_count > 0 else 0.0

        return metrics, round(avg_latency, 2)

    @classmethod
    def compare(
        cls,
        baseline_model_path: str,
        finetuned_model_path: str,
        test_images_dir: Path,
        test_labels_dir: Path,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.50,
    ) -> ModelComparisonReport:
        """Run identical evaluation on baseline and fine-tuned model and compute difference."""
        test_images = sorted([f for f in test_images_dir.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")])
        test_labels = [test_labels_dir / f"{f.stem}.txt" for f in test_images]

        base_metrics, base_lat = cls.evaluate_model_on_test_split(
            model_path=baseline_model_path,
            test_images=test_images,
            test_labels=test_labels,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
        )

        fine_metrics, fine_lat = cls.evaluate_model_on_test_split(
            model_path=finetuned_model_path,
            test_images=test_images,
            test_labels=test_labels,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
        )

        rows = [
            ModelComparisonRow(
                metric_name="Precision",
                baseline_value=base_metrics.precision,
                finetuned_value=fine_metrics.precision,
                delta=round(fine_metrics.precision - base_metrics.precision, 4),
            ),
            ModelComparisonRow(
                metric_name="Recall",
                baseline_value=base_metrics.recall,
                finetuned_value=fine_metrics.recall,
                delta=round(fine_metrics.recall - base_metrics.recall, 4),
            ),
            ModelComparisonRow(
                metric_name="F1 Score",
                baseline_value=base_metrics.f1,
                finetuned_value=fine_metrics.f1,
                delta=round(fine_metrics.f1 - base_metrics.f1, 4),
            ),
            ModelComparisonRow(
                metric_name="Avg Latency (ms)",
                baseline_value=base_lat,
                finetuned_value=fine_lat,
                delta=round(fine_lat - base_lat, 2),
            ),
        ]

        return ModelComparisonReport(
            test_samples_count=len(test_images),
            baseline_model=baseline_model_path,
            finetuned_model=finetuned_model_path,
            baseline_metrics=base_metrics,
            finetuned_metrics=fine_metrics,
            baseline_latency_ms=base_lat,
            finetuned_latency_ms=fine_lat,
            comparison_rows=rows,
        )

    @classmethod
    def render_ascii_comparison(cls, report: ModelComparisonReport) -> str:
        """Render a formatted side-by-side comparison table."""
        lines = [
            "=" * 74,
            " FlowSync Model Comparison: Baseline Pretrained vs Fine-Tuned",
            "=" * 74,
            f"Test Samples:     {report.test_samples_count} held-out images",
            f"Baseline Model:   {report.baseline_model}",
            f"Fine-Tuned Model: {report.finetuned_model}",
            "-" * 74,
            f"{'Metric':<22} {'Pretrained':<16} {'Fine-Tuned':<16} {'Delta':<14}",
            "-" * 74,
        ]

        for row in report.comparison_rows:
            delta_str = f"{row.delta:+.4f}" if "ms" not in row.metric_name else f"{row.delta:+.2f} ms"
            val1_str = f"{row.baseline_value:.4f}" if "ms" not in row.metric_name else f"{row.baseline_value:.2f} ms"
            val2_str = f"{row.finetuned_value:.4f}" if "ms" not in row.metric_name else f"{row.finetuned_value:.2f} ms"
            lines.append(f"{row.metric_name:<22} {val1_str:<16} {val2_str:<16} {delta_str:<14}")

        lines.extend([
            "-" * 74,
            "Per-Class F1 Score Comparison:",
            f"{'Class':<22} {'Pretrained F1':<16} {'Fine-Tuned F1':<16} {'Delta':<14}",
            "-" * 74,
        ])

        all_classes = sorted(set(report.baseline_metrics.per_class.keys()) | set(report.finetuned_metrics.per_class.keys()))
        for cname in all_classes:
            b_f1 = report.baseline_metrics.per_class[cname].f1 if cname in report.baseline_metrics.per_class else 0.0
            f_f1 = report.finetuned_metrics.per_class[cname].f1 if cname in report.finetuned_metrics.per_class else 0.0
            d_f1 = f_f1 - b_f1
            lines.append(f"{cname:<22} {b_f1:<16.4f} {f_f1:<16.4f} {d_f1:<+14.4f}")

        lines.append("=" * 74)
        return "\n".join(lines)
