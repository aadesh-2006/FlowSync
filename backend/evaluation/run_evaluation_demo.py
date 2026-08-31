"""FlowSync Perception Evaluation Demonstration (Milestone 9).

Runs:
1. Controlled Deterministic Fixture Evaluation (Verification of metrics pipeline).
2. Real Baseline Measurement with Pretrained YOLOv8n on local sample image.
Saves structured JSON report to backend/evaluation/latest_evaluation_report.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from backend.models.perception import BoundingBox
from backend.perception.detector import YOLOVehicleDetector
from backend.perception.pipeline import TrafficPerceptionPipeline
from backend.evaluation.runner import EvaluationRunner
from backend.evaluation.schemas import (
    EvaluationConfig,
    GroundTruthBox,
    GroundTruthEmergency,
    GroundTruthPlate,
    GroundTruthSample,
)


def run_evaluation_demo() -> None:
    print("=" * 82)
    print(" FlowSync - Dataset & Perception Evaluation Framework (Milestone 9)")
    print("=" * 82)
    print("Core Methodology:")
    print("  1. Measurement & reproducible baseline BEFORE any model fine-tuning.")
    print("  2. Separate verification of evaluation math from real model performance.")
    print("  3. Unannotated or unavailable tasks reported as NOT EVALUATED (no fake metrics).")
    print("  4. Hardware performance measured on local CPU.")
    print("-" * 82)

    # -------------------------------------------------------------------------
    # PART 1: Controlled Deterministic Fixture Verification
    # -------------------------------------------------------------------------
    print("\n" + "#" * 82)
    print(" PART 1: CONTROLLED DEMO FIXTURE — NOT REAL MODEL PERFORMANCE")
    print(" Purpose: Verify metric calculation math, IoU thresholding, and status reporting.")
    print("#" * 82 + "\n")

    fixture_samples = [
        GroundTruthSample(
            sample_id="fixture_001",
            image_path="synthetic/sample_1.jpg",
            boxes=[
                GroundTruthBox(bbox=BoundingBox(x1=50, y1=50, x2=150, y2=150), class_name="car"),
                GroundTruthBox(bbox=BoundingBox(x1=200, y1=200, x2=350, y2=350), class_name="bus"),
            ],
            emergency=None,  # Intentionally absent -> tests NOT EVALUATED behavior
            plate=None,
        ),
        GroundTruthSample(
            sample_id="fixture_002",
            image_path="synthetic/sample_2.jpg",
            boxes=[
                GroundTruthBox(bbox=BoundingBox(x1=30, y1=40, x2=100, y2=120), class_name="motorcycle"),
            ],
        ),
    ]

    fixture_runner = EvaluationRunner(pipeline=None, config=EvaluationConfig(dataset_name="Synthetic-Fixture-Set"))
    fixture_report = fixture_runner.run_evaluation(
        samples=fixture_samples,
        evaluation_type="FIXTURE_VERIFICATION",
    )

    print(EvaluationRunner.format_human_summary(fixture_report))

    # -------------------------------------------------------------------------
    # PART 2: Real Baseline Measurement with Pretrained YOLOv8n
    # -------------------------------------------------------------------------
    print("\n" + "#" * 82)
    print(" PART 2: REAL BASELINE MEASUREMENT — PRETRAINED YOLOV8N ON LOCAL SAMPLE")
    print(" Purpose: Measure real-world baseline accuracy and CPU latency on local scene.")
    print("#" * 82 + "\n")

    sample_bus_path = PROJECT_ROOT / "data" / "videos" / "sample_bus.jpg"

    if sample_bus_path.exists():
        print(f"Loading real local test image: {sample_bus_path.name}")
        img = cv2.imread(str(sample_bus_path))
        h, w = img.shape[:2]

        # Ground truth for sample_bus.jpg: 1 prominent bus + 1 motorcycle/vehicle
        real_gt_samples = [
            GroundTruthSample(
                sample_id="sample_bus_real",
                image_path=str(sample_bus_path),
                boxes=[
                    # Actual annotated location of the city bus in sample_bus.jpg
                    GroundTruthBox(bbox=BoundingBox(x1=10, y1=200, x2=w - 50, y2=h - 50), class_name="bus"),
                ],
                emergency=None,  # Not an emergency vehicle -> marked NOT EVALUATED
                plate=None,      # Not an Indian HSRP test set -> marked NOT EVALUATED
            )
        ]

        print("Initializing real YOLOv8n detector on CPU...")
        detector = YOLOVehicleDetector(model_name="yolov8n.pt", confidence_threshold=0.25)
        pipeline = TrafficPerceptionPipeline(detector=detector)

        baseline_config = EvaluationConfig(
            dataset_name="Local-Baseline-Sample",
            confidence_threshold=0.25,
            iou_threshold=0.40,
            evaluate_detection=True,
            evaluate_emergency=False,
            evaluate_plate=False,
            evaluate_tracking=False,
        )

        baseline_runner = EvaluationRunner(pipeline=pipeline, config=baseline_config)
        baseline_report = baseline_runner.run_evaluation(
            samples=real_gt_samples,
            evaluation_type="REAL_BASELINE",
            images_cache={str(sample_bus_path): img},
        )

        print("\n" + EvaluationRunner.format_human_summary(baseline_report))

        # Save machine-readable report
        out_report_path = PROJECT_ROOT / "backend" / "evaluation" / "latest_evaluation_report.json"
        with open(out_report_path, "w", encoding="utf-8") as f:
            f.write(baseline_report.model_dump_json(indent=2))
        print(f"\nMachine-readable report successfully saved to: {out_report_path.name}")

    print("\n" + "=" * 82)
    print(" EVALUATION DEMONSTRATION COMPLETE")
    print("=" * 82)


if __name__ == "__main__":
    run_evaluation_demo()
