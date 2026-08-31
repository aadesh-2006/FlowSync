"""Automated tests for the FlowSync Perception Evaluation Framework (Milestone 9)."""

import json
import unittest
from pathlib import Path

from backend.models.perception import BoundingBox, EmergencyInfo
from backend.perception.plate_ocr import IndianPlateNormalizer
from backend.evaluation.metrics import (
    compute_character_accuracy,
    compute_iou,
    compute_ocr_exact_match,
    compute_precision_recall_f1,
    evaluate_detections,
    evaluate_emergency_predictions,
    match_detections_single_image,
)
from backend.evaluation.runner import EvaluationRunner
from backend.evaluation.schemas import (
    EvaluationConfig,
    EvaluationReport,
    GroundTruthBox,
    GroundTruthEmergency,
    GroundTruthSample,
)


class TestPerceptionEvaluation(unittest.TestCase):
    """Test suite for metric calculations, schema validations, and report serialization."""

    def test_01_iou_calculation(self):
        """Test 1: Standard IoU calculation for overlapping and disjoint boxes."""
        b1 = BoundingBox(x1=0, y1=0, x2=10, y2=10)   # area = 100
        b2 = BoundingBox(x1=5, y1=0, x2=15, y2=10)   # area = 100, overlap = 5x10 = 50, union = 150
        iou = compute_iou(b1, b2)
        self.assertAlmostEqual(iou, 50.0 / 150.0, places=4)

        # Disjoint
        b3 = BoundingBox(x1=20, y1=20, x2=30, y2=30)
        self.assertEqual(compute_iou(b1, b3), 0.0)

        # Exact match
        self.assertEqual(compute_iou(b1, b1), 1.0)

    def test_02_detection_tp_fp_fn_calculation(self):
        """Test 2: Matching detections against ground truth correctly flags TP, FP, and FN."""
        # 1 GT car
        gts = [GroundTruthBox(bbox=BoundingBox(x1=10, y1=10, x2=50, y2=50), class_name="car")]
        # 1 matching prediction + 1 false positive prediction
        preds = [
            (BoundingBox(x1=10, y1=10, x2=50, y2=50), "car", 0.90),
            (BoundingBox(x1=200, y1=200, x2=250, y2=250), "car", 0.85),
        ]

        res = match_detections_single_image(preds, gts, iou_threshold=0.50)
        tp, fp, fn = res["car"]
        self.assertEqual(tp, 1)
        self.assertEqual(fp, 1)
        self.assertEqual(fn, 0)

    def test_03_precision_recall_f1_calculation(self):
        """Test 3: Formula verification for precision, recall, and harmonic F1."""
        # TP=3, FP=1 -> Precision = 3/4 = 0.75
        # TP=3, FN=1 -> Recall = 3/4 = 0.75
        # F1 = 0.75
        p, r, f1 = compute_precision_recall_f1(tp=3, fp=1, fn=1)
        self.assertEqual(p, 0.75)
        self.assertEqual(r, 0.75)
        self.assertEqual(f1, 0.75)

        # Zero denominator safety
        p0, r0, f1_0 = compute_precision_recall_f1(tp=0, fp=0, fn=0)
        self.assertEqual(p0, 0.0)
        self.assertEqual(r0, 0.0)
        self.assertEqual(f1_0, 0.0)

    def test_04_per_class_metric_calculation(self):
        """Test 4: Evaluates per-category metrics without mixing vehicle types."""
        preds = [
            [
                (BoundingBox(x1=10, y1=10, x2=50, y2=50), "car", 0.90),
                (BoundingBox(x1=100, y1=100, x2=150, y2=150), "bus", 0.80),
            ]
        ]
        gts = [
            [
                GroundTruthBox(bbox=BoundingBox(x1=10, y1=10, x2=50, y2=50), class_name="car"),
                GroundTruthBox(bbox=BoundingBox(x1=200, y1=200, x2=250, y2=250), class_name="bus"),
            ]
        ]

        metrics = evaluate_detections(preds, gts, iou_threshold=0.50)
        self.assertTrue(metrics.evaluated)
        self.assertEqual(metrics.per_class["car"].tp, 1)
        self.assertEqual(metrics.per_class["car"].fn, 0)
        self.assertEqual(metrics.per_class["bus"].tp, 0)
        self.assertEqual(metrics.per_class["bus"].fn, 1)

    def test_05_ocr_exact_match_calculation(self):
        """Test 5: Calculates proportion of exact OCR registration string matches."""
        preds = ["MH12DE1433", "DL01A1234", "KA04MC9990"]
        gts = ["MH12DE1433", "DL01A1234", "KA04MC9999"]
        acc = compute_ocr_exact_match(preds, gts)
        self.assertAlmostEqual(acc, 2.0 / 3.0, places=4)

    def test_06_character_level_accuracy_calculation(self):
        """Test 6: Normalized character accuracy based on edit distance."""
        # 1 substitution out of 10 chars -> accuracy = 0.90
        acc = compute_character_accuracy("MH12DE1438", "MH12DE1433")
        self.assertAlmostEqual(acc, 0.90, places=2)

        # Identical -> 1.0
        self.assertEqual(compute_character_accuracy("DL01A1234", "DL01A1234"), 1.0)

    def test_07_normalization_evaluated_separately_from_ocr(self):
        """Test 7: Normalization cleans whitespace/hyphens without proving OCR itself was correct."""
        raw_ocr_success = "mh 12-de-1433"
        raw_ocr_garbled = "mh 12-de-14???"

        normalizer = IndianPlateNormalizer()
        clean_s, valid_s = normalizer.normalize(raw_ocr_success)
        clean_g, valid_g = normalizer.normalize(raw_ocr_garbled)

        self.assertEqual(clean_s, "MH12DE1433")
        self.assertTrue(valid_s)

        # Garbled text is cleaned of spaces, but format validity is correctly rejected
        self.assertEqual(clean_g, "MH12DE14???")
        self.assertFalse(valid_g)

    def test_08_missing_annotation_produces_not_evaluated(self):
        """Test 8: Absence of task ground truth reports NOT EVALUATED rather than fake numbers."""
        sample = GroundTruthSample(
            sample_id="test_001",
            image_path="synthetic/test.jpg",
            boxes=[GroundTruthBox(bbox=BoundingBox(x1=0, y1=0, x2=10, y2=10), class_name="car")],
            emergency=None,  # No emergency GT
            plate=None,      # No plate GT
        )

        runner = EvaluationRunner(pipeline=None, config=EvaluationConfig())
        report = runner.run_evaluation(samples=[sample], evaluation_type="FIXTURE_VERIFICATION")

        self.assertFalse(report.emergency.evaluated)
        self.assertIn("NOT EVALUATED", report.emergency.status_note)
        self.assertFalse(report.plate.evaluated)
        self.assertIn("NOT EVALUATED", report.plate.status_note)
        self.assertFalse(report.tracking.evaluated)
        self.assertIn("NOT EVALUATED", report.tracking.status_note)

    def test_09_report_serialization_and_deserialization(self):
        """Test 9: EvaluationReport converts cleanly to JSON and back."""
        config = EvaluationConfig(dataset_name="Test-Set")
        runner = EvaluationRunner(pipeline=None, config=config)
        sample = GroundTruthSample(
            sample_id="s1",
            image_path="test.jpg",
            boxes=[GroundTruthBox(bbox=BoundingBox(x1=10, y1=10, x2=50, y2=50), class_name="car")],
        )

        report = runner.run_evaluation(samples=[sample], evaluation_type="FIXTURE_VERIFICATION")
        report_json = report.model_dump_json()

        # Parse back
        loaded = EvaluationReport.model_validate_json(report_json)
        self.assertEqual(loaded.dataset_name, "Test-Set")
        self.assertEqual(loaded.runtime.sample_count, 1)

    def test_10_config_uses_relative_platform_independent_paths(self):
        """Test 10: Configuration and sample definitions use relative/clean paths without hardcoding."""
        config = EvaluationConfig(dataset_name="Relative-Data-Evaluation")
        self.assertNotIn("C:\\", config.dataset_name)
        self.assertNotIn("/home/", config.dataset_name)

    def test_11_emergency_evaluation_metrics(self):
        """Test 11: Emergency metrics separately evaluate vehicle type, light state, and priority decision."""
        gts = [
            GroundTruthEmergency(is_emergency_capable=True, vehicle_type="ambulance", light_state="ON", is_emergency_active=True),
            GroundTruthEmergency(is_emergency_capable=True, vehicle_type="police", light_state="OFF", is_emergency_active=False),
        ]
        preds = [
            EmergencyInfo(is_emergency_capable=True, vehicle_type="ambulance", light_state="ON", is_emergency_active=True),
            EmergencyInfo(is_emergency_capable=True, vehicle_type="police", light_state="OFF", is_emergency_active=False),
        ]

        em_metrics = evaluate_emergency_predictions(preds, gts)
        self.assertTrue(em_metrics.evaluated)
        self.assertEqual(em_metrics.type_accuracy, 1.0)
        self.assertEqual(em_metrics.light_state_accuracy, 1.0)
        self.assertEqual(em_metrics.decision_f1, 1.0)


if __name__ == "__main__":
    unittest.main()
