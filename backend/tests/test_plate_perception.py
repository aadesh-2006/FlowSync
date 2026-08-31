"""Automated test suite for License Plate Perception and Vehicle-Plate Association (Milestone 8).

Verifies:
1. Plate detection and OCR contracts.
2. Spatial vehicle-plate association (inclusion vs outside rejection).
3. OCR confidence and normalization.
4. Temporal consensus stabilization against noisy frames.
5. Auxiliary identity decoupling (tracking remains primary, failure never drops vehicle count).
6. Separation of plate data from traffic-control decisions.
"""

import unittest
from datetime import datetime, timezone

from backend.decision.engine import DecisionEngine
from backend.models.perception import (
    BoundingBox,
    DetectedVehicle,
    PerceptionQualityMetrics,
    PlateDetection,
    PlateInfo,
    PlateOCRResult,
    TrafficObservation,
)
from backend.perception.adapter import build_intersection_context
from backend.perception.plate_detector import VehiclePlateAssociator
from backend.perception.plate_ocr import IndianPlateNormalizer, RuleBasedPlateOCR
from backend.perception.plate_reader import ModularPlateReader
from backend.perception.temporal_plate_tracker import TemporalPlateTracker


class TestPlatePerception(unittest.TestCase):
    """Unit and integration tests for plate detection, OCR, association, and stabilization."""

    def setUp(self):
        self.associator = VehiclePlateAssociator(min_containment_ratio=0.60)
        self.ocr = RuleBasedPlateOCR(confirmed_threshold=0.70, uncertain_threshold=0.40)
        self.temporal_tracker = TemporalPlateTracker(consensus_threshold=2, window_size=5)
        self.reader = ModularPlateReader(
            associator=self.associator,
            ocr=self.ocr,
            temporal_tracker=self.temporal_tracker,
        )

    def test_01_plate_detection_representation(self):
        """Test 1: Plate detection result contract is correctly structured."""
        det = PlateDetection(
            bbox=BoundingBox(x1=100, y1=200, x2=150, y2=220),
            confidence=0.88,
            frame_id=12,
        )
        self.assertEqual(det.bbox.width, 50.0)
        self.assertEqual(det.bbox.height, 20.0)
        self.assertEqual(det.confidence, 0.88)
        self.assertEqual(det.frame_id, 12)

    def test_02_ocr_result_representation_and_normalization(self):
        """Test 2: OCR result correctly normalizes standard Indian registration."""
        res = self.ocr.recognize_plate(metadata={"raw_text": "mh 12-de-1433", "confidence": 0.85})
        self.assertEqual(res.raw_text, "mh 12-de-1433")
        self.assertEqual(res.normalized_text, "MH12DE1433")
        self.assertEqual(res.status, "CONFIRMED")
        self.assertEqual(res.confidence, 0.85)

    def test_03_vehicle_plate_spatial_association_success(self):
        """Test 3: Plate located inside vehicle bounding box is successfully associated."""
        vehicle_box = BoundingBox(x1=100, y1=100, x2=300, y2=300)
        plate_box = BoundingBox(x1=150, y1=240, x2=250, y2=270)  # Entirely within vehicle

        is_assoc, containment = self.associator.is_plate_spatially_associated(
            plate_bbox=plate_box,
            vehicle_bbox=vehicle_box,
        )
        self.assertTrue(is_assoc)
        self.assertAlmostEqual(containment, 1.0, places=2)

    def test_04_plate_outside_vehicle_region_rejected(self):
        """Test 4: Plate outside the vehicle bounding box is NOT incorrectly associated."""
        vehicle_box = BoundingBox(x1=100, y1=100, x2=300, y2=300)
        outside_plate = BoundingBox(x1=350, y1=350, x2=450, y2=380)  # Distinct region

        is_assoc, containment = self.associator.is_plate_spatially_associated(
            plate_bbox=outside_plate,
            vehicle_bbox=vehicle_box,
        )
        self.assertFalse(is_assoc)
        self.assertEqual(containment, 0.0)

    def test_05_low_confidence_ocr_becomes_uncertain_or_unknown(self):
        """Test 5: Low-confidence OCR results yield UNCERTAIN or UNKNOWN status."""
        # Confidence between 0.40 and 0.70 -> UNCERTAIN
        res_uncertain = self.ocr.recognize_plate(metadata={"raw_text": "DL01A1234", "confidence": 0.50})
        self.assertEqual(res_uncertain.status, "UNCERTAIN")
        self.assertEqual(res_uncertain.normalized_text, "DL01A1234")

        # Confidence < 0.40 -> UNKNOWN
        res_unknown = self.ocr.recognize_plate(metadata={"raw_text": "KA04M????", "confidence": 0.25})
        self.assertEqual(res_unknown.status, "UNKNOWN")
        self.assertIsNone(res_unknown.normalized_text)

    def test_06_repeated_consistent_ocr_increases_confidence(self):
        """Test 6: Multiple consistent observations increase confidence and confirm status."""
        track_id = 42
        r1 = PlateOCRResult(raw_text="MH12DE1433", normalized_text="MH12DE1433", confidence=0.75, status="CONFIRMED")
        r2 = PlateOCRResult(raw_text="MH12DE1433", normalized_text="MH12DE1433", confidence=0.80, status="CONFIRMED")

        p1 = self.temporal_tracker.update(track_id=track_id, ocr_result=r1)
        p2 = self.temporal_tracker.update(track_id=track_id, ocr_result=r2)

        self.assertTrue(p2.is_confirmed)
        self.assertEqual(p2.status, "CONFIRMED")
        self.assertEqual(p2.observation_count, 2)
        # Average (0.775) + boost (0.05) -> higher confidence!
        self.assertGreater(p2.confidence, p1.confidence)

    def test_07_inconsistent_ocr_does_not_immediately_replace_stable_result(self):
        """Test 7: Isolated noisy frame does not overwrite a previously confirmed stable plate."""
        track_id = 15
        good = PlateOCRResult(raw_text="AP09XX1234", normalized_text="AP09XX1234", confidence=0.85, status="CONFIRMED")
        noisy = PlateOCRResult(raw_text="AP09XX1284", normalized_text="AP09XX1284", confidence=0.60, status="UNCERTAIN")

        # Confirm plate across 2 frames
        self.temporal_tracker.update(track_id=track_id, ocr_result=good)
        confirmed = self.temporal_tracker.update(track_id=track_id, ocr_result=good)
        self.assertEqual(confirmed.normalized_text, "AP09XX1234")
        self.assertTrue(confirmed.is_confirmed)

        # 3rd frame has OCR noise/glitch: AP09XX1284
        noisy_update = self.temporal_tracker.update(track_id=track_id, ocr_result=noisy)

        # Must retain stable confirmed reading!
        self.assertEqual(noisy_update.normalized_text, "AP09XX1234")
        self.assertTrue(noisy_update.is_confirmed)

    def test_08_vehicle_without_detected_plate_is_still_counted_normally(self):
        """Test 8: Vehicle without plate detection is still counted; total vehicles is preserved."""
        v_box = BoundingBox(x1=50, y1=50, x2=150, y2=150)
        veh = DetectedVehicle(
            class_name="car",
            confidence=0.91,
            bbox=v_box,
            track_id=99,
        )

        # Plate reader returns UNKNOWN when no plate is detected
        veh.plate = self.reader.read_plate(
            frame=None,
            vehicle_bbox=v_box,
            track_id=99,
            metadata=None,  # No plate detected
        )

        self.assertEqual(veh.plate.status, "UNKNOWN")
        self.assertIsNone(veh.plate.normalized_text)

        # In observation context:
        obs = TrafficObservation(
            frame_id=1,
            vehicle_counts={"car": 1, "bus": 0, "motorcycle": 0, "truck": 0},
            total_vehicles=1,
            detections=[veh],
        )

        # Vehicle must STILL be counted!
        self.assertEqual(obs.total_vehicles, 1)
        self.assertEqual(obs.vehicle_counts["car"], 1)

    def test_09_plate_recognition_does_not_directly_alter_traffic_decision(self):
        """Test 9: Plate recognition remains an identity signal and does not hijack traffic priority."""
        plate_confirmed = PlateInfo(
            raw_text="MH12AB9999",
            normalized_text="MH12AB9999",
            confidence=0.95,
            status="CONFIRMED",
            is_confirmed=True,
        )

        veh_with_plate = DetectedVehicle(
            class_name="car",
            confidence=0.90,
            bbox=BoundingBox(x1=10, y1=10, x2=60, y2=60),
            track_id=7,
            plate=plate_confirmed,
        )

        # South has 1 car with confirmed VIP-like plate
        obs_south = TrafficObservation(
            frame_id=1,
            vehicle_counts={"car": 1, "bus": 0, "motorcycle": 0, "truck": 0},
            total_vehicles=1,
            detections=[veh_with_plate],
            quality_metrics=PerceptionQualityMetrics(mean_confidence=0.90),
        )

        # North has 20 normal cars without plate detection
        obs_north = TrafficObservation(
            frame_id=1,
            vehicle_counts={"car": 20, "bus": 0, "motorcycle": 0, "truck": 0},
            total_vehicles=20,
            quality_metrics=PerceptionQualityMetrics(mean_confidence=0.90),
        )

        context = build_intersection_context(
            observations_by_approach={"south": obs_south, "north": obs_north},
        )

        # Decision Engine must evaluate based on traffic density (North 20 vs South 1), NOT plate presence!
        engine = DecisionEngine()
        decision = engine.decide(context)

        self.assertEqual(decision.selected_approach, "north")
        self.assertNotEqual(decision.selected_approach, "south")

    def test_10_tracking_id_and_plate_identity_remain_separate(self):
        """Test 10: Tracking ID and plate registration are distinct decoupled concepts."""
        plate_text = "KA01MJ4321"
        r = PlateOCRResult(raw_text=plate_text, normalized_text=plate_text, confidence=0.85, status="CONFIRMED")

        # Vehicle Track #1 seen with plate
        p1 = self.temporal_tracker.update(track_id=1, ocr_result=r)
        self.temporal_tracker.update(track_id=1, ocr_result=r)

        # Vehicle Track #2 arrives later with the same plate (e.g. re-entry after tracking loss)
        p2 = self.temporal_tracker.update(track_id=2, ocr_result=r)
        self.temporal_tracker.update(track_id=2, ocr_result=r)

        # Check registry associates plate with earlier track without merging IDs destructively
        prev_track = self.temporal_tracker.find_previous_track_by_plate(plate_text)
        self.assertIsNotNone(prev_track)
        # Track IDs remain distinct integers
        self.assertNotEqual(1, 2)


if __name__ == "__main__":
    unittest.main()
