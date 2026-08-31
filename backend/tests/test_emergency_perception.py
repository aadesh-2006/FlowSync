"""Automated test suite for Emergency Vehicle and Light Perception (Milestone 7).

Verifies the core architectural rule:
Vehicle type ALONE does NOT grant emergency priority.
Priority is granted ONLY when:
    Emergency-capable vehicle detected AND Designated emergency light detected as ON
    (with sufficient confidence and temporal confirmation).

If light is OFF or UNKNOWN:
    Treated as a NORMAL vehicle for traffic priority purposes.
"""

import unittest
from datetime import datetime, timezone
import numpy as np

from backend.decision.engine import DecisionEngine
from backend.models.decision import (
    ApproachTrafficContext,
    IntersectionTrafficContext,
    VehicleCounts,
)
from backend.models.perception import (
    BoundingBox,
    DetectedVehicle,
    EmergencyInfo,
    PerceptionQualityMetrics,
    TrafficObservation,
)
from backend.perception.adapter import (
    build_intersection_context,
    observation_to_approach_context,
)
from backend.perception.emergency import (
    EmergencyLightDetector,
    EmergencyPerceptionModule,
    EmergencyTemporalFilter,
    EmergencyVehicleClassifier,
)


class TestEmergencyPerception(unittest.TestCase):
    """Unit tests for emergency vehicle classification, beacon detection, and temporal filtering."""

    def setUp(self):
        self.module = EmergencyPerceptionModule(
            min_vehicle_confidence=0.50,
            min_light_confidence=0.60,
        )

    def test_01_normal_car_emergency_is_false(self):
        """Test 1: Normal car has is_emergency_capable=False and is_emergency_active=False."""
        info = self.module.evaluate_vehicle(
            base_class="car",
            vehicle_confidence=0.92,
            track_id=1,
        )
        self.assertFalse(info.is_emergency_capable)
        self.assertFalse(info.is_emergency_active)
        self.assertEqual(info.vehicle_type, "none")
        self.assertEqual(info.light_state, "OFF")

    def test_02_ambulance_with_light_off_emergency_is_false(self):
        """Test 2: Ambulance with light confirmed OFF does NOT get emergency priority."""
        meta = {"emergency_type": "ambulance", "type_confidence": 0.95, "light_state": "OFF", "light_confidence": 0.85}
        info = self.module.evaluate_vehicle(
            base_class="car",
            vehicle_confidence=0.95,
            track_id=2,
            metadata=meta,
        )
        self.assertTrue(info.is_emergency_capable)
        self.assertEqual(info.vehicle_type, "ambulance")
        self.assertEqual(info.light_state, "OFF")
        self.assertFalse(info.is_emergency_active)
        self.assertIn("normal", info.status_reason.lower())

    def test_03_police_vehicle_with_light_off_emergency_is_false(self):
        """Test 3: Police vehicle with light confirmed OFF does NOT get emergency priority."""
        meta = {"emergency_type": "police", "type_confidence": 0.90, "light_state": "OFF", "light_confidence": 0.80}
        info = self.module.evaluate_vehicle(
            base_class="car",
            vehicle_confidence=0.90,
            track_id=3,
            metadata=meta,
        )
        self.assertTrue(info.is_emergency_capable)
        self.assertEqual(info.vehicle_type, "police")
        self.assertEqual(info.light_state, "OFF")
        self.assertFalse(info.is_emergency_active)

    def test_04_fire_brigade_with_light_off_emergency_is_false(self):
        """Test 4: Fire brigade with light confirmed OFF does NOT get emergency priority."""
        meta = {"emergency_type": "fire_engine", "type_confidence": 0.92, "light_state": "OFF", "light_confidence": 0.90}
        info = self.module.evaluate_vehicle(
            base_class="truck",
            vehicle_confidence=0.92,
            track_id=4,
            metadata=meta,
        )
        self.assertTrue(info.is_emergency_capable)
        self.assertEqual(info.vehicle_type, "fire_engine")
        self.assertEqual(info.light_state, "OFF")
        self.assertFalse(info.is_emergency_active)

    def test_05_ambulance_with_light_on_emergency_is_true(self):
        """Test 5: Ambulance with light confirmed ON gets emergency priority."""
        meta = {"emergency_type": "ambulance", "type_confidence": 0.95, "light_state": "ON", "light_confidence": 0.90}
        # First observation
        self.module.evaluate_vehicle(base_class="bus", vehicle_confidence=0.95, track_id=5, metadata=meta)
        # Second observation (temporal confirmation)
        info = self.module.evaluate_vehicle(base_class="bus", vehicle_confidence=0.95, track_id=5, metadata=meta)

        self.assertTrue(info.is_emergency_capable)
        self.assertEqual(info.vehicle_type, "ambulance")
        self.assertEqual(info.light_state, "ON")
        self.assertTrue(info.is_emergency_active)

    def test_06_police_vehicle_with_light_on_emergency_is_true(self):
        """Test 6: Police vehicle with light confirmed ON gets emergency priority."""
        meta = {"emergency_type": "police", "type_confidence": 0.90, "light_state": "ON", "light_confidence": 0.88}
        self.module.evaluate_vehicle(base_class="car", vehicle_confidence=0.90, track_id=6, metadata=meta)
        info = self.module.evaluate_vehicle(base_class="car", vehicle_confidence=0.90, track_id=6, metadata=meta)

        self.assertTrue(info.is_emergency_capable)
        self.assertEqual(info.vehicle_type, "police")
        self.assertEqual(info.light_state, "ON")
        self.assertTrue(info.is_emergency_active)

    def test_07_fire_brigade_with_light_on_emergency_is_true(self):
        """Test 7: Fire brigade with light confirmed ON gets emergency priority."""
        meta = {"emergency_type": "fire_engine", "type_confidence": 0.96, "light_state": "ON", "light_confidence": 0.92}
        self.module.evaluate_vehicle(base_class="truck", vehicle_confidence=0.96, track_id=7, metadata=meta)
        info = self.module.evaluate_vehicle(base_class="truck", vehicle_confidence=0.96, track_id=7, metadata=meta)

        self.assertTrue(info.is_emergency_capable)
        self.assertEqual(info.vehicle_type, "fire_engine")
        self.assertEqual(info.light_state, "ON")
        self.assertTrue(info.is_emergency_active)

    def test_08_emergency_capable_with_light_unknown_priority_withheld(self):
        """Test 8: Emergency-capable vehicle with light state UNKNOWN does NOT get emergency priority."""
        meta = {"emergency_type": "ambulance", "type_confidence": 0.95, "light_state": "UNKNOWN", "light_confidence": 0.0}
        info = self.module.evaluate_vehicle(
            base_class="car",
            vehicle_confidence=0.95,
            track_id=8,
            metadata=meta,
        )
        self.assertTrue(info.is_emergency_capable)
        self.assertEqual(info.light_state, "UNKNOWN")
        self.assertFalse(info.is_emergency_active)
        self.assertIn("unknown", info.status_reason.lower())

    def test_09_high_vehicle_confidence_with_low_light_confidence_no_emergency(self):
        """Test 9: High vehicle confidence (0.99) with low light confidence (0.20) yields UNKNOWN, no priority."""
        meta = {
            "emergency_type": "ambulance",
            "type_confidence": 0.99,
            "light_state": "ON",
            "light_confidence": 0.20,  # Below min_light_confidence (0.60)
        }
        info = self.module.evaluate_vehicle(
            base_class="car",
            vehicle_confidence=0.99,
            track_id=9,
            metadata=meta,
        )
        self.assertTrue(info.is_emergency_capable)
        self.assertEqual(info.light_state, "UNKNOWN")
        self.assertFalse(info.is_emergency_active)
        self.assertIn("unknown", info.status_reason.lower())

    def test_10_emergency_status_persists_across_tracked_frames(self):
        """Test 10: Persistent vehicle ID 27 maintains identity and emergency state across frames."""
        meta_on = {"emergency_type": "ambulance", "type_confidence": 0.95, "light_state": "ON", "light_confidence": 0.90}
        meta_off = {"emergency_type": "ambulance", "type_confidence": 0.95, "light_state": "OFF", "light_confidence": 0.90}

        # Frame 1: Light ON (accumulating)
        i1 = self.module.evaluate_vehicle("car", 0.95, track_id=27, metadata=meta_on)
        # Frame 2: Light ON confirmed
        i2 = self.module.evaluate_vehicle("car", 0.95, track_id=27, metadata=meta_on)
        self.assertTrue(i2.is_emergency_active)

        # Frame 3: Vehicle switches light OFF
        i3 = self.module.evaluate_vehicle("car", 0.95, track_id=27, metadata=meta_off)
        # Verify it remains the same vehicle identity and transitions smoothly
        self.assertEqual(i3.vehicle_type, "ambulance")

    def test_11_temporary_noisy_light_does_not_cause_rapid_toggling(self):
        """Test 11: Single noisy OFF frame does not prematurely kill an active confirmed emergency."""
        meta_on = {"emergency_type": "ambulance", "type_confidence": 0.95, "light_state": "ON", "light_confidence": 0.90}
        meta_noisy_off = {"emergency_type": "ambulance", "type_confidence": 0.95, "light_state": "OFF", "light_confidence": 0.90}

        # Confirm ON (2 consecutive frames)
        self.module.evaluate_vehicle("car", 0.95, track_id=50, metadata=meta_on)
        i2 = self.module.evaluate_vehicle("car", 0.95, track_id=50, metadata=meta_on)
        self.assertTrue(i2.is_emergency_active)

        # Single noisy OFF frame: requires confirmation_frames_off=3 consecutive OFFs
        i3 = self.module.evaluate_vehicle("car", 0.95, track_id=50, metadata=meta_noisy_off)
        # Still retains active emergency stability!
        self.assertEqual(i3.light_state, "ON")
        self.assertTrue(i3.is_emergency_active)

    def test_12_emergency_perception_reaches_decision_engine_via_context(self):
        """Test 12: Emergency information flows into TrafficObservation -> Context -> DecisionEngine without direct coupling."""
        # Create an observation with an active emergency vehicle on West arm
        ambulance_info = EmergencyInfo(
            vehicle_type="ambulance",
            is_emergency_capable=True,
            light_state="ON",
            vehicle_confidence=0.95,
            light_confidence=0.90,
            is_emergency_active=True,
            status_reason="Active ambulance",
        )
        valid_metrics = PerceptionQualityMetrics(
            mean_confidence=0.88,
            min_confidence=0.80,
            max_confidence=0.95,
            inference_time_ms=45.0,
            input_frame_count=1,
            processed_frame_count=1,
            effective_fps=15.0,
        )
        obs_west = TrafficObservation(
            frame_id=1,
            vehicle_counts={"car": 2, "bus": 0, "motorcycle": 0, "truck": 0},
            total_vehicles=2,
            has_emergency=True,
            emergency_vehicles=[ambulance_info],
            quality_metrics=valid_metrics,
        )
        obs_north = TrafficObservation(
            frame_id=1,
            vehicle_counts={"car": 30, "bus": 5, "motorcycle": 0, "truck": 0},
            total_vehicles=35,
            has_emergency=False,
            quality_metrics=valid_metrics,
        )

        context = build_intersection_context(
            observations_by_approach={"west": obs_west, "north": obs_north},
        )

        # Verify context contract received emergency flag on West
        self.assertTrue(context.approaches["west"].has_emergency)
        self.assertFalse(context.approaches["north"].has_emergency)

        # Feed to DecisionEngine: West has only 2 cars vs North's 35 cars, but West has active emergency!
        engine = DecisionEngine()
        decision = engine.decide(context)

        # Decision Engine must prioritize the emergency corridor!
        self.assertEqual(decision.selected_approach, "west")
        self.assertEqual(decision.strategy, "emergency_preemption")
        self.assertTrue(decision.is_validated)


if __name__ == "__main__":
    unittest.main()
