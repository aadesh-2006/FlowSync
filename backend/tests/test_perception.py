"""Automated tests for the YOLO perception pipeline."""

import unittest
from unittest.mock import MagicMock
import numpy as np

from backend.models.perception import (
    BoundingBox,
    DetectedVehicle,
    PlateInfo,
    TrafficObservation,
)
from backend.perception.detector import YOLOVehicleDetector
from backend.perception.pipeline import TrafficPerceptionPipeline
from backend.perception.plate_reader import StubPlateReader
from backend.perception.sampler import FrameSampler


class TestPerceptionPipeline(unittest.TestCase):
    """Test suite verifying the real YOLO detection and perception pipeline."""

    @classmethod
    def setUpClass(cls):
        """Initialize the YOLO detector ONCE for the entire test class to verify single-load."""
        cls.detector = YOLOVehicleDetector(model_name="yolov8n.pt", device="cpu")

    def test_model_initialization_once(self):
        """Verify the YOLO model is loaded once and its instance is reused."""
        self.assertIsNotNone(self.detector.model)
        self.assertIn("car", self.detector.target_classes)
        # Create pipeline sharing this same detector instance
        pipeline = TrafficPerceptionPipeline(detector=self.detector)
        self.assertIs(pipeline.detector.model, self.detector.model)

    def test_empty_black_frame_returns_zero_counts(self):
        """Verify that an empty/blank frame produces structured zero counts rather than missing data."""
        pipeline = TrafficPerceptionPipeline(detector=self.detector)
        black_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        observation = pipeline.process_frame(black_frame, frame_id=1, force_process=True)

        self.assertIsInstance(observation, TrafficObservation)
        self.assertEqual(observation.total_vehicles, 0)
        self.assertEqual(observation.status, "empty")
        self.assertEqual(observation.vehicle_counts["car"], 0)
        self.assertEqual(observation.vehicle_counts["motorcycle"], 0)
        self.assertEqual(observation.vehicle_counts["bus"], 0)
        self.assertEqual(observation.vehicle_counts["truck"], 0)
        self.assertEqual(len(observation.detections), 0)
        self.assertEqual(observation.quality_metrics.processed_frame_count, 1)

    def test_frame_sampler_intervals(self):
        """Verify frame sampling correctly calculates intervals from source/target FPS."""
        # 120 FPS source, 20 FPS target -> 120 / 20 = 6
        sampler = FrameSampler(source_fps=120.0, target_fps=20.0)
        self.assertEqual(sampler.sample_interval, 6)
        self.assertTrue(sampler.should_sample(0))
        self.assertFalse(sampler.should_sample(1))
        self.assertFalse(sampler.should_sample(5))
        self.assertTrue(sampler.should_sample(6))

        # 30 FPS source, 10 FPS target -> 30 / 10 = 3
        sampler = FrameSampler(source_fps=30.0, target_fps=10.0)
        self.assertEqual(sampler.sample_interval, 3)
        self.assertTrue(sampler.should_sample(0))
        self.assertFalse(sampler.should_sample(1))
        self.assertTrue(sampler.should_sample(3))

    def test_plate_reader_interface_no_fake_plates(self):
        """Verify that plate reader returns clean status and never invents plate strings."""
        reader = StubPlateReader()
        dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        dummy_box = BoundingBox(x1=10, y1=10, x2=50, y2=50)

        plate = reader.read_plate(dummy_frame, dummy_box)
        self.assertIsInstance(plate, PlateInfo)
        self.assertIsNone(plate.plate_text, "Plate reader must NEVER invent a plate number")
        self.assertEqual(plate.status, "unsupported_in_milestone_3")

    def test_real_inference_on_synthetic_scene(self):
        """Verify that real YOLO inference runs, measures latency, and returns valid contracts."""
        pipeline = TrafficPerceptionPipeline(detector=self.detector)
        # Create a frame with simple road background
        test_frame = np.full((360, 640, 3), 120, dtype=np.uint8)

        obs = pipeline.process_frame(test_frame, frame_id=1, force_process=True)
        self.assertIsInstance(obs, TrafficObservation)
        self.assertGreaterEqual(obs.quality_metrics.inference_time_ms, 0.0)
        self.assertIn("car", obs.vehicle_counts)
        self.assertIsNotNone(obs.timestamp)


if __name__ == "__main__":
    unittest.main()
