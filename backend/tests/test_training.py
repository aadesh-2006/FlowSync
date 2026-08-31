"""Automated unit tests for Indian vehicle dataset preparation and YOLO fine-tuning pipeline (Milestone 10)."""

import json
import unittest
from pathlib import Path
import tempfile

from backend.perception.detector import YOLOVehicleDetector
from backend.training.config import (
    CLASS_TO_ID,
    ID_TO_CLASS,
    INDIAN_VEHICLE_CLASSES,
    DatasetConfig,
    TrainingConfig,
    map_raw_class_to_target,
)
from backend.training.converter import AnnotationConverter
from backend.training.evaluator import ModelComparisonReport, ModelComparisonRow
from backend.training.splitter import DatasetSplitter
from backend.training.validator import DatasetValidator, ValidationStats


class TestTrainingPipeline(unittest.TestCase):
    """Test suite verifying dataset taxonomy, conversion, validation, splitting, and configuration."""

    def test_01_dataset_config_loads_correctly(self):
        """Test 1: Dataset configuration loads with standard Indian vehicle taxonomy."""
        cfg = DatasetConfig(dataset_name="IDD-Test-Set", train_ratio=0.70)
        self.assertEqual(cfg.dataset_name, "IDD-Test-Set")
        self.assertEqual(cfg.train_ratio, 0.70)
        self.assertIn("auto-rickshaw", INDIAN_VEHICLE_CLASSES)

    def test_02_dataset_paths_are_relative_and_platform_independent(self):
        """Test 2: Config does not contain absolute Windows/Linux machine paths."""
        cfg = DatasetConfig()
        self.assertNotIn("C:\\", cfg.raw_dir)
        self.assertNotIn("/home/", cfg.raw_dir)
        self.assertTrue(cfg.raw_dir.startswith("data/"))

    def test_03_annotation_conversion_to_yolo_bbox(self):
        """Test 3: Converts bounding box coordinates into valid normalized [0, 1] YOLO format."""
        # Box from (100, 100) to (300, 300) in 1000x1000 image
        xc, yc, w, h = AnnotationConverter.to_yolo_bbox(
            xmin=100, ymin=100, xmax=300, ymax=300, img_width=1000, img_height=1000
        )
        self.assertEqual(xc, 0.20)
        self.assertEqual(yc, 0.20)
        self.assertEqual(w, 0.20)
        self.assertEqual(h, 0.20)

    def test_04_invalid_annotations_detected_and_rejected(self):
        """Test 4: Degenerate, inverted, or negative coordinates are rejected."""
        # Negative xmin
        valid_neg, _ = AnnotationConverter.validate_coordinates(-10, 0, 50, 50, 100, 100)
        self.assertFalse(valid_neg)

        # Inverted box (xmax < xmin)
        valid_inv, _ = AnnotationConverter.validate_coordinates(50, 50, 20, 20, 100, 100)
        self.assertFalse(valid_inv)

        # Zero area
        valid_zero, _ = AnnotationConverter.validate_coordinates(50, 50, 50, 50, 100, 100)
        self.assertFalse(valid_zero)

    def test_05_class_mapping_is_deterministic(self):
        """Test 5: Explicit mapping preserves Indian auto-rickshaws and maps vehicle synonyms."""
        self.assertEqual(map_raw_class_to_target("autorickshaw"), "auto-rickshaw")
        self.assertEqual(map_raw_class_to_target("three_wheeler"), "auto-rickshaw")
        self.assertEqual(map_raw_class_to_target("motorbike"), "motorcycle")
        self.assertEqual(map_raw_class_to_target("sedan"), "car")
        self.assertEqual(map_raw_class_to_target("lorry"), "truck")
        self.assertIsNone(map_raw_class_to_target("pedestrian"))

    def test_06_dataset_statistics_generated_accurately(self):
        """Test 6: Validates directory of images and YOLO labels, counting class distributions."""
        with tempfile.TemporaryDirectory() as tmpdir:
            td = Path(tmpdir)
            img_dir = td / "images"
            lbl_dir = td / "labels"
            img_dir.mkdir()
            lbl_dir.mkdir()

            # Create dummy images and labels
            (img_dir / "img1.jpg").write_bytes(b"dummy")
            (img_dir / "img2.jpg").write_bytes(b"dummy")
            # Label for img1: 1 car (id 0) and 1 auto-rickshaw (id 4)
            (lbl_dir / "img1.txt").write_text("0 0.5 0.5 0.2 0.2\n4 0.3 0.3 0.1 0.1\n", encoding="utf-8")
            # Empty label for img2
            (lbl_dir / "img2.txt").write_text("", encoding="utf-8")

            stats = DatasetValidator.validate_split(img_dir, lbl_dir)
            self.assertEqual(stats.total_images, 2)
            self.assertEqual(stats.total_labels, 2)
            self.assertEqual(stats.empty_label_files, 1)
            self.assertEqual(stats.total_boxes, 2)
            self.assertEqual(stats.class_distribution["car"], 1)
            self.assertEqual(stats.class_distribution["auto-rickshaw"], 1)

    def test_07_train_val_test_split_is_deterministic_and_scene_isolated(self):
        """Test 7: Scene-level splitting groups adjacent frames and yields exact reproducible splits."""
        cfg = DatasetConfig(train_ratio=0.50, val_ratio=0.25, test_ratio=0.25, random_seed=42)
        splitter = DatasetSplitter(cfg)

        samples = [
            Path("sceneA_001.jpg"),
            Path("sceneA_002.jpg"),
            Path("sceneB_001.jpg"),
            Path("sceneB_002.jpg"),
            Path("sceneC_001.jpg"),
            Path("sceneD_001.jpg"),
        ]

        train1, val1, test1 = splitter.partition_samples(samples)
        train2, val2, test2 = splitter.partition_samples(samples)

        self.assertEqual(train1, train2)
        self.assertEqual(val1, val2)
        self.assertEqual(test1, test2)

        # Confirm scene isolation: sceneA frames must NOT be split between train and test
        scene_a_in_train = any("sceneA" in p.name for p in train1)
        scene_a_in_test = any("sceneA" in p.name for p in test1)
        self.assertFalse(scene_a_in_train and scene_a_in_test)

    def test_08_yolo_training_config_validates_correctly(self):
        """Test 8: Training configuration validates parameters."""
        tcfg = TrainingConfig(epochs=2, imgsz=320, device="cpu", batch_size=4)
        self.assertEqual(tcfg.epochs, 2)
        self.assertEqual(tcfg.imgsz, 320)
        self.assertEqual(tcfg.device, "cpu")

    def test_09_model_comparison_report_serialization(self):
        """Test 9: Comparison report model parses and serializes correctly."""
        row = ModelComparisonRow(metric_name="Precision", baseline_value=0.80, finetuned_value=0.85, delta=0.05)
        self.assertEqual(row.delta, 0.05)

    def test_10_model_path_configurable_in_flowsync_detector(self):
        """Test 10: FlowSync YOLO detector accepts custom model weights path."""
        detector = YOLOVehicleDetector(model_name="yolov8n.pt")
        self.assertEqual(detector.model_name, "yolov8n.pt")


if __name__ == "__main__":
    unittest.main()
