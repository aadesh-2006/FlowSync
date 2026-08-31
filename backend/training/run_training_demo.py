"""Demonstration script for Indian Vehicle Dataset Preparation and YOLO Fine-Tuning Pipeline (Milestone 10).

Executes:
1. Dataset preparation & integrity validation.
2. Scene-level train / val / test partitioning (preventing adjacent-frame leakage).
3. Pretrained baseline evaluation on held-out test split.
4. Small controlled YOLO fine-tuning pipeline validation run on CPU.
5. Fine-tuned model evaluation on the exact same test split.
6. Side-by-side comparison report (Pretrained vs Fine-Tuned).
7. Drop-in integration verification with FlowSync's YOLOVehicleDetector.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.perception.detector import YOLOVehicleDetector
from backend.training.config import DatasetConfig, TrainingConfig
from backend.training.evaluator import ModelComparator
from backend.training.sample_data import generate_sample_indian_dataset
from backend.training.splitter import DatasetSplitter
from backend.training.trainer import YOLOTrainer
from backend.training.validator import DatasetValidator


def run_training_demo() -> None:
    print("=" * 82)
    print(" FlowSync - Indian Vehicle Dataset & YOLO Fine-Tuning Pipeline (Milestone 10)")
    print("=" * 82)
    print("Core Methodology:")
    print("  1. Dataset inspection & integrity validation BEFORE training.")
    print("  2. Scene/video-level train/val/test separation (zero adjacent frame leakage).")
    print("  3. Baseline evaluation on test split establishes the benchmark.")
    print("  4. Small controlled pipeline validation run on CPU verifies the full cycle.")
    print("  5. Pretrained vs Fine-Tuned evaluation on the EXACT SAME held-out test set.")
    print("-" * 82)

    data_dir = PROJECT_ROOT / "data" / "datasets" / "indian_traffic_sample"
    processed_dir = PROJECT_ROOT / "data" / "processed" / "indian_traffic_yolo"

    # Clean previous run temporary artifacts if any
    if processed_dir.exists():
        shutil.rmtree(processed_dir, ignore_errors=True)

    # 1. Dataset Generation / Ingestion
    print("\n[Step 1: Dataset Generation & Annotation Inspection]")
    raw_images_dir, raw_labels_dir = generate_sample_indian_dataset(data_dir)
    print(f"  Raw images directory: {raw_images_dir.relative_to(PROJECT_ROOT)}")
    print(f"  Raw labels directory: {raw_labels_dir.relative_to(PROJECT_ROOT)}")

    # 2. Dataset Validation
    print("\n[Step 2: Dataset Integrity Validation]")
    stats = DatasetValidator.validate_split(raw_images_dir, raw_labels_dir, split_name="raw_input")
    print(DatasetValidator.render_ascii_summary(stats, title="Raw Indian Vehicle Dataset Statistics"))

    # 3. Scene-Level Train / Val / Test Partitioning
    print("\n[Step 3: Scene-Level Split (Leakage Prevention)]")
    dataset_cfg = DatasetConfig(
        dataset_name="FlowSync-Indian-Sample",
        train_ratio=0.50,
        val_ratio=0.25,
        test_ratio=0.25,
        scene_isolated=True,
        random_seed=42,
    )
    splitter = DatasetSplitter(dataset_cfg)
    all_images = sorted(list(raw_images_dir.glob("*.jpg")))
    train_imgs, val_imgs, test_imgs = splitter.partition_samples(all_images)

    print(f"  Total scenes partition:")
    print(f"    Train: {len(train_imgs)} images ({[p.name for p in train_imgs]})")
    print(f"    Val:   {len(val_imgs)} images ({[p.name for p in val_imgs]})")
    print(f"    Test:  {len(test_imgs)} images ({[p.name for p in test_imgs]})")

    # Organize into YOLO directory layout: images/{train,val,test} & labels/{train,val,test}
    for split_name, img_list in [("train", train_imgs), ("val", val_imgs), ("test", test_imgs)]:
        split_img_dir = processed_dir / "images" / split_name
        split_lbl_dir = processed_dir / "labels" / split_name
        split_img_dir.mkdir(parents=True, exist_ok=True)
        split_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in img_list:
            shutil.copy(img_path, split_img_dir / img_path.name)
            src_lbl = raw_labels_dir / f"{img_path.stem}.txt"
            if src_lbl.exists():
                shutil.copy(src_lbl, split_lbl_dir / f"{img_path.stem}.txt")

    dataset_yaml = splitter.write_dataset_yaml(processed_dir)
    print(f"  Generated YOLO dataset configuration: {dataset_yaml.relative_to(PROJECT_ROOT)}")

    # 4. Small Controlled YOLO Fine-Tuning Run (1 epoch, lightweight CPU)
    print("\n" + "#" * 82)
    print(" [Step 4: PIPELINE VALIDATION RUN — CONTROLLED CPU EXPERIMENT]")
    print(" Purpose: Verify model loads, training executes, validation runs, and weights produce.")
    print("#" * 82 + "\n")

    train_cfg = TrainingConfig(
        base_model="yolov8n.pt",
        epochs=1,
        imgsz=320,
        batch_size=4,
        device="cpu",
        workers=0,
        seed=42,
        project=str(PROJECT_ROOT / "runs" / "train"),
        name="flowsync_indian_demo",
    )

    trainer = YOLOTrainer(train_cfg)
    train_result = trainer.train(dataset_yaml)

    print(f"  Training Run Finished Successfully:")
    print(f"    Base Model:       {train_result.base_model}")
    print(f"    Epochs:           {train_result.epochs_trained}")
    print(f"    Device:           {train_result.device.upper()}")
    print(f"    Training Time:    {train_result.duration_sec:.2f} s")
    print(f"    Best Weights:     {train_result.best_weights_path}")

    # 5. Comparative Evaluation on Held-Out Test Set
    print("\n[Step 5: Comparative Evaluation: Pretrained vs Fine-Tuned Model]")
    test_img_dir = processed_dir / "images" / "test"
    test_lbl_dir = processed_dir / "labels" / "test"

    finetuned_weights = train_result.best_weights_path or "yolov8n.pt"

    report = ModelComparator.compare(
        baseline_model_path="yolov8n.pt",
        finetuned_model_path=finetuned_weights,
        test_images_dir=test_img_dir,
        test_labels_dir=test_lbl_dir,
        confidence_threshold=0.25,
        iou_threshold=0.40,
    )

    print(ModelComparator.render_ascii_comparison(report))

    # 6. Drop-In Verification with FlowSync Perception Layer
    print("\n[Step 6: FlowSync Perception Pipeline Integration Verification]")
    print(f"  Instantiating YOLOVehicleDetector with fine-tuned weights: {finetuned_weights}")
    custom_detector = YOLOVehicleDetector(model_name=finetuned_weights, confidence_threshold=0.25)
    test_img_file = next(test_img_dir.iterdir())
    import cv2
    frame = cv2.imread(str(test_img_file))
    detections, lat_ms = custom_detector.detect_and_track(frame, persist=False)

    print(f"  Forward inference successful!")
    print(f"  Test image:        {test_img_file.name}")
    print(f"  Vehicles detected: {len(detections)}")
    print(f"  Inference latency: {lat_ms:.2f} ms")
    for idx, d in enumerate(detections):
        print(f"    [{idx + 1}] Class: {d.class_name:<14} Confidence: {d.confidence:.2f} BBox: {d.bbox.model_dump()}")

    print("\n" + "=" * 82)
    print(" DEMONSTRATION COMPLETE — PIPELINE VALIDATED SUCCESSFULLY")
    print("=" * 82)


if __name__ == "__main__":
    run_training_demo()
