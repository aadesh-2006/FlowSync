"""Configuration, taxonomy, and schemas for Indian vehicle dataset preparation and YOLO fine-tuning."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
from pydantic import BaseModel, Field

# Target Indian vehicle classes for FlowSync
INDIAN_VEHICLE_CLASSES = [
    "car",
    "motorcycle",
    "bus",
    "truck",
    "auto-rickshaw",
]

CLASS_TO_ID: Dict[str, int] = {cname: idx for idx, cname in enumerate(INDIAN_VEHICLE_CLASSES)}
ID_TO_CLASS: Dict[int, str] = {idx: cname for idx, cname in enumerate(INDIAN_VEHICLE_CLASSES)}

# Canonical dataset taxonomy mapping (e.g. IDD Detection, AutoNue, Pascal VOC formats)
RAW_CLASS_MAPPINGS: Dict[str, str] = {
    # Cars
    "car": "car",
    "sedan": "car",
    "suv": "car",
    "van": "car",
    "jeep": "car",
    # Motorcycles / Two-wheelers
    "motorcycle": "motorcycle",
    "motorbike": "motorcycle",
    "two-wheeler": "motorcycle",
    "two_wheeler": "motorcycle",
    "motorizer": "motorcycle",
    "scooter": "motorcycle",
    "bike": "motorcycle",
    # Buses
    "bus": "bus",
    "minibus": "bus",
    # Trucks
    "truck": "truck",
    "lorry": "truck",
    "dumper": "truck",
    # Three-wheelers / Auto-rickshaws (Distinct Indian vehicle class)
    "auto-rickshaw": "auto-rickshaw",
    "autorickshaw": "auto-rickshaw",
    "auto_rickshaw": "auto-rickshaw",
    "three-wheeler": "auto-rickshaw",
    "three_wheeler": "auto-rickshaw",
    "auto": "auto-rickshaw",
    "tuk_tuk": "auto-rickshaw",
}


def map_raw_class_to_target(raw_label: str) -> Optional[str]:
    """Map a raw dataset class string to FlowSync's normalized Indian vehicle class.

    Returns:
        Normalized target class name, or None if class is outside scope (e.g. pedestrian, animal).
    """
    clean = raw_label.strip().lower().replace(" ", "_").replace("-", "_")
    # Check direct or underscore variants
    if clean in RAW_CLASS_MAPPINGS:
        return RAW_CLASS_MAPPINGS[clean]
    # Check hyphenated variant
    hyphenated = clean.replace("_", "-")
    if hyphenated in RAW_CLASS_MAPPINGS:
        return RAW_CLASS_MAPPINGS[hyphenated]
    return None


class DatasetConfig(BaseModel):
    """Configuration for dataset ingestion, conversion, and splitting."""

    dataset_name: str = "IDD-Indian-Vehicles-Subset"
    source_format: str = "pascal_voc"  # "pascal_voc" or "json_bbox"
    raw_dir: str = "data/raw/idd"
    processed_dir: str = "data/processed/idd_yolo"
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42
    scene_isolated: bool = True  # Group frames by scene/video to avoid data leakage


class TrainingConfig(BaseModel):
    """Configuration for lightweight YOLO fine-tuning pipeline."""

    base_model: str = "yolov8n.pt"
    epochs: int = 1
    imgsz: int = 320  # Fast inference/training resolution on CPU
    batch_size: int = 4
    device: str = "cpu"
    learning_rate: float = 0.01
    project: str = "runs/train"
    name: str = "flowsync_indian_vehicles"
    seed: int = 42
    workers: int = 0  # Recommended on Windows to prevent IPC overhead
    patience: int = 5
