"""FlowSync Indian Vehicle Dataset Preparation & YOLO Fine-Tuning Pipeline."""

from backend.training.config import (
    CLASS_TO_ID,
    ID_TO_CLASS,
    INDIAN_VEHICLE_CLASSES,
    RAW_CLASS_MAPPINGS,
    DatasetConfig,
    TrainingConfig,
    map_raw_class_to_target,
)
from backend.training.converter import AnnotationConverter
from backend.training.evaluator import (
    ModelComparator,
    ModelComparisonReport,
    ModelComparisonRow,
)
from backend.training.splitter import DatasetSplitter
from backend.training.trainer import TrainingResult, YOLOTrainer
from backend.training.validator import DatasetValidator, ValidationStats

__all__ = [
    "INDIAN_VEHICLE_CLASSES",
    "CLASS_TO_ID",
    "ID_TO_CLASS",
    "RAW_CLASS_MAPPINGS",
    "map_raw_class_to_target",
    "DatasetConfig",
    "TrainingConfig",
    "AnnotationConverter",
    "ValidationStats",
    "DatasetValidator",
    "DatasetSplitter",
    "TrainingResult",
    "YOLOTrainer",
    "ModelComparator",
    "ModelComparisonReport",
    "ModelComparisonRow",
]
