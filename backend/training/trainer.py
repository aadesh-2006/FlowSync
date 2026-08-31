"""YOLO fine-tuning pipeline for Indian vehicle models."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field
from ultralytics import YOLO

from backend.training.config import TrainingConfig

logger = logging.getLogger(__name__)


class TrainingResult(BaseModel):
    """Metadata and performance summary of a YOLO fine-tuning run."""

    base_model: str
    dataset_yaml: str
    epochs_trained: int
    imgsz: int
    batch_size: int
    device: str
    duration_sec: float
    best_weights_path: Optional[str] = None
    last_weights_path: Optional[str] = None
    val_map50: Optional[float] = None
    val_map50_95: Optional[float] = None
    val_precision: Optional[float] = None
    val_recall: Optional[float] = None


class YOLOTrainer:
    """Orchestrates lightweight YOLO fine-tuning with experiment tracking."""

    def __init__(self, config: Optional[TrainingConfig] = None) -> None:
        self.config = config or TrainingConfig()

    def train(self, dataset_yaml: Path) -> TrainingResult:
        """Execute fine-tuning on CPU/GPU as configured.

        Args:
            dataset_yaml: Path to YOLO dataset.yaml.

        Returns:
            TrainingResult with paths and metrics.
        """
        if not dataset_yaml.exists():
            raise FileNotFoundError(f"Dataset YAML not found: {dataset_yaml}")

        logger.info("Initializing base YOLO model: %s", self.config.base_model)
        model = YOLO(self.config.base_model)

        t_start = time.perf_counter()

        # Run training
        results = model.train(
            data=str(dataset_yaml.resolve()),
            epochs=self.config.epochs,
            imgsz=self.config.imgsz,
            batch=self.config.batch_size,
            device=self.config.device,
            workers=self.config.workers,
            seed=self.config.seed,
            project=self.config.project,
            name=self.config.name,
            patience=self.config.patience,
            verbose=False,
            exist_ok=True,
        )

        t_duration = time.perf_counter() - t_start

        # Extract weights paths and metrics
        save_dir = Path(results.save_dir) if hasattr(results, "save_dir") else Path(self.config.project) / self.config.name
        best_pt = save_dir / "weights" / "best.pt"
        last_pt = save_dir / "weights" / "last.pt"

        best_path = str(best_pt.resolve()) if best_pt.exists() else None
        last_path = str(last_pt.resolve()) if last_pt.exists() else None

        # Extract validation metrics from training results if available
        val_map50 = None
        val_map50_95 = None
        val_prec = None
        val_rec = None

        if hasattr(results, "results_dict") and isinstance(results.results_dict, dict):
            val_map50 = results.results_dict.get("metrics/mAP50(B)")
            val_map50_95 = results.results_dict.get("metrics/mAP50-95(B)")
            val_prec = results.results_dict.get("metrics/precision(B)")
            val_rec = results.results_dict.get("metrics/recall(B)")

        return TrainingResult(
            base_model=self.config.base_model,
            dataset_yaml=str(dataset_yaml),
            epochs_trained=self.config.epochs,
            imgsz=self.config.imgsz,
            batch_size=self.config.batch_size,
            device=self.config.device,
            duration_sec=round(t_duration, 2),
            best_weights_path=best_path or last_path,
            last_weights_path=last_path,
            val_map50=round(val_map50, 4) if val_map50 is not None else None,
            val_map50_95=round(val_map50_95, 4) if val_map50_95 is not None else None,
            val_precision=round(val_prec, 4) if val_prec is not None else None,
            val_recall=round(val_rec, 4) if val_rec is not None else None,
        )
