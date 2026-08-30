"""YOLO vehicle detector and tracker wrapper."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
from ultralytics import YOLO

from backend.models.perception import BoundingBox, DetectedVehicle

logger = logging.getLogger(__name__)

# Standard COCO class names relevant for urban vehicle detection
DEFAULT_VEHICLE_CLASSES: Set[str] = {"car", "motorcycle", "bus", "truck"}


class YOLOVehicleDetector:
    """Encapsulates YOLO model loading, inference, and multi-object tracking.

    CRITICAL ARCHITECTURE REQUIREMENT:
    The YOLO model weights are loaded ONCE during initialization and reused
    across all frame processing calls. The model is NEVER reloaded inside
    the frame loop.
    """

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        confidence_threshold: float = 0.25,
        target_classes: Optional[Set[str]] = None,
        device: str = "cpu",
        tracker_type: str = "bytetrack.yaml",
    ) -> None:
        """Initialize detector and load the underlying YOLO model into memory once.

        Args:
            model_name: Path or name of the pretrained YOLO model (default 'yolov8n.pt').
            confidence_threshold: Minimum detection confidence to accept.
            target_classes: Set of class names to filter (default car, motorcycle, bus, truck).
            device: Compute device ('cpu').
            tracker_type: Tracking configuration file for identity persistence.
        """
        self.model_name = model_name
        self.confidence_threshold = float(confidence_threshold)
        self.target_classes = target_classes or DEFAULT_VEHICLE_CLASSES
        self.device = device
        self.tracker_type = tracker_type

        logger.info(
            "Loading YOLO model '%s' on device '%s' (confidence_threshold=%.2f)...",
            self.model_name,
            self.device,
            self.confidence_threshold,
        )

        start_time = time.perf_counter()
        # LOAD ONCE
        self.model = YOLO(self.model_name)
        load_duration = (time.perf_counter() - start_time) * 1000.0
        logger.info("YOLO model loaded successfully in %.1f ms.", load_duration)

        # Build mapping from class index to name
        self._class_names: Dict[int, str] = self.model.names or {}
        self._target_class_ids: Set[int] = {
            cls_id for cls_id, name in self._class_names.items() if name in self.target_classes
        }
        logger.info(
            "Target vehicle classes: %s (class IDs: %s)",
            self.target_classes,
            self._target_class_ids,
        )

    def detect_and_track(
        self,
        frame: np.ndarray,
        persist: bool = True,
    ) -> Tuple[List[DetectedVehicle], float]:
        """Perform object detection and identity tracking on a single frame.

        Args:
            frame: OpenCV BGR frame (numpy uint8 array).
            persist: Whether to maintain tracker state between consecutive calls.

        Returns:
            Tuple containing:
            - List of DetectedVehicle objects matching target classes.
            - Model inference duration in milliseconds.
        """
        if frame is None or frame.size == 0:
            return [], 0.0

        start_time = time.perf_counter()

        # Run inference with ByteTrack identity persistence
        results = self.model.track(
            source=frame,
            persist=persist,
            conf=self.confidence_threshold,
            device=self.device,
            tracker=self.tracker_type,
            verbose=False,
        )

        inference_time_ms = (time.perf_counter() - start_time) * 1000.0

        detections: List[DetectedVehicle] = []
        if not results or len(results) == 0:
            return detections, inference_time_ms

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return detections, inference_time_ms

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)

        # Track IDs may be None if tracker hasn't assigned them or object is lost
        track_ids = (
            boxes.id.cpu().numpy().astype(int)
            if (boxes.id is not None)
            else [None] * len(classes)
        )

        for box, conf, cls_id, trk_id in zip(xyxy, confs, classes, track_ids):
            class_name = self._class_names.get(int(cls_id), "unknown")
            if class_name not in self.target_classes:
                continue

            detected = DetectedVehicle(
                class_name=class_name,
                confidence=round(float(conf), 4),
                bbox=BoundingBox(
                    x1=round(float(box[0]), 1),
                    y1=round(float(box[1]), 1),
                    x2=round(float(box[2]), 1),
                    y2=round(float(box[3]), 1),
                ),
                track_id=int(trk_id) if trk_id is not None else None,
                plate=None,  # Plate reading is decoupled
            )
            detections.append(detected)

        return detections, inference_time_ms
