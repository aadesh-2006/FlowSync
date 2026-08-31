"""Unified Traffic Perception Pipeline for FlowSync."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Set
import cv2
import numpy as np

from backend.models.perception import (
    DetectedVehicle,
    PerceptionQualityMetrics,
    TrafficObservation,
)
from backend.perception.detector import DEFAULT_VEHICLE_CLASSES, YOLOVehicleDetector
from backend.perception.plate_reader import PlateReaderInterface, StubPlateReader
from backend.perception.sampler import FrameSampler

logger = logging.getLogger(__name__)


class TrafficPerceptionPipeline:
    """Orchestrates video frame sampling, YOLO detection, identity tracking,

    data quality metric calculation, and structured observation generation.
    """

    def __init__(
        self,
        detector: Optional[YOLOVehicleDetector] = None,
        sampler: Optional[FrameSampler] = None,
        plate_reader: Optional[PlateReaderInterface] = None,
        emergency_module: Optional[Any] = None,
        model_name: str = "yolov8n.pt",
        confidence_threshold: float = 0.25,
        source_fps: float = 30.0,
        target_fps: float = 10.0,
    ) -> None:
        """Initialize the perception pipeline.

        Args:
            detector: Pre-instantiated detector or None to instantiate once here.
            sampler: Pre-instantiated sampler or None to instantiate here.
            plate_reader: Plate recognition handler or None to use StubPlateReader.
            emergency_module: Emergency classification module.
            model_name: Model weights identifier (default 'yolov8n.pt').
            confidence_threshold: Detector confidence cutoff.
            source_fps: Default incoming stream FPS.
            target_fps: Processing target FPS.
        """
        self.detector = detector or YOLOVehicleDetector(
            model_name=model_name,
            confidence_threshold=confidence_threshold,
            device="cpu",
        )
        self.sampler = sampler or FrameSampler(
            source_fps=source_fps,
            target_fps=target_fps,
        )
        self.plate_reader = plate_reader or StubPlateReader()

        from backend.perception.emergency import EmergencyPerceptionModule
        self.emergency_module = emergency_module or EmergencyPerceptionModule()

        # Cumulative tracking state
        self._tracked_ids: Set[int] = set()
        self._input_frame_count: int = 0
        self._processed_frame_count: int = 0
        self._total_inference_time_ms: float = 0.0

    def reset(self) -> None:
        """Reset cumulative counters, tracking history, and temporal emergency buffers."""
        self._tracked_ids.clear()
        self._input_frame_count = 0
        self._processed_frame_count = 0
        self._total_inference_time_ms = 0.0
        self.emergency_module.reset()
        if hasattr(self.plate_reader, "reset"):
            self.plate_reader.reset()

    def process_frame(
        self,
        frame: np.ndarray,
        frame_id: int,
        force_process: bool = False,
        metadata_map: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> Optional[TrafficObservation]:
        """Process a single frame through the perception pipeline.

        Args:
            frame: OpenCV BGR frame (numpy uint8 array).
            frame_id: Monotonically increasing frame index.
            force_process: If True, bypass frame sampling and force inference.
            metadata_map: Optional per-track metadata (e.g. secondary emergency classification).

        Returns:
            TrafficObservation if the frame was sampled and processed, or None if skipped.
        """
        self._input_frame_count += 1

        if not force_process and not self.sampler.should_sample(frame_id):
            return None

        # Execute YOLO detection & tracking (using preloaded model instance)
        detections, inference_time_ms = self.detector.detect_and_track(frame, persist=True)

        self._processed_frame_count += 1
        self._total_inference_time_ms += inference_time_ms

        # Associate plates (delegated to plate reader interface)
        for det in detections:
            meta = metadata_map.get(det.track_id) if (metadata_map and det.track_id is not None) else None
            det.plate = self.plate_reader.read_plate(
                frame=frame,
                vehicle_bbox=det.bbox,
                track_id=det.track_id,
                metadata=meta,
            )
            if det.track_id is not None:
                self._tracked_ids.add(det.track_id)

        # Process emergency vehicle status & emergency light detection
        detections, has_emergency, emergency_vehicles = self.emergency_module.process_detections(
            detections=detections,
            frame=frame,
            metadata_map=metadata_map,
        )

        # Compute vehicle counts by standard category (guaranteed zero count, never missing)
        vehicle_counts: Dict[str, int] = {cat: 0 for cat in sorted(DEFAULT_VEHICLE_CLASSES)}
        for det in detections:
            if det.class_name in vehicle_counts:
                vehicle_counts[det.class_name] += 1
            else:
                vehicle_counts[det.class_name] = 1

        total_vehicles = len(detections)

        # Compute confidence quality metrics
        if detections:
            confs = [d.confidence for d in detections]
            mean_conf = round(float(np.mean(confs)), 4)
            min_conf = round(float(np.min(confs)), 4)
            max_conf = round(float(np.max(confs)), 4)
            status = "normal"
        else:
            mean_conf = 0.0
            min_conf = 0.0
            max_conf = 0.0
            status = "empty"

        # Calculate effective processing FPS based on cumulative inference time
        avg_time_sec = (
            (self._total_inference_time_ms / self._processed_frame_count) / 1000.0
            if self._processed_frame_count > 0
            else 0.001
        )
        effective_fps = round(1.0 / avg_time_sec, 2) if avg_time_sec > 0 else 0.0

        metrics = PerceptionQualityMetrics(
            mean_confidence=mean_conf,
            min_confidence=min_conf,
            max_confidence=max_conf,
            inference_time_ms=round(inference_time_ms, 2),
            input_frame_count=self._input_frame_count,
            processed_frame_count=self._processed_frame_count,
            effective_fps=effective_fps,
        )

        return TrafficObservation(
            timestamp=datetime.now(timezone.utc),
            frame_id=frame_id,
            vehicle_counts=vehicle_counts,
            total_vehicles=total_vehicles,
            unique_tracked_count=len(self._tracked_ids),
            detections=detections,
            quality_metrics=metrics,
            status=status,
            has_emergency=has_emergency,
            emergency_vehicles=emergency_vehicles,
        )

    def process_image(
        self,
        image_path: str | Path,
        metadata_map: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> TrafficObservation:
        """Process a single still image file.

        Args:
            image_path: Path to input image file.
            metadata_map: Optional secondary classification metadata.

        Returns:
            TrafficObservation with vehicle detections.
        """
        img_path = Path(image_path).resolve()
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")

        frame = cv2.imread(str(img_path))
        if frame is None:
            raise ValueError(f"Failed to read image at: {img_path}")

        obs = self.process_frame(
            frame=frame,
            frame_id=0,
            force_process=True,
            metadata_map=metadata_map,
        )
        if obs is None:
            raise RuntimeError("Failed to generate observation from image.")
        return obs

    def process_video(
        self,
        video_path: str | Path,
        max_frames: Optional[int] = None,
    ) -> Iterator[TrafficObservation]:
        """Process a video file, yielding TrafficObservations for each sampled frame.

        Args:
            video_path: Path to input video file.
            max_frames: Optional ceiling on source frames to read.

        Yields:
            TrafficObservation instances for each sampled frame.
        """
        vpath = Path(video_path).resolve()
        if not vpath.exists():
            raise FileNotFoundError(f"Video file not found: {vpath}")

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {vpath}")

        source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.sampler.source_fps = source_fps
        self.sampler.update_sampling(self.sampler.target_fps)

        frame_idx = 0
        try:
            while True:
                if max_frames is not None and frame_idx >= max_frames:
                    break

                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                obs = self.process_frame(frame, frame_id=frame_idx)
                if obs is not None:
                    yield obs

                frame_idx += 1
        finally:
            cap.release()
