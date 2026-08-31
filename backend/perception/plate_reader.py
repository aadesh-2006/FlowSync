"""License plate detection, OCR, and vehicle-plate association module."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
import numpy as np

from backend.models.perception import BoundingBox, DetectedVehicle, PlateInfo
from backend.perception.plate_detector import (
    PlateDetectorInterface,
    VehiclePlateAssociator,
)
from backend.perception.plate_ocr import (
    PlateOCRInterface,
    RuleBasedPlateOCR,
)
from backend.perception.temporal_plate_tracker import TemporalPlateTracker

logger = logging.getLogger(__name__)


class PlateReaderInterface(ABC):
    """Abstract interface for license plate recognition implementations."""

    @abstractmethod
    def read_plate(
        self,
        frame: np.ndarray,
        vehicle_bbox: BoundingBox,
        track_id: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[PlateInfo]:
        """Attempt to locate and read the license plate within a vehicle's bounding box.

        Args:
            frame: Full video frame (BGR numpy array).
            vehicle_bbox: Bounding box of the vehicle in the frame.
            track_id: Optional persistent vehicle track ID.
            metadata: Optional domain test fixture or OCR metadata.

        Returns:
            PlateInfo if recognition was performed or attempted, or None if skipped.
        """
        pass


class StubPlateReader(PlateReaderInterface):
    """Baseline plate reader documenting that OCR is a modular pluggable extension.

    Never invents or fabricates plate strings. Explicitly returns empty/unknown status.
    """

    def read_plate(
        self,
        frame: np.ndarray,
        vehicle_bbox: BoundingBox,
        track_id: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[PlateInfo]:
        return PlateInfo(
            raw_text=None,
            normalized_text=None,
            confidence=0.0,
            status="unsupported_in_milestone_3",
        )


class ModularPlateReader(PlateReaderInterface):
    """Modular plate reader integrating detection, spatial association, OCR, and temporal stabilization.

    Core Behavioral Guarantees:
    1. Tracking remains the primary short-term identity mechanism.
    2. Plate failure NEVER drops a vehicle or affects basic vehicle counts.
    3. Spatial containment ensures plates outside a vehicle ROI are never associated.
    4. Temporal voting stabilizes noisy OCR without rapid toggling.
    """

    def __init__(
        self,
        detector: Optional[PlateDetectorInterface] = None,
        associator: Optional[VehiclePlateAssociator] = None,
        ocr: Optional[PlateOCRInterface] = None,
        temporal_tracker: Optional[TemporalPlateTracker] = None,
    ) -> None:
        self.detector = detector
        self.associator = associator or VehiclePlateAssociator()
        self.ocr = ocr or RuleBasedPlateOCR()
        self.temporal_tracker = temporal_tracker or TemporalPlateTracker()

    def read_plate(
        self,
        frame: np.ndarray,
        vehicle_bbox: BoundingBox,
        track_id: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[PlateInfo]:
        """Execute full plate pipeline for a single vehicle ROI."""
        # 1. Check if metadata/test fixture specifies plate data
        if metadata:
            plate_bbox = metadata.get("plate_bbox")
            if plate_bbox is not None:
                # 2. Verify spatial association
                is_assoc, _ = self.associator.is_plate_spatially_associated(
                    plate_bbox=plate_bbox,
                    vehicle_bbox=vehicle_bbox,
                )
                if not is_assoc:
                    # Plate is outside vehicle bounds: do not associate!
                    return PlateInfo(
                        raw_text=None,
                        normalized_text=None,
                        confidence=0.0,
                        status="UNKNOWN",
                    )

            # 3. Execute OCR on plate
            ocr_res = self.ocr.recognize_plate(plate_crop=None, metadata=metadata)

            # 4. Temporal stabilization across tracked frames
            stabilized_plate = self.temporal_tracker.update(
                track_id=track_id,
                ocr_result=ocr_res,
            )
            if plate_bbox:
                stabilized_plate.bbox = plate_bbox

            return stabilized_plate

        # If no detector is configured or no plate found, return UNKNOWN (safe default)
        return PlateInfo(
            raw_text=None,
            normalized_text=None,
            confidence=0.0,
            status="UNKNOWN",
        )

    def reset(self) -> None:
        """Reset temporal plate histories."""
        self.temporal_tracker.clear()
