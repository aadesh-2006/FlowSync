"""Plate detection interface and spatial vehicle-plate association module."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple
import numpy as np

from backend.models.perception import BoundingBox, DetectedVehicle, PlateDetection

logger = logging.getLogger(__name__)


class PlateDetectorInterface(ABC):
    """Abstract interface for license plate detection models."""

    @abstractmethod
    def detect_plates(
        self,
        frame: np.ndarray,
        vehicle_bbox: Optional[BoundingBox] = None,
    ) -> List[PlateDetection]:
        """Detect license plate bounding boxes in a frame or within a vehicle ROI.

        Args:
            frame: Full video frame or cropped vehicle region.
            vehicle_bbox: Optional bounding box of the vehicle ROI.

        Returns:
            List of detected PlateDetection objects.
        """
        pass


class VehiclePlateAssociator:
    """Performs spatial geometry validation to associate detected plates with correct tracked vehicles.

    Core Rules:
    1. A plate must physically reside within (or overlap with high containment) the vehicle bounding box.
    2. A plate outside a vehicle's region must NEVER be associated with that vehicle.
    3. Prevents ambiguous multi-vehicle cross-contamination.
    """

    def __init__(self, min_containment_ratio: float = 0.60) -> None:
        """Args:

        min_containment_ratio: Minimum fraction of the plate's area that must fall inside the vehicle bounding box.
        """
        self.min_containment_ratio = min_containment_ratio

    def is_plate_spatially_associated(
        self,
        plate_bbox: BoundingBox,
        vehicle_bbox: BoundingBox,
    ) -> Tuple[bool, float]:
        """Determine if a plate bounding box belongs to a vehicle bounding box.

        Args:
            plate_bbox: Plate bounding box coordinates.
            vehicle_bbox: Vehicle bounding box coordinates.

        Returns:
            Tuple of (is_associated: bool, containment_ratio: float).
        """
        if plate_bbox.area <= 0.0 or vehicle_bbox.area <= 0.0:
            return False, 0.0

        # Calculate intersection rectangle
        ix1 = max(plate_bbox.x1, vehicle_bbox.x1)
        iy1 = max(plate_bbox.y1, vehicle_bbox.y1)
        ix2 = min(plate_bbox.x2, vehicle_bbox.x2)
        iy2 = min(plate_bbox.y2, vehicle_bbox.y2)

        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        intersection_area = iw * ih

        # Calculate containment ratio: intersection_area / plate_area
        containment = intersection_area / plate_bbox.area

        # Calculate centroid of plate
        pcx = (plate_bbox.x1 + plate_bbox.x2) / 2.0
        pcy = (plate_bbox.y1 + plate_bbox.y2) / 2.0

        # Centroid inclusion check
        centroid_inside = (
            vehicle_bbox.x1 <= pcx <= vehicle_bbox.x2
            and vehicle_bbox.y1 <= pcy <= vehicle_bbox.y2
        )

        is_associated = centroid_inside and (containment >= self.min_containment_ratio)
        return is_associated, containment

    def associate_plates_with_vehicles(
        self,
        vehicles: List[DetectedVehicle],
        plates: List[PlateDetection],
    ) -> Dict[int, PlateDetection]:
        """Map each vehicle (by list index or track_id) to its best-matching spatial plate.

        Args:
            vehicles: List of detected vehicles.
            plates: List of candidate plate detections.

        Returns:
            Dictionary mapping vehicle index to associated PlateDetection.
        """
        associations: Dict[int, PlateDetection] = {}
        assigned_plates: set[int] = set()

        for v_idx, veh in enumerate(vehicles):
            best_match: Optional[PlateDetection] = None
            best_score = 0.0

            for p_idx, plate in enumerate(plates):
                if p_idx in assigned_plates:
                    continue

                associated, containment = self.is_plate_spatially_associated(
                    plate_bbox=plate.bbox,
                    vehicle_bbox=veh.bbox,
                )

                if associated:
                    score = containment * plate.confidence
                    if score > best_score:
                        best_score = score
                        best_match = plate
                        assigned_plates.add(p_idx)

            if best_match:
                associations[v_idx] = best_match

        return associations
