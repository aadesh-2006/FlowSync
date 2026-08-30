"""License plate detection and recognition interface.

FlowSync treats vehicle detection and number-plate recognition as separate
perception concerns. Dedicated OCR models and datasets are required for reliable
plate extraction. This interface provides an explicit extension point without
fabricating fake plate numbers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional
import numpy as np

from backend.models.perception import BoundingBox, PlateInfo


class PlateReaderInterface(ABC):
    """Abstract interface for license plate recognition implementations."""

    @abstractmethod
    def read_plate(self, frame: np.ndarray, vehicle_bbox: BoundingBox) -> Optional[PlateInfo]:
        """Attempt to locate and read the license plate within a vehicle's bounding box.

        Args:
            frame: Full video frame (BGR numpy array).
            vehicle_bbox: Bounding box of the vehicle in the frame.

        Returns:
            PlateInfo if recognition was performed or attempted, or None if skipped.
        """
        pass


class StubPlateReader(PlateReaderInterface):
    """Baseline plate reader documenting that OCR is a future extension.

    Never invents or fabricates plate strings. Explicitly signals that OCR is
    unsupported in the current milestone.
    """

    def read_plate(self, frame: np.ndarray, vehicle_bbox: BoundingBox) -> Optional[PlateInfo]:
        return PlateInfo(
            plate_text=None,
            confidence=None,
            status="unsupported_in_milestone_3",
        )
