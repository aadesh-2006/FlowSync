"""License plate OCR interface and Indian vehicle registration normalizer."""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple
import numpy as np

from backend.models.perception import PlateOCRResult, PlateRecognitionStatus

logger = logging.getLogger(__name__)

# Standard Indian License Plate Format regex:
# e.g., MH12DE1433, DL01A1234, KA04MC9999, HR26DQ5555
INDIAN_STANDARD_PLATE_REGEX = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}$")

# Indian Bharat Series (BH) regex:
# e.g., 22BH1234AA
INDIAN_BH_PLATE_REGEX = re.compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$")


class IndianPlateNormalizer:
    """Normalizes raw OCR text into standardized Indian registration format.

    Rules:
    - Removes whitespace, hyphens, periods, and special punctuation.
    - Converts to uppercase.
    - Validates against Indian standard patterns (state RTO and BH series).
    - NEVER arbitrarily mutates or fabricates characters if uncertain.
    """

    @staticmethod
    def clean_text(raw_text: Optional[str]) -> str:
        """Strip non-alphanumeric noise characters and uppercase."""
        if not raw_text:
            return ""
        # Remove whitespace, hyphens, dashes, dots, underscores
        cleaned = re.sub(r"[\s\-\.\_\,\:]+", "", raw_text).upper()
        return cleaned

    @classmethod
    def normalize(cls, raw_text: Optional[str]) -> Tuple[str, bool]:
        """Normalize raw OCR string and test validity against standard Indian format.

        Returns:
            Tuple of (normalized_text, is_valid_format).
        """
        cleaned = cls.clean_text(raw_text)
        if not cleaned:
            return "", False

        is_valid = bool(
            INDIAN_STANDARD_PLATE_REGEX.match(cleaned)
            or INDIAN_BH_PLATE_REGEX.match(cleaned)
        )
        return cleaned, is_valid


class PlateOCRInterface(ABC):
    """Abstract interface for license plate optical character recognition."""

    @abstractmethod
    def recognize_plate(
        self,
        plate_crop: Optional[np.ndarray] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> PlateOCRResult:
        """Execute OCR on a cropped plate image or domain metadata fixture.

        Args:
            plate_crop: Cropped plate BGR image array.
            metadata: Optional domain test fixture or OCR metadata.

        Returns:
            PlateOCRResult contract.
        """
        pass


class RuleBasedPlateOCR(PlateOCRInterface):
    """Production extension point and prototype rule-based OCR evaluator.

    Implements explicit 3-state output:
    - 'CONFIRMED': confidence >= confirmed_threshold (0.70) AND valid Indian format.
    - 'UNCERTAIN': confidence between uncertain_threshold (0.40) and confirmed_threshold.
    - 'UNKNOWN': confidence < 0.40 or unreadable.
    """

    def __init__(
        self,
        confirmed_threshold: float = 0.70,
        uncertain_threshold: float = 0.40,
    ) -> None:
        self.confirmed_threshold = confirmed_threshold
        self.uncertain_threshold = uncertain_threshold
        self.normalizer = IndianPlateNormalizer()

    def recognize_plate(
        self,
        plate_crop: Optional[np.ndarray] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> PlateOCRResult:
        """Process cropped plate and evaluate confidence/format."""
        raw_text = metadata.get("raw_text") if metadata else None
        confidence = float(metadata.get("confidence", 0.0)) if metadata else 0.0

        if not raw_text:
            return PlateOCRResult(
                raw_text=None,
                normalized_text=None,
                confidence=0.0,
                status="UNKNOWN",
                explanation="No plate text detected in crop region.",
            )

        normalized, is_valid = self.normalizer.normalize(raw_text)

        # Categorize recognition status
        if confidence >= self.confirmed_threshold:
            status: PlateRecognitionStatus = "CONFIRMED" if is_valid else "UNCERTAIN"
            explanation = (
                f"Recognized registration '{normalized}' with high confidence ({confidence:.2f})."
                if is_valid
                else f"Text '{normalized}' has high confidence ({confidence:.2f}) but format is non-standard."
            )
        elif confidence >= self.uncertain_threshold:
            status = "UNCERTAIN"
            explanation = f"Low-confidence OCR ({confidence:.2f}) for text '{normalized}'. Status UNCERTAIN."
        else:
            status = "UNKNOWN"
            explanation = f"Confidence ({confidence:.2f}) below readable threshold. Status UNKNOWN."

        return PlateOCRResult(
            raw_text=raw_text,
            normalized_text=normalized if status != "UNKNOWN" else None,
            confidence=confidence,
            status=status,
            explanation=explanation,
        )
