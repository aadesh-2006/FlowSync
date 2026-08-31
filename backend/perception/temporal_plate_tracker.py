"""Temporal plate tracker and consensus stabilization module."""

from __future__ import annotations

import logging
from collections import Counter, deque
from typing import Deque, Dict, List, Optional
import numpy as np

from backend.models.perception import PlateInfo, PlateOCRResult

logger = logging.getLogger(__name__)


class TemporalPlateTracker:
    """Stabilizes number-plate readings across frames using temporal consensus voting.

    Core Principles:
    1. Repeated consistent OCR observations increase confidence score.
    2. A single noisy or low-confidence observation does NOT immediately replace a confirmed plate.
    3. Low-confidence OCR results remain UNCERTAIN/UNKNOWN.
    4. Provides auxiliary identity link for vehicle re-entry without replacing tracking IDs.
    """

    def __init__(
        self,
        consensus_threshold: int = 2,
        window_size: int = 6,
    ) -> None:
        self.consensus_threshold = consensus_threshold
        self.window_size = window_size

        # track_id -> deque of recent PlateOCRResult
        self._history: Dict[int, Deque[PlateOCRResult]] = {}
        # track_id -> confirmed stable PlateInfo
        self._confirmed: Dict[int, PlateInfo] = {}
        # plate_text -> track_id registry for cross-track re-entry detection
        self._plate_registry: Dict[str, int] = {}

    def update(
        self,
        track_id: Optional[int],
        ocr_result: PlateOCRResult,
    ) -> PlateInfo:
        """Ingest new OCR result for a tracked vehicle and return stabilized PlateInfo.

        Args:
            track_id: Persistent vehicle ID from tracker.
            ocr_result: Current instantaneous OCR output.

        Returns:
            Stabilized PlateInfo contract.
        """
        if track_id is None:
            # Un-tracked vehicle: return instantaneous result directly
            return PlateInfo(
                raw_text=ocr_result.raw_text,
                normalized_text=ocr_result.normalized_text,
                confidence=ocr_result.confidence,
                status=ocr_result.status,
                observation_count=1 if ocr_result.status == "CONFIRMED" else 0,
                is_confirmed=(ocr_result.status == "CONFIRMED"),
            )

        if track_id not in self._history:
            self._history[track_id] = deque(maxlen=self.window_size)

        self._history[track_id].append(ocr_result)
        recent_results = list(self._history[track_id])

        # Filter for valid texts
        texts = [r.normalized_text for r in recent_results if r.normalized_text and r.status in ("CONFIRMED", "UNCERTAIN")]

        if not texts:
            # No readable text in recent window
            # If vehicle was already confirmed, hold stable state; else UNKNOWN
            if track_id in self._confirmed:
                return self._confirmed[track_id]
            return PlateInfo(
                raw_text=ocr_result.raw_text,
                normalized_text=ocr_result.normalized_text,
                confidence=ocr_result.confidence,
                status=ocr_result.status,
                observation_count=0,
                is_confirmed=False,
            )

        # Count frequencies of normalized plate texts
        counts = Counter(texts)
        best_text, best_count = counts.most_common(1)[0]

        # Calculate average confidence for the dominant plate text
        matching_confs = [r.confidence for r in recent_results if r.normalized_text == best_text]
        avg_conf = float(np.mean(matching_confs)) if matching_confs else 0.0

        # Confidence boost: repeated consistent observations boost confidence up to 0.99
        boosted_conf = min(0.99, avg_conf + (best_count - 1) * 0.05)

        if best_count >= self.consensus_threshold and boosted_conf >= 0.70:
            # Confirmed consensus reached!
            stabilized = PlateInfo(
                raw_text=ocr_result.raw_text or best_text,
                normalized_text=best_text,
                confidence=round(boosted_conf, 2),
                status="CONFIRMED",
                observation_count=best_count,
                is_confirmed=True,
            )
            self._confirmed[track_id] = stabilized
            self._plate_registry[best_text] = track_id
            return stabilized

        # Inconsistent / noisy / unconfirmed frame:
        # If vehicle was previously confirmed, DO NOT immediately overwrite with noise!
        if track_id in self._confirmed:
            prev = self._confirmed[track_id]
            # If the new observation is different or uncertain, preserve the confirmed plate
            if ocr_result.status != "CONFIRMED" or ocr_result.normalized_text != prev.normalized_text:
                return prev

        # Not yet confirmed and no prior consensus
        status = "UNCERTAIN" if boosted_conf >= 0.40 else "UNKNOWN"
        return PlateInfo(
            raw_text=ocr_result.raw_text or best_text,
            normalized_text=best_text if status != "UNKNOWN" else None,
            confidence=round(boosted_conf, 2),
            status=status,
            observation_count=best_count,
            is_confirmed=False,
        )

    def find_previous_track_by_plate(self, plate_text: str) -> Optional[int]:
        """Look up if this registration was previously seen under an earlier track ID."""
        return self._plate_registry.get(plate_text)

    def clear(self) -> None:
        """Clear temporal buffers and plate registry."""
        self._history.clear()
        self._confirmed.clear()
        self._plate_registry.clear()
