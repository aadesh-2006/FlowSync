"""Emergency vehicle perception and emergency light/beacon detection module.

Core Architectural Rule:
Emergency vehicle type alone MUST NOT grant emergency priority.
Priority is granted ONLY when:
    Emergency-capable vehicle detected (ambulance, police, fire_engine)
                 AND
    Designated emergency light detected as ON (with sufficient confidence and temporal confirmation)

If emergency light is OFF or UNKNOWN:
    The vehicle is treated as a NORMAL vehicle for traffic-priority purposes.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Set, Tuple
import numpy as np

from backend.models.perception import (
    DetectedVehicle,
    EmergencyInfo,
    EmergencyLightState,
    EmergencyVehicleType,
)

logger = logging.getLogger(__name__)

# Standard categories recognized as emergency-capable
EMERGENCY_CAPABLE_TYPES: Set[EmergencyVehicleType] = {
    "ambulance",
    "police",
    "fire_engine",
    "emergency_response",
}


class EmergencyVehicleClassifier:
    """Classifies whether a detected vehicle belongs to an emergency response category.

    Note on Indian Traffic Context & Pretrained Weights:
    Pretrained YOLOv8n (COCO) detects standard classes ('car', 'bus', 'truck').
    Differentiating Indian emergency vehicles (e.g. Force Motors 108 ambulances,
    PCR vans, fire tenders) requires a domain-specific fine-tuned model or secondary
    classifier. This class provides the decoupled classification interface and
    production extension point.
    """

    def __init__(self, confidence_threshold: float = 0.50) -> None:
        self.confidence_threshold = confidence_threshold

    def classify(
        self,
        base_class: str,
        crop: Optional[np.ndarray] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[EmergencyVehicleType, float, bool]:
        """Classify vehicle type and determine emergency capability.

        Args:
            base_class: Base YOLO category ('car', 'bus', 'truck').
            crop: Optional cropped image array of the vehicle.
            metadata: Optional domain attributes or tag from secondary classifier.

        Returns:
            Tuple of (EmergencyVehicleType, confidence, is_emergency_capable).
        """
        # Check metadata/secondary classification tags if supplied
        if metadata:
            etype = metadata.get("emergency_type")
            if etype in EMERGENCY_CAPABLE_TYPES:
                conf = float(metadata.get("type_confidence", 0.90))
                return etype, conf, True

        # Base vehicle types (car, bus, truck) without emergency markings are normal
        return "none", 0.0, False


class EmergencyLightDetector:
    """Detects whether an emergency beacon, strobe, or rooftop flasher is actively ON.

    Explicit 3-state output:
    - 'ON': Beacon is illuminated/flashing with confidence >= min_light_confidence.
    - 'OFF': Emergency vehicle light is confirmed unlit/inactive.
    - 'UNKNOWN': Ambiguous, occluded, or confidence < min_light_confidence.

    CRITICAL RULE: UNKNOWN state MUST NOT grant emergency priority.
    """

    def __init__(self, min_light_confidence: float = 0.60) -> None:
        self.min_light_confidence = min_light_confidence

    def detect_light_state(
        self,
        vehicle_type: EmergencyVehicleType,
        crop: Optional[np.ndarray] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[EmergencyLightState, float]:
        """Detect emergency light status and return explicit 3-state outcome.

        Args:
            vehicle_type: Classified vehicle type.
            crop: Vehicle image crop.
            metadata: Optional sensor signals or light classifier output.

        Returns:
            Tuple of (EmergencyLightState, confidence).
        """
        if vehicle_type not in EMERGENCY_CAPABLE_TYPES:
            return "OFF", 1.0

        if metadata:
            raw_state = metadata.get("light_state")
            raw_conf = float(metadata.get("light_confidence", 0.0))

            # Confidence filtering: High vehicle confidence + low light confidence -> UNKNOWN
            if raw_conf < self.min_light_confidence:
                return "UNKNOWN", raw_conf

            if raw_state == "ON":
                return "ON", raw_conf
            elif raw_state == "OFF":
                return "OFF", raw_conf

        return "UNKNOWN", 0.0


class EmergencyTemporalFilter:
    """Maintains multi-frame confirmation to prevent ON <-> OFF toggling from single-frame noise."""

    def __init__(
        self,
        confirmation_frames_on: int = 2,
        confirmation_frames_off: int = 3,
        window_size: int = 5,
    ) -> None:
        self.confirmation_frames_on = confirmation_frames_on
        self.confirmation_frames_off = confirmation_frames_off
        self.window_size = window_size
        self._track_history: Dict[int, Deque[EmergencyLightState]] = {}
        self._active_state: Dict[int, EmergencyLightState] = {}

    def filter_state(
        self,
        track_id: Optional[int],
        instant_state: EmergencyLightState,
    ) -> EmergencyLightState:
        """Filter instantaneous light detection over recent frames for a tracked vehicle.

        Args:
            track_id: Persistent vehicle ID from ByteTrack tracker.
            instant_state: Current instantaneous light detection ('ON', 'OFF', 'UNKNOWN').

        Returns:
            Temporally confirmed EmergencyLightState.
        """
        if track_id is None:
            # Un-tracked detection: cannot apply temporal smoothing
            return instant_state

        if track_id not in self._track_history:
            self._track_history[track_id] = deque(maxlen=self.window_size)

        history = self._track_history[track_id]
        history.append(instant_state)

        # Count recent confirmed states
        recent_list = list(history)
        recent_on_count = sum(1 for s in recent_list[-self.confirmation_frames_on :] if s == "ON")
        recent_off_count = sum(1 for s in recent_list[-self.confirmation_frames_off :] if s == "OFF")

        if recent_on_count >= self.confirmation_frames_on:
            self._active_state[track_id] = "ON"
            return "ON"

        if recent_off_count >= self.confirmation_frames_off:
            self._active_state[track_id] = "OFF"
            return "OFF"

        if instant_state == "UNKNOWN" and track_id not in self._active_state:
            return "UNKNOWN"

        # Latch to previously confirmed state if single noisy frame occurs
        return self._active_state.get(track_id, instant_state)

    def clear(self) -> None:
        """Clear temporal tracking histories."""
        self._track_history.clear()
        self._active_state.clear()


class EmergencyPerceptionModule:
    """Unified module combining vehicle classification, light detection, and temporal filtering."""

    def __init__(
        self,
        classifier: Optional[EmergencyVehicleClassifier] = None,
        light_detector: Optional[EmergencyLightDetector] = None,
        temporal_filter: Optional[EmergencyTemporalFilter] = None,
        min_vehicle_confidence: float = 0.50,
        min_light_confidence: float = 0.60,
    ) -> None:
        self.classifier = classifier or EmergencyVehicleClassifier(confidence_threshold=min_vehicle_confidence)
        self.light_detector = light_detector or EmergencyLightDetector(min_light_confidence=min_light_confidence)
        self.temporal_filter = temporal_filter or EmergencyTemporalFilter()
        self.min_vehicle_confidence = min_vehicle_confidence
        self.min_light_confidence = min_light_confidence

    def evaluate_vehicle(
        self,
        base_class: str,
        vehicle_confidence: float,
        crop: Optional[np.ndarray] = None,
        track_id: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> EmergencyInfo:
        """Evaluate a detected vehicle and produce a verified EmergencyInfo contract.

        Core Logic:
        1. Classify vehicle type.
        2. If not emergency-capable, return normal status.
        3. Detect light state and confidence.
        4. Apply confidence gate: If light confidence < threshold, state is UNKNOWN.
        5. Apply temporal confirmation across tracked frames.
        6. Set is_emergency_active = True ONLY IF capable AND light is confirmed ON.
        """
        # Step 1: Vehicle type classification
        vtype, vconf, is_capable = self.classifier.classify(
            base_class=base_class,
            crop=crop,
            metadata=metadata,
        )

        if not is_capable or vconf < self.min_vehicle_confidence:
            return EmergencyInfo(
                vehicle_type="none",
                is_emergency_capable=False,
                light_state="OFF",
                vehicle_confidence=vconf,
                light_confidence=0.0,
                is_emergency_active=False,
                status_reason="Normal civilian vehicle.",
            )

        # Step 2: Emergency light detection
        raw_light_state, light_conf = self.light_detector.detect_light_state(
            vehicle_type=vtype,
            crop=crop,
            metadata=metadata,
        )

        # Step 3: Confidence filtering
        if light_conf < self.min_light_confidence:
            confirmed_light = "UNKNOWN"
            reason = f"Light detection confidence ({light_conf:.2f}) is below threshold ({self.min_light_confidence:.2f}). Status UNKNOWN."
        else:
            # Step 4: Temporal confirmation filter across tracked frames
            confirmed_light = self.temporal_filter.filter_state(
                track_id=track_id,
                instant_state=raw_light_state,
            )
            reason = f"{vtype.upper()} with light {confirmed_light}."

        # Step 5: Active emergency decision
        # ONLY active if capable AND light confirmed ON
        is_active = is_capable and (confirmed_light == "ON")

        if is_capable and confirmed_light == "OFF":
            reason = f"{vtype.upper()} detected with light OFF. Operating in normal civilian mode (no emergency priority)."
        elif is_capable and confirmed_light == "UNKNOWN":
            reason = f"{vtype.upper()} detected but light state is UNKNOWN. Priority withheld for safety."

        return EmergencyInfo(
            vehicle_type=vtype,
            is_emergency_capable=True,
            light_state=confirmed_light,
            vehicle_confidence=vconf,
            light_confidence=light_conf,
            is_emergency_active=is_active,
            status_reason=reason,
        )

    def process_detections(
        self,
        detections: List[DetectedVehicle],
        frame: Optional[np.ndarray] = None,
        metadata_map: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> Tuple[List[DetectedVehicle], bool, List[EmergencyInfo]]:
        """Process a list of detections and attach EmergencyInfo to each vehicle.

        Returns:
            Tuple of (updated_detections, has_emergency, active_emergency_list).
        """
        has_emergency = False
        emergency_list: List[EmergencyInfo] = []

        for det in detections:
            meta = metadata_map.get(det.track_id) if (metadata_map and det.track_id is not None) else None
            einfo = self.evaluate_vehicle(
                base_class=det.class_name,
                vehicle_confidence=det.confidence,
                track_id=det.track_id,
                metadata=meta,
            )
            det.emergency = einfo

            if einfo.is_emergency_capable:
                emergency_list.append(einfo)
                if einfo.is_emergency_active:
                    has_emergency = True

        return detections, has_emergency, emergency_list

    def reset(self) -> None:
        """Reset temporal filters."""
        self.temporal_filter.clear()
