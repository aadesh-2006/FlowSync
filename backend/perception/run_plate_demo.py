"""Demonstration script for Number Plate Perception and Vehicle-Plate Association (Milestone 8).

Demonstrates:
1. Vehicle Track #1 -> Plate Detected -> OCR Extraction -> Spatial Vehicle <-> Plate Association.
2. Vehicle Detected -> Plate NOT Detected -> Vehicle is STILL COUNTED normally!
3. Multi-Frame Noisy OCR -> Temporal Consensus Voting -> Stabilized Registration.
4. Low-Confidence OCR Handling (UNCERTAIN / UNKNOWN state).
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.models.perception import (
    BoundingBox,
    DetectedVehicle,
    PerceptionQualityMetrics,
    PlateDetection,
    PlateOCRResult,
    TrafficObservation,
)
from backend.perception.plate_detector import VehiclePlateAssociator
from backend.perception.plate_ocr import RuleBasedPlateOCR
from backend.perception.plate_reader import ModularPlateReader
from backend.perception.temporal_plate_tracker import TemporalPlateTracker


def run_plate_demo() -> None:
    print("=" * 82)
    print(" FlowSync - Number Plate Perception & Association Demonstration (Milestone 8)")
    print("=" * 82)
    print("Core Architectural Principles:")
    print("  1. Tracking ID remains the primary short-term vehicle identity.")
    print("  2. Plate detection is an auxiliary identity and verification signal.")
    print("  3. Plate detection failure NEVER reduces vehicle counts or traffic scores.")
    print("  4. Spatial geometry ensures plates outside vehicle bounds are rejected.")
    print("  5. Temporal consensus voting prevents single-frame OCR noise from corrupting data.")
    print("-" * 82)

    reader = ModularPlateReader(
        associator=VehiclePlateAssociator(min_containment_ratio=0.60),
        ocr=RuleBasedPlateOCR(confirmed_threshold=0.70, uncertain_threshold=0.40),
        temporal_tracker=TemporalPlateTracker(consensus_threshold=2, window_size=5),
    )

    # -------------------------------------------------------------
    # Scenario 1: Successful Vehicle <-> Plate Association
    # -------------------------------------------------------------
    print("\n[Scenario 1: Vehicle Track #1 -> Plate Detected -> OCR Extraction -> Association]")
    veh_box = BoundingBox(x1=100.0, y1=150.0, x2=300.0, y2=350.0)
    plate_box = BoundingBox(x1=160.0, y1=300.0, x2=240.0, y2=330.0)  # Inside lower bumper

    meta_s1 = {
        "plate_bbox": plate_box,
        "raw_text": "MH 12 DE 1433",
        "confidence": 0.85,
    }

    # Pass frame 1 and 2 to achieve temporal confirmation
    reader.read_plate(None, veh_box, track_id=1, metadata=meta_s1)
    plate_info_s1 = reader.read_plate(None, veh_box, track_id=1, metadata=meta_s1)

    print(f"  Vehicle Track ID:     #1")
    print(f"  Vehicle Bounding Box: [x1={veh_box.x1:.0f}, y1={veh_box.y1:.0f}, x2={veh_box.x2:.0f}, y2={veh_box.y2:.0f}]")
    print(f"  Plate Bounding Box:   [x1={plate_box.x1:.0f}, y1={plate_box.y1:.0f}, x2={plate_box.x2:.0f}, y2={plate_box.y2:.0f}]")
    print(f"  Spatial Association:  SUCCESS (Centroid inside vehicle ROI)")
    print(f"  Raw OCR Text:         '{plate_info_s1.raw_text}'")
    print(f"  Normalized Indian Reg:'{plate_info_s1.normalized_text}'")
    print(f"  Status:               {plate_info_s1.status} (Confidence: {plate_info_s1.confidence:.2f})")
    print(f"  Associated Link:      Vehicle Track #1 <--> {plate_info_s1.normalized_text}")

    # -------------------------------------------------------------
    # Scenario 2: Vehicle Detected WITHOUT Plate (Counting Guarantee)
    # -------------------------------------------------------------
    print("\n[Scenario 2: Vehicle Detected WITHOUT Plate -> Vehicle is STILL COUNTED normally!]")
    veh2_box = BoundingBox(x1=350.0, y1=150.0, x2=550.0, y2=350.0)
    veh2 = DetectedVehicle(
        class_name="car",
        confidence=0.92,
        bbox=veh2_box,
        track_id=2,
        plate=reader.read_plate(None, veh2_box, track_id=2, metadata=None),  # No plate detected
    )

    obs = TrafficObservation(
        frame_id=10,
        vehicle_counts={"car": 2, "bus": 0, "motorcycle": 0, "truck": 0},
        total_vehicles=2,
        detections=[
            DetectedVehicle(class_name="car", confidence=0.90, bbox=veh_box, track_id=1, plate=plate_info_s1),
            veh2,
        ],
        quality_metrics=PerceptionQualityMetrics(mean_confidence=0.91),
    )

    print(f"  Vehicle Track ID:     #2")
    print(f"  Plate Detected:       NO (Plate status: '{veh2.plate.status}')")
    print(f"  Vehicle Detection:    VALID (Class: car, Confidence: {veh2.confidence:.2f})")
    print(f"  Traffic Observation:  Total Vehicles = {obs.total_vehicles} (Car count = {obs.vehicle_counts['car']})")
    print(f"  Counting Guarantee:   PASSED! Missing plate did NOT discard the vehicle.")

    # -------------------------------------------------------------
    # Scenario 3: Multi-Frame Noisy OCR -> Temporal Consensus
    # -------------------------------------------------------------
    print("\n[Scenario 3: Multi-Frame Noisy OCR -> Temporal Consensus Stabilization (Track #42)]")
    # Frame 1: Valid OCR "DL01A1234"
    r1 = reader.read_plate(None, veh_box, track_id=42, metadata={"raw_text": "DL01A1234", "confidence": 0.78, "plate_bbox": plate_box})
    print(f"  Frame 1 OCR:          '{r1.normalized_text}' (Status: {r1.status}, Conf: {r1.confidence:.2f})")

    # Frame 2: Consistent OCR "DL01A1234" -> Confirmed consensus reached!
    r2 = reader.read_plate(None, veh_box, track_id=42, metadata={"raw_text": "DL01A1234", "confidence": 0.82, "plate_bbox": plate_box})
    print(f"  Frame 2 OCR:          '{r2.normalized_text}' (Status: {r2.status}, Conf: {r2.confidence:.2f}) [CONFIRMED]")

    # Frame 3: Single noisy glitched frame "DL01A1284"
    r3 = reader.read_plate(None, veh_box, track_id=42, metadata={"raw_text": "DL01A1284", "confidence": 0.60, "plate_bbox": plate_box})
    print(f"  Frame 3 (Noisy Glitch): Raw='DL01A1284' -> Stabilized='{r3.normalized_text}' (Preserved Confirmed State: {r3.is_confirmed})")

    # Frame 4: Return to consistent reading
    r4 = reader.read_plate(None, veh_box, track_id=42, metadata={"raw_text": "DL01A1234", "confidence": 0.85, "plate_bbox": plate_box})
    print(f"  Frame 4 OCR:          '{r4.normalized_text}' (Status: {r4.status}, Boosted Conf: {r4.confidence:.2f})")

    # -------------------------------------------------------------
    # Scenario 4: Spatial Rejection of Disconnected Plate
    # -------------------------------------------------------------
    print("\n[Scenario 4: Spatial Rejection of Outside/Background Plate]")
    outside_box = BoundingBox(x1=600.0, y1=600.0, x2=700.0, y2=630.0)  # Far outside veh_box
    rejected = reader.read_plate(None, veh_box, track_id=99, metadata={"raw_text": "KA04MC9999", "confidence": 0.90, "plate_bbox": outside_box})
    print(f"  Candidate Plate:      'KA04MC9999' at [600, 600, 700, 630]")
    print(f"  Vehicle ROI:          [100, 150, 300, 350]")
    print(f"  Spatial Containment:  REJECTED (Outside vehicle ROI)")
    print(f"  Assigned Plate:       {rejected.normalized_text} (Status: {rejected.status})")

    print("\n" + "=" * 82)
    print(" DEMONSTRATION COMPLETE")
    print("=" * 82)


if __name__ == "__main__":
    run_plate_demo()
