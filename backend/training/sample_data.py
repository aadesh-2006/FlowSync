"""Creates a small, reproducible Indian traffic dataset subset for pipeline verification."""

from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple

from backend.training.config import CLASS_TO_ID


def generate_sample_indian_dataset(base_dir: Path) -> Tuple[Path, Path]:
    """Generate a small controlled Indian traffic sample dataset for training pipeline verification.

    Creates realistic synthetic frames with typical Indian road vehicle shapes:
    - cars
    - motorcycles / two-wheelers
    - buses
    - trucks
    - auto-rickshaws (distinct three-wheeler silhouette)

    Organized with scene prefixes ('scene01', 'scene02', 'scene03') to verify scene-level isolation.
    """
    raw_images_dir = base_dir / "raw_images"
    raw_labels_dir = base_dir / "raw_labels"
    raw_images_dir.mkdir(parents=True, exist_ok=True)
    raw_labels_dir.mkdir(parents=True, exist_ok=True)

    # 6 frames across 3 distinct scenes
    scenes_data = [
        # Scene 1: Urban junction (cars, auto-rickshaws, motorcycles)
        ("scene01_001.jpg", [
            (CLASS_TO_ID["car"], 0.35, 0.60, 0.20, 0.15),
            (CLASS_TO_ID["auto-rickshaw"], 0.65, 0.65, 0.14, 0.18),
            (CLASS_TO_ID["motorcycle"], 0.85, 0.70, 0.08, 0.12),
        ]),
        ("scene01_002.jpg", [
            (CLASS_TO_ID["car"], 0.38, 0.58, 0.20, 0.15),
            (CLASS_TO_ID["auto-rickshaw"], 0.62, 0.62, 0.14, 0.18),
        ]),
        # Scene 2: Highway corridor (bus, trucks, cars)
        ("scene02_001.jpg", [
            (CLASS_TO_ID["bus"], 0.40, 0.50, 0.25, 0.35),
            (CLASS_TO_ID["truck"], 0.75, 0.45, 0.22, 0.32),
            (CLASS_TO_ID["car"], 0.15, 0.75, 0.18, 0.12),
        ]),
        ("scene02_002.jpg", [
            (CLASS_TO_ID["bus"], 0.42, 0.52, 0.25, 0.35),
            (CLASS_TO_ID["truck"], 0.72, 0.48, 0.22, 0.32),
        ]),
        # Scene 3: Mixed city arterial (auto-rickshaws, buses, motorcycles)
        ("scene03_001.jpg", [
            (CLASS_TO_ID["auto-rickshaw"], 0.25, 0.65, 0.15, 0.18),
            (CLASS_TO_ID["bus"], 0.60, 0.45, 0.28, 0.35),
            (CLASS_TO_ID["motorcycle"], 0.10, 0.72, 0.08, 0.12),
        ]),
        ("scene03_002.jpg", [
            (CLASS_TO_ID["auto-rickshaw"], 0.30, 0.63, 0.15, 0.18),
            (CLASS_TO_ID["car"], 0.75, 0.70, 0.20, 0.14),
        ]),
    ]

    for fname, bboxes in scenes_data:
        img_path = raw_images_dir / fname
        lbl_path = raw_labels_dir / f"{Path(fname).stem}.txt"

        # Generate textured roadway image (640x480)
        img = np.full((480, 640, 3), 90, dtype=np.uint8)
        # Road surface
        cv2.rectangle(img, (0, 180), (640, 480), (60, 60, 60), -1)
        # Road divider markings
        for x in range(20, 640, 80):
            cv2.rectangle(img, (x, 320), (x + 40, 325), (220, 220, 220), -1)

        # Draw vehicle silhouettes
        for cid, xc, yc, w, h in bboxes:
            x1 = int((xc - w / 2) * 640)
            y1 = int((yc - h / 2) * 480)
            x2 = int((xc + w / 2) * 640)
            y2 = int((yc + h / 2) * 480)

            # Different color for different vehicle types
            color = (
                (40, 40, 200) if cid == CLASS_TO_ID["car"]
                else (0, 200, 200) if cid == CLASS_TO_ID["auto-rickshaw"]
                else (200, 100, 0) if cid == CLASS_TO_ID["bus"]
                else (50, 150, 50) if cid == CLASS_TO_ID["truck"]
                else (180, 50, 180)
            )
            cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), 2)

        cv2.imwrite(str(img_path), img)

        # Write label file
        lines = [f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for cid, xc, yc, w, h in bboxes]
        lbl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return raw_images_dir, raw_labels_dir
