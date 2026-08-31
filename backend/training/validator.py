"""Dataset inspection and integrity validation module."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional
from pydantic import BaseModel, Field

from backend.training.config import ID_TO_CLASS, INDIAN_VEHICLE_CLASSES


class ValidationStats(BaseModel):
    """Integrity and distribution statistics for a prepared dataset split."""

    total_images: int = 0
    total_labels: int = 0
    empty_label_files: int = 0
    unmatched_images: int = 0
    invalid_boxes: int = 0
    total_boxes: int = 0
    class_distribution: Dict[str, int] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)


class DatasetValidator:
    """Inspects and validates YOLO dataset directory structures and class distributions."""

    @classmethod
    def validate_split(
        cls,
        images_dir: Path,
        labels_dir: Path,
        split_name: str = "split",
    ) -> ValidationStats:
        """Validate images and label files in a split directory."""
        stats = ValidationStats()
        stats.class_distribution = {cname: 0 for cname in INDIAN_VEHICLE_CLASSES}

        if not images_dir.exists():
            stats.warnings.append(f"Images directory does not exist: {images_dir}")
            return stats

        image_files = sorted(
            [f for f in images_dir.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")]
        )
        stats.total_images = len(image_files)

        for img_path in image_files:
            lbl_path = labels_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                stats.unmatched_images += 1
                continue

            stats.total_labels += 1
            content = lbl_path.read_text(encoding="utf-8").strip()
            if not content:
                stats.empty_label_files += 1
                continue

            for line_idx, line in enumerate(content.splitlines()):
                parts = line.strip().split()
                if len(parts) != 5:
                    stats.invalid_boxes += 1
                    stats.warnings.append(f"{lbl_path.name}:line {line_idx + 1}: expected 5 elements, got {len(parts)}")
                    continue

                try:
                    cls_id = int(parts[0])
                    xc, yc, w, h = map(float, parts[1:])
                except ValueError:
                    stats.invalid_boxes += 1
                    stats.warnings.append(f"{lbl_path.name}:line {line_idx + 1}: unparseable numeric values")
                    continue

                # Range checks
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    stats.invalid_boxes += 1
                    stats.warnings.append(f"{lbl_path.name}: box out of [0, 1] range: {xc, yc, w, h}")
                    continue

                stats.total_boxes += 1
                cname = ID_TO_CLASS.get(cls_id, f"unknown_{cls_id}")
                stats.class_distribution[cname] = stats.class_distribution.get(cname, 0) + 1

        return stats

    @classmethod
    def render_ascii_summary(cls, stats: ValidationStats, title: str = "Dataset Validation Summary") -> str:
        """Format statistics into a human-readable ASCII table."""
        lines = [
            "=" * 70,
            f" {title}",
            "=" * 70,
            f"Total Images:           {stats.total_images}",
            f"Total Label Files:      {stats.total_labels}",
            f"Empty Label Files:      {stats.empty_label_files}",
            f"Unmatched Images:       {stats.unmatched_images}",
            f"Total Bounding Boxes:   {stats.total_boxes}",
            f"Invalid Bounding Boxes: {stats.invalid_boxes}",
            "-" * 70,
            "Class Distribution:",
        ]

        for cname in sorted(stats.class_distribution.keys()):
            count = stats.class_distribution[cname]
            pct = (count / stats.total_boxes * 100.0) if stats.total_boxes > 0 else 0.0
            lines.append(f"  {cname:<16}: {count:>5} ({pct:>5.1f}%)")

        if stats.warnings:
            lines.extend([
                "-" * 70,
                f"Warnings / Anomalies ({len(stats.warnings)} total):",
            ])
            for w in stats.warnings[:5]:
                lines.append(f"  [WARN] {w}")
            if len(stats.warnings) > 5:
                lines.append(f"  ... and {len(stats.warnings) - 5} more warnings.")

        lines.append("=" * 70)
        return "\n".join(lines)
