"""Annotation converter transforming raw bounding boxes into standardized YOLO format."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from backend.training.config import CLASS_TO_ID, map_raw_class_to_target

logger = logging.getLogger(__name__)


class AnnotationConverter:
    """Converts and validates bounding box annotations into normalized YOLO format:

    <class_id> <x_center> <y_center> <width> <height>
    """

    @staticmethod
    def validate_coordinates(
        xmin: float,
        ymin: float,
        xmax: float,
        ymax: float,
        img_width: int,
        img_height: int,
    ) -> Tuple[bool, str]:
        """Verify that bounding box coordinates are well-formed and within image bounds."""
        if img_width <= 0 or img_height <= 0:
            return False, f"Invalid image dimensions: {img_width}x{img_height}"

        if xmin < 0 or ymin < 0:
            return False, f"Negative coordinates detected: xmin={xmin}, ymin={ymin}"

        if xmax <= xmin or ymax <= ymin:
            return False, f"Degenerate box: width={xmax - xmin}, height={ymax - ymin}"

        if xmax > img_width * 1.05 or ymax > img_height * 1.05:
            return False, f"Coordinates exceed image bounds: xmax={xmax} > {img_width}, ymax={ymax} > {img_height}"

        return True, "Valid"

    @classmethod
    def to_yolo_bbox(
        cls,
        xmin: float,
        ymin: float,
        xmax: float,
        ymax: float,
        img_width: int,
        img_height: int,
    ) -> Tuple[float, float, float, float]:
        """Convert pixel coordinates to normalized YOLO format clamped to [0.0, 1.0]."""
        # Clamp to bounds
        cx1 = max(0.0, min(float(xmin), float(img_width)))
        cy1 = max(0.0, min(float(ymin), float(img_height)))
        cx2 = max(0.0, min(float(xmax), float(img_width)))
        cy2 = max(0.0, min(float(ymax), float(img_height)))

        box_w = cx2 - cx1
        box_h = cy2 - cy1

        x_center = (cx1 + (box_w / 2.0)) / img_width
        y_center = (cy1 + (box_h / 2.0)) / img_height
        norm_w = box_w / img_width
        norm_h = box_h / img_height

        return (
            round(max(0.0, min(1.0, x_center)), 6),
            round(max(0.0, min(1.0, y_center)), 6),
            round(max(0.0, min(1.0, norm_w)), 6),
            round(max(0.0, min(1.0, norm_h)), 6),
        )

    @classmethod
    def parse_voc_xml(
        cls,
        xml_string_or_path: str | Path,
    ) -> Tuple[int, int, List[Tuple[int, float, float, float, float]], List[str]]:
        """Parse Pascal VOC / IDD XML annotation file.

        Returns:
            Tuple of (img_width, img_height, valid_yolo_boxes, warnings).
        """
        warnings: List[str] = []
        yolo_boxes: List[Tuple[int, float, float, float, float]] = []

        try:
            if isinstance(xml_string_or_path, Path) or (isinstance(xml_string_or_path, str) and "\n" not in xml_string_or_path and Path(xml_string_or_path).exists()):
                tree = ET.parse(xml_string_or_path)
                root = tree.getroot()
            else:
                root = ET.fromstring(xml_string_or_path)
        except Exception as err:
            warnings.append(f"XML parse error: {err}")
            return 0, 0, [], warnings

        # Extract size
        size_node = root.find("size")
        if size_node is None:
            warnings.append("Missing <size> node in XML")
            return 0, 0, [], warnings

        try:
            width = int(float(size_node.findtext("width", "0")))
            height = int(float(size_node.findtext("height", "0")))
        except ValueError:
            warnings.append("Corrupt width/height values in XML")
            return 0, 0, [], warnings

        if width <= 0 or height <= 0:
            warnings.append(f"Non-positive image dimensions: {width}x{height}")
            return width, height, [], warnings

        # Extract objects
        for obj in root.findall("object"):
            raw_name = obj.findtext("name", "")
            target_class = map_raw_class_to_target(raw_name)

            if target_class is None:
                # Class is outside our taxonomy (e.g. pedestrian, traffic sign)
                continue

            class_id = CLASS_TO_ID[target_class]
            bndbox = obj.find("bndbox")
            if bndbox is None:
                warnings.append(f"Missing <bndbox> for object {raw_name}")
                continue

            try:
                xmin = float(bndbox.findtext("xmin", "0"))
                ymin = float(bndbox.findtext("ymin", "0"))
                xmax = float(bndbox.findtext("xmax", "0"))
                ymax = float(bndbox.findtext("ymax", "0"))
            except ValueError:
                warnings.append(f"Corrupt coordinates for object {raw_name}")
                continue

            valid, reason = cls.validate_coordinates(xmin, ymin, xmax, ymax, width, height)
            if not valid:
                warnings.append(f"Rejected invalid bbox for {raw_name}: {reason}")
                continue

            yolo_box = cls.to_yolo_bbox(xmin, ymin, xmax, ymax, width, height)
            yolo_boxes.append((class_id, *yolo_box))

        return width, height, yolo_boxes, warnings
