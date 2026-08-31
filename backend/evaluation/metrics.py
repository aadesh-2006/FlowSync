"""Core metric calculations for detection, OCR, and emergency classification."""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from backend.models.perception import BoundingBox, EmergencyInfo
from backend.evaluation.schemas import (
    ClassMetric,
    DetectionMetrics,
    EmergencyMetrics,
    GroundTruthBox,
    GroundTruthEmergency,
    PlateMetrics,
)


def compute_iou(box1: BoundingBox, box2: BoundingBox) -> float:
    """Calculate Intersection over Union (IoU) between two bounding boxes."""
    if box1.area <= 0.0 or box2.area <= 0.0:
        return 0.0

    ix1 = max(box1.x1, box2.x1)
    iy1 = max(box1.y1, box2.y1)
    ix2 = min(box1.x2, box2.x2)
    iy2 = min(box1.y2, box2.y2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    intersection = iw * ih

    union = box1.area + box2.area - intersection
    return intersection / union if union > 0.0 else 0.0


def compute_precision_recall_f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    """Calculate standard precision, recall, and harmonic F1 score."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    return round(precision, 4), round(recall, 4), round(f1, 4)


def match_detections_single_image(
    predictions: List[Tuple[BoundingBox, str, float]],
    ground_truths: List[GroundTruthBox],
    iou_threshold: float = 0.50,
) -> Dict[str, Tuple[int, int, int]]:
    """Match predicted boxes to ground truth boxes for a single image.

    Args:
        predictions: List of (bbox, class_name, confidence).
        ground_truths: List of GroundTruthBox.
        iou_threshold: Minimum IoU overlap to count as True Positive.

    Returns:
        Dict mapping class_name -> (tp, fp, fn).
    """
    # Group by class
    all_classes: Set[str] = {p[1] for p in predictions} | {gt.class_name for gt in ground_truths}
    class_results: Dict[str, Tuple[int, int, int]] = {}

    for cname in all_classes:
        preds = [p for p in predictions if p[1] == cname]
        gts = [gt for gt in ground_truths if gt.class_name == cname]

        # Sort predictions by confidence descending
        preds.sort(key=lambda x: x[2], reverse=True)

        matched_gt: Set[int] = set()
        tp = 0
        fp = 0

        for p_box, _, _ in preds:
            best_iou = 0.0
            best_gt_idx = -1

            for gt_idx, gt in enumerate(gts):
                if gt_idx in matched_gt:
                    continue
                iou = compute_iou(p_box, gt.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx

            if best_iou >= iou_threshold and best_gt_idx >= 0:
                tp += 1
                matched_gt.add(best_gt_idx)
            else:
                fp += 1

        fn = len(gts) - len(matched_gt)
        class_results[cname] = (tp, fp, fn)

    return class_results


def evaluate_detections(
    predictions_by_sample: List[List[Tuple[BoundingBox, str, float]]],
    ground_truth_by_sample: List[List[GroundTruthBox]],
    iou_threshold: float = 0.50,
) -> DetectionMetrics:
    """Aggregate detection metrics across all evaluation samples."""
    total_class_counts: Dict[str, List[int]] = {}  # cname -> [tp, fp, fn, gt_count]

    for preds, gts in zip(predictions_by_sample, ground_truth_by_sample):
        sample_res = match_detections_single_image(preds, gts, iou_threshold=iou_threshold)

        for cname, (tp, fp, fn) in sample_res.items():
            if cname not in total_class_counts:
                total_class_counts[cname] = [0, 0, 0, 0]
            total_class_counts[cname][0] += tp
            total_class_counts[cname][1] += fp
            total_class_counts[cname][2] += fn

        # Track GT totals
        for gt in gts:
            if gt.class_name in total_class_counts:
                total_class_counts[gt.class_name][3] += 1

    per_class: Dict[str, ClassMetric] = {}
    tot_tp = 0
    tot_fp = 0
    tot_fn = 0

    for cname, (tp, fp, fn, gt_cnt) in total_class_counts.items():
        prec, rec, f1 = compute_precision_recall_f1(tp, fp, fn)
        per_class[cname] = ClassMetric(
            class_name=cname,
            precision=prec,
            recall=rec,
            f1=f1,
            tp=tp,
            fp=fp,
            fn=fn,
            gt_count=gt_cnt,
        )
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn

    agg_prec, agg_rec, agg_f1 = compute_precision_recall_f1(tot_tp, tot_fp, tot_fn)

    return DetectionMetrics(
        evaluated=True,
        precision=agg_prec,
        recall=agg_rec,
        f1=agg_f1,
        total_tp=tot_tp,
        total_fp=tot_fp,
        total_fn=tot_fn,
        per_class=per_class,
        status_note=f"Evaluated with IoU threshold {iou_threshold:.2f}",
    )


# --- OCR Metrics ---

def levenshtein_distance(s1: str, s2: str) -> int:
    """Calculate Levenshtein edit distance between two strings."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    previous_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def compute_ocr_exact_match(predictions: List[Optional[str]], ground_truths: List[Optional[str]]) -> float:
    """Proportion of exact-match string equalities."""
    if not ground_truths:
        return 0.0
    matches = sum(1 for p, g in zip(predictions, ground_truths) if p is not None and g is not None and p == g)
    return round(matches / len(ground_truths), 4)


def compute_character_accuracy(pred: Optional[str], gt: Optional[str]) -> float:
    """Character-level similarity based on normalized edit distance."""
    if not gt and not pred:
        return 1.0
    if not gt or not pred:
        return 0.0
    dist = levenshtein_distance(pred, gt)
    max_len = max(len(pred), len(gt))
    return round(max(0.0, 1.0 - (dist / max_len)), 4) if max_len > 0 else 1.0


# --- Emergency Evaluation Metrics ---

def evaluate_emergency_predictions(
    predictions: List[EmergencyInfo],
    ground_truths: List[GroundTruthEmergency],
) -> EmergencyMetrics:
    """Evaluate vehicle type recognition, beacon light state, and final emergency decision."""
    if not ground_truths:
        return EmergencyMetrics(evaluated=False, status_note="NOT EVALUATED (No emergency ground truth)")

    total = len(ground_truths)
    type_matches = 0
    light_matches = 0

    tp = 0
    fp = 0
    fn = 0

    for p, gt in zip(predictions, ground_truths):
        if p.vehicle_type.lower() == gt.vehicle_type.lower():
            type_matches += 1
        if p.light_state.upper() == gt.light_state.upper():
            light_matches += 1

        pred_active = p.is_emergency_active
        gt_active = gt.is_emergency_active

        if pred_active and gt_active:
            tp += 1
        elif pred_active and not gt_active:
            fp += 1
        elif not pred_active and gt_active:
            fn += 1

    type_acc = round(type_matches / total, 4)
    light_acc = round(light_matches / total, 4)
    prec, rec, f1 = compute_precision_recall_f1(tp, fp, fn)

    return EmergencyMetrics(
        evaluated=True,
        type_accuracy=type_acc,
        light_state_accuracy=light_acc,
        decision_precision=prec,
        decision_recall=rec,
        decision_f1=f1,
        status_note="Emergency perception successfully evaluated against ground truth",
    )
