"""
Exact pixel-level and boundary segmentation metric implementations matching
Equations (4)-(8) of the manuscript:
  - Mean Intersection over Union (mIoU)
  - Mean Dice / F1-Score
  - Mean Pixel Accuracy
  - Mean Boundary IoU (elliptical morphological band, dilation_ratio=0.02)
  - Mean Absolute & Signed Area Error (%)
All metrics are computed on per-image binary union masks at native image
resolution (H x W) and aggregated as the unweighted arithmetic mean across
all N evaluation images.
"""

import os
import re
import cv2
import numpy as np


def extract_mission_name(filename: str) -> str:
    """Parse UAV flight mission/video identifier from a Roboflow-exported filename."""
    base = filename.split(".rf.")[0]
    return re.split(r"_mp4-|_jpg", base)[0]


def yolo_polygon_to_mask(label_path: str, width: int, height: int) -> np.ndarray:
    """Rasterize normalized YOLO segmentation polygon annotations into a binary mask (0/1)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    if not os.path.exists(label_path):
        return mask

    with open(label_path, "r", encoding="utf-8") as fh:
        for line in fh:
            values = line.strip().split()
            if len(values) < 7:
                continue
            coords = np.array(values[1:], dtype=float)
            if len(coords) % 2 != 0:
                coords = coords[:-1]
            polygon = coords.reshape(-1, 2)
            polygon[:, 0] *= width
            polygon[:, 1] *= height
            polygon = np.round(polygon).astype(np.int32)
            cv2.fillPoly(mask, [polygon], 1)

    return mask


def get_boundary(mask: np.ndarray, dilation_ratio: float = 0.02) -> np.ndarray:
    """
    Extract morphological boundary band around a binary mask.
    Band half-width d = max(1, round(dilation_ratio * sqrt(H^2 + W^2)))
    using an elliptical structuring element of diameter (2d + 1).
    """
    mask_u8 = mask.astype(np.uint8)
    h, w = mask_u8.shape
    dilation = max(1, int(round(dilation_ratio * np.sqrt(h**2 + w**2))))
    kernel_size = dilation * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    dilated = cv2.dilate(mask_u8, kernel)
    eroded = cv2.erode(mask_u8, kernel)
    return (dilated - eroded).astype(bool)


def boundary_iou(gt: np.ndarray, pred: np.ndarray, dilation_ratio: float = 0.02) -> float:
    """Compute Boundary IoU between ground-truth and predicted binary masks."""
    gt_b = get_boundary(gt, dilation_ratio=dilation_ratio)
    pred_b = get_boundary(pred, dilation_ratio=dilation_ratio)
    intersection = np.logical_and(gt_b, pred_b).sum()
    union = np.logical_or(gt_b, pred_b).sum()
    return 1.0 if union == 0 else float(intersection / union)


def calculate_metrics(gt: np.ndarray, pred: np.ndarray):
    """
    Compute per-image IoU, Dice/F1, Pixel Accuracy, Absolute Area Error (%),
    Signed Area Error (%), gt_pixels, and pred_pixels.
    """
    gt_b = gt.astype(bool)
    pred_b = pred.astype(bool)

    tp = int(np.logical_and(gt_b, pred_b).sum())
    fp = int(np.logical_and(~gt_b, pred_b).sum())
    fn = int(np.logical_and(gt_b, ~pred_b).sum())
    tn = int(np.logical_and(~gt_b, ~pred_b).sum())

    union = tp + fp + fn
    iou = float(tp / union) if union > 0 else 1.0

    denom = 2 * tp + fp + fn
    dice = float((2 * tp) / denom) if denom > 0 else 1.0

    total = tp + tn + fp + fn
    pixel_acc = float((tp + tn) / total) if total > 0 else 1.0

    gt_area = int(gt_b.sum())
    pred_area = int(pred_b.sum())
    if gt_area > 0:
        signed_area_err = float((pred_area - gt_area) / gt_area * 100.0)
        abs_area_err = abs(signed_area_err)
    else:
        signed_area_err = 0.0 if pred_area == 0 else 100.0
        abs_area_err = abs(signed_area_err)

    return iou, dice, pixel_acc, abs_area_err, signed_area_err, gt_area, pred_area
