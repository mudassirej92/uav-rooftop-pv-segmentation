"""
Evaluation script computing:
  1. Ultralytics instance-level metrics & confusion matrices on val and test splits.
  2. Pixel-level metrics (mIoU, Dice, Pixel Accuracy, Boundary IoU, Area Error %).
  3. Optional confidence-threshold and inference-resolution sweep (Table 7, Fig. 6).
  4. Optional 300 DPI qualitative TP/FP/FN error-map grid (Fig. 7).
"""

import argparse
import os
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

from metrics import boundary_iou, calculate_metrics, extract_mission_name, yolo_polygon_to_mask


def evaluate_pixel_metrics(model, img_dir: str, lbl_dir: str, imgsz: int = 640, conf: float = 0.50) -> pd.DataFrame:
    rows = []
    image_files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    for image_file in image_files:
        image_path = os.path.join(img_dir, image_file)
        label_path = os.path.join(lbl_dir, os.path.splitext(image_file)[0] + ".txt")
        image = cv2.imread(image_path)
        if image is None:
            continue
        h, w = image.shape[:2]
        gt_mask = yolo_polygon_to_mask(label_path, w, h)

        t0 = time.perf_counter()
        pred = model.predict(image_path, imgsz=imgsz, conf=conf, verbose=False)[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        pred_mask = np.zeros((h, w), dtype=np.uint8)
        n_instances = 0
        if pred.masks is not None:
            masks = pred.masks.data.cpu().numpy()
            n_instances = len(masks)
            for m in masks:
                m_resized = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                pred_mask[m_resized > 0.5] = 1

        iou, dice, pix_acc, abs_ae, signed_ae, gt_px, pred_px = calculate_metrics(gt_mask, pred_mask)
        b_iou = boundary_iou(gt_mask, pred_mask)

        rows.append(
            {
                "image": image_file,
                "mission": extract_mission_name(image_file),
                "n_pred_instances": n_instances,
                "gt_pixels": gt_px,
                "pred_pixels": pred_px,
                "IoU": iou,
                "Dice": dice,
                "Pixel_Accuracy": pix_acc,
                "Boundary_IoU": b_iou,
                "Area_Error_%": abs_ae,
                "Signed_Area_Error_%": signed_ae,
                "Latency_ms": latency_ms,
            }
        )
    return pd.DataFrame(rows)


def save_qualitative_error_maps(model, df: pd.DataFrame, img_dir: str, lbl_dir: str, out_path: str, imgsz: int, conf: float):
    rep_images, seen = [], set()
    for _, row in df.sort_values("mission").iterrows():
        tag = row["mission"].split("-")[0]
        if tag not in seen and len(rep_images) < 4:
            seen.add(tag)
            rep_images.append(row["image"])
    for fname in df["image"].tolist():
        if fname not in rep_images and len(rep_images) < 4:
            rep_images.append(fname)

    fig, axes = plt.subplots(len(rep_images), 4, figsize=(16, 3.6 * len(rep_images)), dpi=300)
    if len(rep_images) == 1:
        axes = np.expand_dims(axes, axis=0)
    titles = ["Original UAV Image", "Ground-Truth Mask", f"Predicted Mask (conf={conf})", "Error Map (Green=TP, Red=FP, Blue=FN)"]

    for r_idx, img_name in enumerate(rep_images):
        img_path = os.path.join(img_dir, img_name)
        lbl_path = os.path.join(lbl_dir, os.path.splitext(img_name)[0] + ".txt")
        img_rgb = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]
        gt = yolo_polygon_to_mask(lbl_path, w, h)

        pred_out = model.predict(img_path, imgsz=imgsz, conf=conf, verbose=False)[0]
        pred = np.zeros((h, w), dtype=np.uint8)
        if pred_out.masks is not None:
            for m in pred_out.masks.data.cpu().numpy():
                pred[cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0.5] = 1

        iou, _, _, _, signed_ae, _, _ = calculate_metrics(gt, pred)
        b_iou = boundary_iou(gt, pred)

        err_vis = (img_rgb * 0.45).astype(np.uint8)
        err_vis[(gt == 1) & (pred == 1)] = [34, 197, 94]
        err_vis[(gt == 0) & (pred == 1)] = [239, 68, 68]
        err_vis[(gt == 1) & (pred == 0)] = [59, 130, 246]

        axes[r_idx, 0].imshow(img_rgb)
        axes[r_idx, 0].set_ylabel(extract_mission_name(img_name), fontsize=9, fontweight="bold")
        axes[r_idx, 1].imshow(gt, cmap="gray")
        axes[r_idx, 2].imshow(pred, cmap="gray")
        axes[r_idx, 3].imshow(err_vis)
        axes[r_idx, 3].set_xlabel(f"IoU={iou:.3f} | B-IoU={b_iou:.3f} | AreaErr={signed_ae:+.2f}%", fontsize=8.5)
        for c_idx in range(4):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])
            if r_idx == 0:
                axes[r_idx, c_idx].set_title(titles[c_idx], fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved 300 DPI qualitative error maps -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained YOLO-seg model on validation and test splits.")
    parser.add_argument("--weights", required=True, help="Path to trained best.pt weights.")
    parser.add_argument("--data", required=True, help="Path to data.yaml.")
    parser.add_argument("--dataset-dir", required=True, help="Path to dataset root (with test/images and test/labels).")
    parser.add_argument("--conf", type=float, default=0.50, help="Confidence threshold (default: 0.50).")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640).")
    parser.add_argument("--run-sweep", action="store_true", help="Run confidence/resolution sensitivity sweep.")
    parser.add_argument("--save-error-maps", action="store_true", help="Export 300 DPI qualitative TP/FP/FN error maps.")
    parser.add_argument("--out-dir", default="./outputs", help="Output root directory.")
    args = parser.parse_args()

    table_dir = os.path.join(args.out_dir, "tables")
    fig_dir = os.path.join(args.out_dir, "figures_300dpi")
    os.makedirs(table_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    model = YOLO(args.weights)
    for split in ["val", "test"]:
        res = model.val(data=args.data, split=split, imgsz=args.imgsz, conf=args.conf, verbose=False)
        print(f"=== Instance-Level Evaluation ({split.upper()}, conf={args.conf}, imgsz={args.imgsz}) ===")
        print(f"  Mask P={res.seg.mp:.4f} | Mask R={res.seg.mr:.4f} | mAP@50={res.seg.map50:.4f} | mAP@50-95={res.seg.map:.4f}")
        print("  Confusion Matrix:\n", res.confusion_matrix.matrix)

    test_img_dir = os.path.join(args.dataset_dir, "test/images")
    test_lbl_dir = os.path.join(args.dataset_dir, "test/labels")
    pix_df = evaluate_pixel_metrics(model, test_img_dir, test_lbl_dir, imgsz=args.imgsz, conf=args.conf)
    pix_csv = os.path.join(table_dir, "test_per_image_metrics.csv")
    pix_df.to_csv(pix_csv, index=False)
    print("\n=== Pixel-Level Test Metrics ===")
    print(pix_df[["IoU", "Dice", "Pixel_Accuracy", "Boundary_IoU", "Area_Error_%", "Signed_Area_Error_%"]].mean())

    if args.run_sweep:
        sweep_rows = []
        for sz in [640, 1280]:
            for c in [0.25, 0.42, 0.50, 0.60, 0.704]:
                df_c = evaluate_pixel_metrics(model, test_img_dir, test_lbl_dir, imgsz=sz, conf=c)
                sweep_rows.append(
                    {
                        "imgsz": sz,
                        "conf": c,
                        "Mean_IoU": round(df_c["IoU"].mean(), 4),
                        "Mean_Dice": round(df_c["Dice"].mean(), 4),
                        "Mean_Pixel_Acc": round(df_c["Pixel_Accuracy"].mean(), 4),
                        "Mean_Boundary_IoU": round(df_c["Boundary_IoU"].mean(), 4),
                        "Mean_Area_Error_%": round(df_c["Area_Error_%"].mean(), 2),
                        "Mean_Signed_Area_Error_%": round(df_c["Signed_Area_Error_%"].mean(), 2),
                        "Avg_Latency_ms": round(df_c["Latency_ms"].mean(), 2),
                    }
                )
        sweep_df = pd.DataFrame(sweep_rows)
        sweep_csv = os.path.join(table_dir, "exp3_confidence_resolution_sensitivity.csv")
        sweep_df.to_csv(sweep_csv, index=False)
        print(f"\nSaved confidence/resolution sensitivity table -> {sweep_csv}")

    if args.save_error_maps:
        save_qualitative_error_maps(
            model, pix_df, test_img_dir, test_lbl_dir,
            os.path.join(fig_dir, "fig_exp6_qualitative_error_maps_300dpi.png"),
            imgsz=args.imgsz, conf=args.conf,
        )


if __name__ == "__main__":
    main()
