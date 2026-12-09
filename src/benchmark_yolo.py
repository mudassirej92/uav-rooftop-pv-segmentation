"""
Cross-generation YOLO architecture benchmark (YOLOv8n-seg vs. YOLO11n-seg vs. YOLO26n-seg)
under identical deterministic hyperparameters. Reproduces Table 6 and Figure 5.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

from evaluate import evaluate_pixel_metrics


def main():
    parser = argparse.ArgumentParser(description="Benchmark multiple YOLO segmentation architectures.")
    parser.add_argument("--data", required=True, help="Path to data.yaml.")
    parser.add_argument("--dataset-dir", required=True, help="Path to dataset root (with test/images and test/labels).")
    parser.add_argument("--models", nargs="+", default=["yolov8n-seg.pt", "yolo11n-seg.pt", "yolo26n-seg.pt"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--conf", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="./outputs")
    args = parser.parse_args()

    table_dir = os.path.join(args.out_dir, "tables")
    fig_dir = os.path.join(args.out_dir, "figures_300dpi")
    runs_dir = os.path.join(args.out_dir, "runs")
    for d in [table_dir, fig_dir, runs_dir]:
        os.makedirs(d, exist_ok=True)

    test_img_dir = os.path.join(args.dataset_dir, "test/images")
    test_lbl_dir = os.path.join(args.dataset_dir, "test/labels")
    sample_imgs = sorted([os.path.join(test_img_dir, f) for f in os.listdir(test_img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])

    rows = []
    for weight_file in args.models:
        label_name = os.path.splitext(os.path.basename(weight_file))[0].upper().replace("-SEG", "-seg")
        run_name = f"exp2_{os.path.splitext(os.path.basename(weight_file))[0].replace('-', '_')}"
        print(f"\n=== Benchmarking {label_name} ({weight_file}) ===")

        model = YOLO(weight_file)
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            seed=args.seed,
            patience=100,
            deterministic=True,
            project=runs_dir,
            name=run_name,
            exist_ok=True,
        )

        best_pt = os.path.join(runs_dir, run_name, "weights", "best.pt")
        trained = YOLO(best_pt)
        val_res = trained.val(data=args.data, split="test", imgsz=args.imgsz, conf=args.conf, verbose=False)

        for _ in range(5):
            _ = trained.predict(sample_imgs[0], imgsz=args.imgsz, conf=args.conf, verbose=False)

        pix_df = evaluate_pixel_metrics(trained, test_img_dir, test_lbl_dir, imgsz=args.imgsz, conf=args.conf)
        n_params = sum(p.numel() for p in trained.model.parameters()) / 1e6
        size_mb = os.path.getsize(best_pt) / (1024 * 1024)

        rows.append(
            {
                "Model": label_name,
                "Params_M": round(n_params, 2),
                "Size_MB": round(size_mb, 2),
                "Latency_ms": round(float(pix_df["Latency_ms"].mean()), 2),
                "Mask_Precision": round(float(val_res.seg.mp), 4),
                "Mask_Recall": round(float(val_res.seg.mr), 4),
                "Mask_mAP50": round(float(val_res.seg.map50), 4),
                "Mask_mAP50_95": round(float(val_res.seg.map), 4),
                "Mean_IoU": round(float(pix_df["IoU"].mean()), 4),
                "Mean_Dice": round(float(pix_df["Dice"].mean()), 4),
                "Mean_Pixel_Acc": round(float(pix_df["Pixel_Accuracy"].mean()), 4),
                "Mean_Boundary_IoU": round(float(pix_df["Boundary_IoU"].mean()), 4),
                "Mean_Area_Error_%": round(float(pix_df["Area_Error_%"].mean()), 2),
            }
        )

    bench_df = pd.DataFrame(rows)
    out_csv = os.path.join(table_dir, "exp2_yolo_architecture_benchmark.csv")
    bench_df.to_csv(out_csv, index=False)
    print(bench_df.to_string(index=False))

    if len(bench_df) >= 2:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=300)
        models = bench_df["Model"].tolist()
        x = np.arange(len(models))
        colors = ["#2b5c8f", "#2e8b57", "#d97706"][: len(models)]
        w = 0.25

        axes[0].bar(x - w, bench_df["Mean_IoU"], w, label="Mean IoU", color="#2b5c8f")
        axes[0].bar(x, bench_df["Mean_Boundary_IoU"], w, label="Boundary IoU", color="#2e8b57")
        axes[0].bar(x + w, bench_df["Mask_mAP50_95"], w, label="mAP@50-95", color="#d97706")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(models)
        axes[0].set_ylim(0.75, 1.03)
        axes[0].set_ylabel("Score")
        axes[0].set_title("(a) Segmentation Accuracy")
        axes[0].legend(fontsize=8, loc="lower right")
        axes[0].grid(axis="y", alpha=0.3)

        bars_b = axes[1].bar(x, bench_df["Mean_Area_Error_%"], color=colors, width=0.5)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(models)
        axes[1].set_ylim(0, bench_df["Mean_Area_Error_%"].max() * 1.22)
        axes[1].set_ylabel("Mean Area Error (%)")
        axes[1].set_title("(b) Rooftop Area Estimation Error")
        axes[1].grid(axis="y", alpha=0.3)
        for bar, val in zip(bars_b, bench_df["Mean_Area_Error_%"]):
            axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.04, f"{val:.2f}%", ha="center", va="bottom", fontsize=9)

        bars_c = axes[2].bar(x, bench_df["Latency_ms"], color=colors, width=0.5)
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(models)
        axes[2].set_ylim(0, bench_df["Latency_ms"].max() * 1.25)
        axes[2].set_ylabel("Inference Latency (ms / image)")
        axes[2].set_title("(c) Inference Speed (GPU)")
        axes[2].grid(axis="y", alpha=0.3)
        for bar, val, prm in zip(bars_c, bench_df["Latency_ms"], bench_df["Params_M"]):
            axes[2].text(bar.get_x() + bar.get_width() / 2, val + 0.4, f"{val:.1f} ms\n({prm:.2f}M)", ha="center", va="bottom", fontsize=8.5)

        plt.tight_layout()
        fig_path = os.path.join(fig_dir, "fig_exp2_yolo_benchmark_300dpi.png")
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved benchmark figure -> {fig_path}")


if __name__ == "__main__":
    main()
