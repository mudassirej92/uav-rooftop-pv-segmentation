"""
Unified deterministic training script for YOLOv8n-seg, YOLO11n-seg, and YOLO26n-seg
matching the verified hyperparameter configuration in configs/train_args_verified.yaml.
"""

import argparse
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Train a YOLO instance-segmentation model on UAV rooftop data.")
    parser.add_argument("--model", default="yolov8n-seg.pt", help="Pretrained YOLO-seg weights (yolov8n-seg.pt, yolo11n-seg.pt, yolo26n-seg.pt).")
    parser.add_argument("--data", required=True, help="Path to YOLO data.yaml.")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs (default: 100).")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image resolution (default: 640).")
    parser.add_argument("--batch", type=int, default=16, help="Mini-batch size (default: 16).")
    parser.add_argument("--patience", type=int, default=100, help="Early stopping patience (default: 100).")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic random seed (default: 0).")
    parser.add_argument("--device", default="0", help="CUDA device ID or 'cpu' (default: 0).")
    parser.add_argument("--project", default="./outputs/runs", help="Output project directory.")
    parser.add_argument("--name", default="yolov8n_seg", help="Run experiment name.")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        seed=args.seed,
        deterministic=True,
        optimizer="auto",
        cos_lr=False,
        amp=True,
        dropout=0.0,
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
