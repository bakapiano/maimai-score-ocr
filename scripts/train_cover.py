"""Train single-class cover YOLO detector.

Usage:
  python scripts/train_cover.py [--epochs 100] [--model yolo11n.pt] [--imgsz 640]
"""
from __future__ import annotations
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "training/yolo/cover_single/data.yaml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--name", default="cover_single")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=str(DATA),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(ROOT / "runs/cover"),
        name=args.name,
        patience=25,
        # augmentations
        fliplr=0.0,    # cover orientation is fixed
        flipud=0.0,
        mosaic=1.0,
        degrees=5.0,
        scale=0.3,
        translate=0.1,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.3,
        exist_ok=True,
        verbose=True,
    )


if __name__ == "__main__":
    main()
