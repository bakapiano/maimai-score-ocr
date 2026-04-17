"""Re-predict all train images with v2 best.pt and rewrite labels keeping only
the lowest (largest cy) box. Only overwrites labels that are tag-named (rev_/boot_)
to preserve original hand-annotated data from training/yolo/maimai_* sources.
"""
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "runs/cover/cover_single_v2/weights/best.pt"
IMG_DIR = ROOT / "training/yolo/cover_single/train/images"
LBL_DIR = ROOT / "training/yolo/cover_single/train/labels"

model = YOLO(str(MODEL))
rewritten = 0
for img_p in IMG_DIR.iterdir():
    # only touch reviewer-added tags
    if not (img_p.stem.startswith("rev_") or img_p.stem.startswith("boot_")):
        continue
    lbl = LBL_DIR / f"{img_p.stem}.txt"
    img = cv2.imread(str(img_p))
    if img is None:
        continue
    h, w = img.shape[:2]
    res = model.predict(str(img_p), conf=0.25, imgsz=640, verbose=False)[0]
    if len(res.boxes) == 0:
        # keep label as-is (might be legit empty negative)
        continue
    # pick box with largest cy (bottom)
    best = None
    best_cy = -1.0
    for x1, y1, x2, y2 in res.boxes.xyxy.cpu().numpy():
        cy = (y1 + y2) / 2 / h
        if cy > best_cy:
            cx = (x1 + x2) / 2 / w
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            best = f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
            best_cy = cy
    if best:
        lbl.write_text(best + "\n", encoding="utf-8")
        rewritten += 1

print(f"Rewrote {rewritten} labels (bottom-box policy)")
