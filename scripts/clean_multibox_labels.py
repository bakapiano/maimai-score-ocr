"""For each label file in train/labels, keep only the lower (bottom) box.

Maimai screenshots sometimes have a small top-screen preview + the main cover
below. The main one is always lower on the image, so pick the box with the
largest center-y (cy).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LBL_DIR = ROOT / "training/yolo/cover_single/train/labels"

changed = 0
for p in LBL_DIR.glob("*.txt"):
    lines = [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(lines) <= 1:
        continue
    best = None
    best_cy = -1.0
    for line in lines:
        parts = line.split()
        if len(parts) < 5:
            continue
        cy = float(parts[2])
        if cy > best_cy:
            best_cy = cy
            best = line
    if best is not None:
        p.write_text(best + "\n", encoding="utf-8")
        changed += 1

print(f"Cleaned {changed} label files to keep only bottom (largest cy) box")
