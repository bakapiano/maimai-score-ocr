"""Predict on a random sample using v2 best.pt, excluding all training images."""
import random
import sys
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "runs/cover/cover_single_v5/weights/best.pt"
OUT = ROOT / "runs/cover/predict_sample_v5"
MOSAIC = ROOT / "runs/cover/predict_mosaic_v5.jpg"


def gather(n=20, seed=1):
    roots = [
        ROOT / "classified_v2/maimai_dx_2020_2021",
        ROOT / "classified_v2/maimai_dx_2022_2023",
        ROOT / "classified_v2/maimai_dx_2024_2025",
        ROOT / "classified_v2/maimai_finale",
    ]
    trained = set()
    for d in (ROOT / "training/yolo/cover_single/train/images",
              ROOT / "training/yolo/cover_single/val/images"):
        for p in d.glob("*"):
            trained.add(p.stem)
            # also strip "boot_<hash>__<version>__" and "<version>__" prefixes to match original stems
            s = p.stem
            if s.startswith("boot_"):
                s = s[5:]
                # drop hash__
                if "__" in s:
                    s = s.split("__", 1)[1]
            # drop leading "<version>__"
            if "__" in s:
                s2 = s.split("__", 1)[1]
                trained.add(s2)
            trained.add(s)

    imgs = []
    for r in roots:
        if not r.exists():
            continue
        for p in r.glob("*.jpg"):
            if p.stem in trained:
                continue
            imgs.append(p)
    random.seed(seed)
    random.shuffle(imgs)
    return imgs[:n]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    model = YOLO(str(MODEL))
    OUT.mkdir(parents=True, exist_ok=True)

    samples = gather(n)
    print(f"Predicting on {len(samples)} unseen images...")
    tiles = []
    n_boxes_total = 0
    for p in samples:
        res = model.predict(str(p), conf=0.25, imgsz=640, verbose=False)[0]
        img = cv2.imread(str(p))
        h0, w0 = img.shape[:2]
        scale = 480 / max(h0, w0)
        disp = cv2.resize(img, (int(w0 * scale), int(h0 * scale)))
        sh, sw = disp.shape[:2]
        nb = 0
        for box in res.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy() * scale
            conf = float(box.conf[0])
            cv2.rectangle(disp, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(disp, f"{conf:.2f}", (int(x1), int(y1) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            nb += 1
        n_boxes_total += nb
        label = f"{p.parent.name}/{p.name[:30]} [{nb} box]"
        banner = np.zeros((25, sw, 3), dtype=np.uint8)
        cv2.putText(banner, label, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tile = np.vstack([banner, disp])
        cv2.imwrite(str(OUT / f"{p.stem}_pred.jpg"), tile)
        tiles.append(tile)

    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    tw = max(t.shape[1] for t in tiles)
    th = max(t.shape[0] for t in tiles)
    mosaic = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        mosaic[r*th:r*th+t.shape[0], c*tw:c*tw+t.shape[1]] = t
    cv2.imwrite(str(MOSAIC), mosaic)
    print(f"Boxes total: {n_boxes_total}")
    print(f"Mosaic: {MOSAIC}")


if __name__ == "__main__":
    main()
