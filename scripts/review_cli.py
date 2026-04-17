"""Interactive review + labeling.

Keys per image:
  J = correct (save image+label to train set using current predictions)
  K = wrong (discard, log only)
  U = undo last
  Q = quit & save

For images with 0 predicted boxes, pressing J means "no cover here" (negative).
For images with >=1 box, pressing J saves all boxes as ground truth.
"""
from __future__ import annotations
import argparse
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "runs/cover/cover_single_v2/weights/best.pt"
DATASET = ROOT / "training/yolo/cover_single"
DISCARD_LOG = ROOT / "runs/cover/review_discarded.txt"


def collect_trained_stems():
    stems = set()
    for sub in ("train", "val", "test"):
        d = DATASET / sub / "images"
        if not d.exists():
            continue
        for p in d.glob("*"):
            s = p.stem
            stems.add(s)
            # strip common prefixes used in past bootstrap rounds
            if s.startswith("boot_") or s.startswith("rev_"):
                parts = s.split("__", 2)
                if len(parts) >= 2:
                    stems.add(parts[-1])
            if "__" in s:
                stems.add(s.split("__", 1)[1])
            if "__" in s:
                stems.add(s.rsplit("__", 1)[-1])
    return stems


def gather(n, exclude_stems):
    roots = [
        ROOT / "classified_v2/maimai_dx_2020_2021",
        ROOT / "classified_v2/maimai_dx_2022_2023",
        ROOT / "classified_v2/maimai_dx_2024_2025",
        ROOT / "classified_v2/maimai_finale",
    ]
    imgs = []
    for r in roots:
        if not r.exists():
            continue
        for p in r.glob("*.jpg"):
            if p.stem in exclude_stems:
                continue
            imgs.append(p)
    random.shuffle(imgs)
    return imgs[:n]


def boxes_to_yolo(boxes, w, h):
    """boxes: N x 4 xyxy. Return list of 'cls cx cy bw bh' normalized."""
    out = []
    for x1, y1, x2, y2 in boxes:
        cx = ((x1 + x2) / 2) / w
        cy = ((y1 + y2) / 2) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        out.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return out


def draw(img, boxes, confs):
    disp = img.copy()
    h, w = disp.shape[:2]
    scale = 1000 / max(h, w) if max(h, w) > 1000 else 1.0
    if scale != 1.0:
        disp = cv2.resize(disp, (int(w*scale), int(h*scale)))
    for (x1, y1, x2, y2), c in zip(boxes, confs):
        cv2.rectangle(disp, (int(x1*scale), int(y1*scale)),
                      (int(x2*scale), int(y2*scale)), (0, 255, 0), 2)
        cv2.putText(disp, f"{c:.2f}", (int(x1*scale), int(y1*scale) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return disp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--eval-only", action="store_true", help="Only score J/K, do not save labels")
    args = ap.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    out_img = DATASET / args.split / "images"
    out_lbl = DATASET / args.split / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    trained = collect_trained_stems()
    samples = gather(args.n, trained)
    print(f"Collected {len(samples)} unseen images")

    print("Loading model...")
    model = YOLO(args.model)

    tag = f"rev_{datetime.now():%Y%m%d_%H%M%S}"
    DISCARD_LOG.parent.mkdir(parents=True, exist_ok=True)
    discard_fp = DISCARD_LOG.open("a", encoding="utf-8")
    discard_fp.write(f"\n# {tag} split={args.split}\n")

    saved = discarded = 0
    history = []  # list of (action, src_path, dst_img, dst_lbl, log_line)

    i = 0
    win = "review (J=ok K=wrong U=undo Q=quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1100, 800)

    while i < len(samples):
        p = samples[i]
        res = model.predict(str(p), conf=0.25, imgsz=640, verbose=False)[0]
        img = cv2.imread(str(p))
        if img is None:
            i += 1
            continue
        h, w = img.shape[:2]
        if len(res.boxes):
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
        else:
            boxes = np.zeros((0, 4))
            confs = np.array([])
        disp = draw(img, boxes, confs)

        status = f"[{i+1}/{len(samples)}] {p.parent.name}/{p.name} boxes={len(boxes)}  saved={saved} discarded={discarded}"
        banner = np.zeros((30, disp.shape[1], 3), dtype=np.uint8)
        cv2.putText(banner, status, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        show = np.vstack([banner, disp])
        cv2.imshow(win, show)

        key = cv2.waitKey(0) & 0xFF
        if key in (ord('q'), 27):
            break
        if key == ord('u'):
            if not history:
                continue
            last = history.pop()
            if last["action"] == "save":
                if last.get("dst_img") and last["dst_img"].exists():
                    last["dst_img"].unlink()
                if last.get("dst_lbl") and last["dst_lbl"].exists():
                    last["dst_lbl"].unlink()
                saved -= 1
            else:
                discarded -= 1
            i = last["i"]
            continue
        if key == ord('j'):
            if args.eval_only:
                history.append({"action": "save", "i": i, "dst_img": None, "dst_lbl": None})
                saved += 1
                i += 1
                continue
            # save: copy image + write label (may be empty)
            new_stem = f"{tag}__{p.parent.name}__{p.stem}"
            dst_img = out_img / f"{new_stem}{p.suffix}"
            dst_lbl = out_lbl / f"{new_stem}.txt"
            shutil.copy2(p, dst_img)
            lines = boxes_to_yolo(boxes, w, h)
            dst_lbl.write_text("\n".join(lines), encoding="utf-8")
            history.append({"action": "save", "i": i, "dst_img": dst_img, "dst_lbl": dst_lbl})
            saved += 1
            i += 1
            continue
        if key == ord('k'):
            discard_fp.write(f"{p}\tboxes={len(boxes)}\n")
            history.append({"action": "discard", "i": i})
            discarded += 1
            i += 1
            continue
        # any other key: ignore, re-show

    discard_fp.close()
    cv2.destroyAllWindows()
    print(f"\nDone. saved={saved}  discarded={discarded}  skipped={len(samples)-saved-discarded}")
    print(f"Images -> {out_img}")
    print(f"Labels -> {out_lbl}")
    print(f"Discard log -> {DISCARD_LOG}")


if __name__ == "__main__":
    main()
