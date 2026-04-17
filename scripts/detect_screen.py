"""
Prototype: Detect maimai DX cabinet screen and rectify to a canonical view.

Strategy (progressive):
1. Detect bright rectangular region (screen) by thresholding + largest 4-corner contour.
2. Fallback: detect circular touch-ring via HoughCircles and derive square inscribed.
3. Compute homography with cv2.getPerspectiveTransform, warp to 1080x1080.

Usage:
    python ocr/scripts/detect_screen.py <image_path_or_dir> [--out out_dir]

Outputs:
    <out>/<name>_debug.jpg   - original with detection overlay
    <out>/<name>_warp.jpg    - rectified 1080x1080 view
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

CANONICAL_SIZE = 1080


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as TL, TR, BR, BL."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def detect_screen_quad(img: np.ndarray) -> np.ndarray | None:
    """Find the bright square screen region's 4 corners.

    Returns (4,2) float32 ordered TL,TR,BR,BL or None.
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Adaptive: use Otsu on a downscaled image for speed + robustness
    scale = 800 / max(h, w)
    small = cv2.resize(gray, None, fx=scale, fy=scale)
    blur = cv2.GaussianBlur(small, (7, 7), 0)
    _, thr = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Close gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    closed = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, kernel, iterations=2)

    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None

    img_area = small.shape[0] * small.shape[1]
    best = None
    best_score = 0.0
    for c in cnts:
        area = cv2.contourArea(c)
        if area < img_area * 0.1:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) != 4:
            # Try convex hull + approx again
            hull = cv2.convexHull(c)
            peri2 = cv2.arcLength(hull, True)
            approx = cv2.approxPolyDP(hull, 0.02 * peri2, True)
            if len(approx) != 4:
                continue
        if not cv2.isContourConvex(approx):
            continue
        # Score by area * squareness
        rect = cv2.minAreaRect(approx)
        (cw, ch) = rect[1]
        if min(cw, ch) == 0:
            continue
        squareness = min(cw, ch) / max(cw, ch)
        score = area * squareness ** 2
        if score > best_score:
            best_score = score
            best = approx

    if best is None:
        return None
    # Upscale back to original coords
    corners = best.reshape(4, 2).astype(np.float32) / scale
    return order_corners(corners)


def rectify(img: np.ndarray, quad: np.ndarray, size: int = CANONICAL_SIZE) -> np.ndarray:
    dst = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(img, M, (size, size))


def process_one(path: Path, out_dir: Path) -> bool:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        print(f"[SKIP] cannot read {path}")
        return False

    quad = detect_screen_quad(img)
    debug = img.copy()

    ok = quad is not None
    if ok:
        cv2.polylines(debug, [quad.astype(np.int32)], True, (0, 255, 0), 6)
        for i, (x, y) in enumerate(quad):
            cv2.circle(debug, (int(x), int(y)), 12, (0, 0, 255), -1)
            cv2.putText(debug, str(i), (int(x) + 15, int(y) - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        warp = rectify(img, quad)
        cv2.imencode('.jpg', warp, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(
            str(out_dir / f"{path.stem}_warp.jpg")
        )

    # Resize debug for easier viewing
    h, w = debug.shape[:2]
    s = 1200 / max(h, w)
    if s < 1:
        debug = cv2.resize(debug, None, fx=s, fy=s)
    cv2.imencode('.jpg', debug, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(
        str(out_dir / f"{path.stem}_debug.jpg")
    )
    print(f"[{'OK' if ok else 'FAIL'}] {path.name}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="image file or directory")
    ap.add_argument("--out", default="ocr/runs/screen_detect", help="output dir")
    ap.add_argument("--limit", type=int, default=20, help="max images when input is dir")
    args = ap.parse_args()

    inp = Path(args.input)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if inp.is_file():
        paths = [inp]
    else:
        paths = sorted(
            p for p in inp.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )[: args.limit]

    ok = sum(process_one(p, out) for p in paths)
    print(f"\nDone: {ok}/{len(paths)} succeeded. Outputs in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
