"""Build single-class (cover) YOLO dataset from all existing multi-class labels.

Sources:
  training/yolo/maimai_dx_2020_2021/{images,labels}   (class 1 = cover)
  training/yolo/_export_maimai_dx_*/train/{images,labels}  (roboflow exports)

Output:
  training/yolo/cover_single/
    data.yaml
    train/images/, train/labels/
    val/images/,   val/labels/
"""
from __future__ import annotations
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "training/yolo/cover_single"
SEED = 42
VAL_RATIO = 0.2

SOURCES = [
    ROOT / "training/yolo/maimai_dx_2020_2021",
    ROOT / "training/yolo/_export_maimai_dx_2020_2021/train",
    ROOT / "training/yolo/_export_maimai_dx_2022_2023/train",
    ROOT / "training/yolo/_export_maimai_dx_2024_2025/train",
]

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def find_image(img_dir: Path, stem: str) -> Path | None:
    for ext in IMG_EXTS:
        p = img_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def collect():
    items = []  # list of (unique_name, src_img, cover_lines)
    for src in SOURCES:
        img_dir = src / "images"
        lbl_dir = src / "labels"
        if not lbl_dir.exists() or not img_dir.exists():
            print(f"skip {src} (missing)")
            continue
        prefix = src.parent.name + "_" if src.name == "train" else ""
        n_src = 0
        for lbl in sorted(lbl_dir.glob("*.txt")):
            lines = lbl.read_text(encoding="utf-8", errors="ignore").strip().splitlines()
            cover_lines = []
            for line in lines:
                parts = line.strip().split()
                if not parts:
                    continue
                if parts[0] == "1":
                    # rewrite class 1 -> 0
                    cover_lines.append("0 " + " ".join(parts[1:]))
            if not cover_lines:
                continue
            img = find_image(img_dir, lbl.stem)
            if img is None:
                print(f"  no image for {lbl}")
                continue
            uniq = f"{prefix}{lbl.stem}"
            items.append((uniq, img, cover_lines))
            n_src += 1
        print(f"{src.relative_to(ROOT)}: {n_src} samples with cover")
    return items


def main():
    items = collect()
    print(f"\nTotal: {len(items)} samples")
    random.seed(SEED)
    random.shuffle(items)
    n_val = max(1, int(len(items) * VAL_RATIO))
    val = items[:n_val]
    train = items[n_val:]
    print(f"train={len(train)} val={len(val)}")

    # rebuild output
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val"):
        (OUT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT / split / "labels").mkdir(parents=True, exist_ok=True)

    for split, rows in (("train", train), ("val", val)):
        for uniq, img, lines in rows:
            dst_img = OUT / split / "images" / f"{uniq}{img.suffix.lower()}"
            dst_lbl = OUT / split / "labels" / f"{uniq}.txt"
            shutil.copy2(img, dst_img)
            dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")

    (OUT / "data.yaml").write_text(
        f"""path: {OUT.as_posix()}
train: train/images
val: val/images
nc: 1
names: ['cover']
""",
        encoding="utf-8",
    )
    print(f"\nWrote dataset to {OUT}")


if __name__ == "__main__":
    main()
