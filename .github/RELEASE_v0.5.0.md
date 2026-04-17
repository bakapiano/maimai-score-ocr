# Release v0.5.0 — cover detector v5

First public release:封面定位 YOLO 检测器。

## Highlights

- YOLO11n single-class `cover` detector
- Train: 443 images / Val: 12 images (iteratively curated via J/K active learning)
- Val mAP50 = 0.995
- **Held-out eval on 200 fresh images: 96%**
- Inference: ~5 ms/image on GPU, ~40 ms on CPU

## What's in the box

### In repo
- `models/cover_single_v5.pt` — YOLO weights (5 MB)
- `models/classifier.pt` — legacy version classifier (6 MB, not yet wired into pipeline)
- `scripts/` — training + active-learning tooling
- `README.md` — quickstart

### Release attachment
- `maimai_cover_dataset_v5_20260417.zip` (299 MB) — full 443+12 image dataset with YOLO labels + `data.yaml` + README

## Quickstart

```powershell
uv venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt

python scripts\predict_cover_sample.py 20
# -> runs/cover/predict_mosaic_v5.jpg
```

## Scope

This release covers **封面定位** only. Score/difficulty/ranking/cover-identification are planned but not yet implemented — see README "规划" section.

## Known misses

~4% of score screenshots miss or misframe (mostly edge cases: very stylized overlays, tiny thumbnail covers on CLEAR animation frames, unusual aspect ratios).
