# Pretrained models

## cover_single_v5.pt (5 MB)

YOLO11n single-class `cover` detector.

- Base: yolo11n.pt
- Training: 443 train / 12 val images from `training/yolo/cover_single/`
- 5 iterative rounds (bootstrap + 2 active-learning rounds via `scripts/review_cli.py`)
- Val mAP50 = 0.995
- Held-out eval on 200 fresh images: **96% (192/200) success rate**
- Input: any maimai DX score screenshot (photo or web screenshot)
- Output: bbox of main cover (bottom-most when two covers present)

Usage:
```python
from ultralytics import YOLO
model = YOLO("models/cover_single_v5.pt")
res = model.predict("image.jpg", conf=0.25)
```

## classifier.pt (6 MB)

**Legacy model — pipeline integration not finalized.**

Originally trained by an earlier `training/train_classifier.py` run on MobileNetV3-Small
for image-type + version classification. Classes intended (per original design):

- `screenshot_net` — WeChat article screenshot
- `photo_dx2019` / `photo_splash` / `photo_universe` / `photo_festival`
- `photo_buddies` / `photo_prism` / `photo_legacy`

The current active-learning workflow does not yet use this classifier. Future work
will reconcile it with the 4-version split used by the cover dataset
(`maimai_dx_2020_2021 / 2022_2023 / 2024_2025 / finale`).

Training script: `training/train_classifier.py`.
