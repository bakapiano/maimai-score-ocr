# Session handoff — maimai-score-ocr

> 下一个 AI / 人类 session 接手本仓库工作时的状态快照。

## Current state (as of 2026-04-17)

- Repo: `https://github.com/bakapiano/maimai-score-ocr`
- Cover YOLO v5 final: mAP50 = 0.995 val, **96% (192/200)** on held-out eval
- Training: 443 train / 12 val images, `training/yolo/cover_single/` (本地，不入 git)
- Base model: yolo11n.pt, imgsz=640, batch=16, on local NVIDIA T1000 4GB

## Artifacts

| File | Where | Notes |
|---|---|---|
| `models/cover_single_v5.pt` (5 MB) | in repo | 单类 cover 检测器 |
| `models/classifier.pt` (6 MB) | in repo | 早期版本分类器，**未接入当前 pipeline** |
| `maimai_cover_dataset_v5_20260417.zip` (299 MB) | release `v0.5.0` | 443+12 单类数据集 |
| `maimai_fullfield_roboflow_export_20260417.zip` (18 MB) | release `v0.5.0` | 11 张，13 类全字段 Roboflow 导出——下阶段 field extraction 的 seed |

## Next stage (roadmap)

1. 用 cover bbox 作 anchor → 按 `layouts/{version}.yaml` 模板裁出 score / difficulty / ranking / combo / rating 等字段
2. 每个字段单独 OCR 或 template-match
3. seed 标注是 release 里那 11 张 fullfield 导出；若效果不够继续走 active learning loop（review_cli 的 J/K 流程）
4. 已放弃：pHash 封面识别（实测 0/16 top1）。若后面要做识别，考虑 CLIP/DINO embedding 或训分类器

## Scripts (in `scripts/`)

- `build_cover_dataset.py` — 从外部源组装数据集
- `train_cover.py` — YOLO 训练 wrapper
- `review_cli.py` — OpenCV J/K 交互标注（J=对 K=错 U=撤销 Q=退出；`--eval-only` 模式只评分不写盘）
- `repredict_bottom_box.py` — 清理多框标签，只保留底部那个（主封面，而非顶屏预览）
- `clean_multibox_labels.py` — 备选策略（保留最大面积的）
- `predict_cover_sample.py` — 渲染 60 图 mosaic
- `classify_raw_images.py`, `detect_screen.py`, `download_qzone_album.py` — 数据 pipeline 工具

## Environment

- Python 3.13.11 via `uv venv` at `.venv/`
- torch 2.6.0+cu124, CUDA 12.8, NVIDIA T1000 4GB
- ultralytics 8.4.38
- `uv` at `C:\Users\jiannanli\.local\bin\uv.exe`（不在 PATH，用全路径）
- OpenCV 必须是 `opencv-python`，**不能是 `opencv-python-headless`**（review_cli 要 GUI）
- `gh` CLI v2.87.3，已登录 `bakapiano`

## Known facts / gotchas

- Dataset 文件命名约定:
  - `<stem>.jpg` — 最早 Roboflow 手标的 seed
  - `boot_<hash>__<version>__<stem>.jpg` — bootstrap 轮
  - `rev_<timestamp>__<version>__<stem>.jpg` — active learning 轮
- review_cli 故意设计为只能"对/错"二分，不让用户修框（J/K 比画框快一个数量级）
- T1000 训练速度：~30 分钟 / 100 epochs，443 样本

## Active learning loop recipe (下一轮继续)

```powershell
# 1. 用当前 best 预测 + 人工 J/K
python scripts\review_cli.py --n 200 --model models\cover_single_v5.pt

# 2. 清理多框标签
python scripts\repredict_bottom_box.py

# 3. 从上一代 best 增量训
python scripts\train_cover.py --epochs 100 --batch 16 `
    --model models\cover_single_v5.pt --name cover_single_v6

# 4. 新 200 张纯评估
python scripts\review_cli.py --n 200 `
    --model runs\cover\cover_single_v6\weights\best.pt --eval-only
```

## User preferences

- 回复中文，简短
- 不要 emoji 除非明确要求
