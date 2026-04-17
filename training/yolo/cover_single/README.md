# maimai cover detection dataset

YOLO single-class "cover" detection dataset for maimai score screenshots.

Built via active learning loop:
- Bootstrap from manually-labeled screenshots (2020-2021, 2022-2023, 2024-2025 versions)
- Iterative rounds of model-predict -> human-verify (J=correct / K=wrong)
- Only correct predictions are kept; multi-box cases are resolved by keeping the
  bottom-most box (main cover, not the top-screen preview)

## Structure

```
cover_single/
  data.yaml
  train/
    images/*.jpg
    labels/*.txt   (YOLO format: `0 cx cy w h`)
  val/
    images/*.jpg
    labels/*.txt
```

## File naming

- Original seed samples: `<stem>.jpg` (from hand-annotated rounds, mixed versions)
- Bootstrap round: `boot_<hash>__<version>__<stem>.jpg`
- Active-learning rounds: `rev_<timestamp>__<version>__<stem>.jpg`

`<version>` is one of:
- `maimai_dx_2020_2021`
- `maimai_dx_2022_2023`
- `maimai_dx_2024_2025`
- `maimai_finale`

## Counts

See `data.yaml` for current train/val split.

## Model

Paired YOLO11n weights available in the same release (`cover_single_v5.pt`).
