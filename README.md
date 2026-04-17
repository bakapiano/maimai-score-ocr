# maimai-score-ocr

从屏拍的舞萌 DX 单曲结算画面中识别曲目信息。

**当前进度**：封面定位 YOLO 检测器（v5，96% 真实成功率）。

## 技术栈

- **YOLO11n** (ultralytics, 5MB) — 单类 `cover` 目标检测
- **PyTorch** — 训练 / 推理
- **OpenCV** — 图像处理 + 交互式标注 UI
- **imagehash / PaddleOCR / FastAPI** — 规划中的后续组件

## 完整管线规划

```
input image
  │
  ▼
① 分类器 → 版本 (2020-2021 / 2022-2023 / 2024-2025 / finale / ...)
  │
  ▼
② 封面 YOLO 检测 → bbox          ← 当前交付
  │
  ▼
③ 按版本布局裁各字段 → 分数 / 难度 / ranking / 曲名 ...
  │
  ▼
④ OCR / 模板匹配 / 封面 pHash
  │
  ▼
⑤ 结构化结果
```

## 已有组件

### 封面检测 YOLO (cover_single_v5)

- 单类 `cover`，yolo11n 底模
- 训练集 443 张（bootstrap + 2 轮 active learning）
- val mAP50 = 0.995
- **200 张 held-out 验证集真实成功率 = 96%**
- 下载：[Releases](https://github.com/bakapiano/maimai-score-ocr/releases)

### Active learning 工具

`scripts/review_cli.py` — 极简 J/K 打分 UI：
- 随机挑 N 张未训练过的图
- 当前模型 predict + 绿框
- `J` = 预测正确 → 加入训练集
- `K` = 错 → 丢弃
- `U` 撤销 / `Q` 退出
- `--eval-only` 模式只打分不写入（用于测真实成功率）

一轮 200 张通常 5-8 分钟过完。

## 目录结构

```
maimai-score-ocr/
├── README.md
├── requirements.txt
├── scripts/
│   ├── build_cover_dataset.py     # 初始数据集组装（从外部标注源）
│   ├── train_cover.py             # YOLO 训练封装
│   ├── review_cli.py              # 交互式 J/K 标注 / 评估
│   ├── repredict_bottom_box.py    # 清洗双框标签（保留下面那个）
│   ├── clean_multibox_labels.py   # 另一种策略（保留最大框）
│   ├── predict_cover_sample.py    # 随机抽样可视化 mosaic
│   ├── classify_raw_images.py     # 图片版本分类（分拣）
│   ├── detect_screen.py           # 屏幕区域检测（photo pre-crop）
│   └── download_qzone_album.py    # 数据源：QQ 空间相册抓图
└── training/
    └── yolo/
        └── cover_single/          # 数据集主目录（从 release zip 恢复）
            ├── data.yaml
            ├── train/{images,labels}/
            └── val/{images,labels}/
```

## 快速开始

### 安装

```powershell
uv venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

### 推理（现有权重）

```powershell
# 权重已 commit 在 models/cover_single_v5.pt
python scripts\predict_cover_sample.py 20
# 输出 runs/cover/predict_mosaic_v5.jpg
```

### 重训

```powershell
# 从 Release 下载 maimai_cover_dataset_v5_*.zip
# 解压到 training/yolo/cover_single/
python scripts\train_cover.py --epochs 100 --batch 16 --name cover_single_v5_repro
```

### 继续标注（active learning 循环）

```powershell
# 1. 用最新模型在未见过的图上预测 + 你打分
python scripts\review_cli.py --n 200 --model runs\cover\cover_single_v5\weights\best.pt

# 2. 清理标签（保留 bottom 框）
python scripts\repredict_bottom_box.py

# 3. finetune
python scripts\train_cover.py --epochs 100 --batch 16 `
    --model runs\cover\cover_single_v5\weights\best.pt `
    --name cover_single_v6

# 4. 评估真实成功率
python scripts\review_cli.py --n 200 `
    --model runs\cover\cover_single_v6\weights\best.pt --eval-only
```

## 数据集

数据集 zip 放在 [Releases](https://github.com/bakapiano/maimai-score-ocr/releases)。

文件命名带版本信息，便于后续按版本切分：

- `<stem>.jpg` — 初始手标样本
- `boot_<hash>__<version>__<stem>.jpg` — bootstrap 批次
- `rev_<timestamp>__<version>__<stem>.jpg` — active learning 批次

`<version>` ∈ `{maimai_dx_2020_2021, maimai_dx_2022_2023, maimai_dx_2024_2025, maimai_finale}`。

## 规划（未实现）

- 版本分类器 MobileNetV3-Small
- 按版本的字段布局模板（分数 / 难度 / ranking / ...）
- OCR（PaddleOCR 曲名 + 分数）
- 封面 pHash / CLIP 识别（实验显示 pHash 在这个场景基本不 work，需换方法）
- FastAPI 服务化
# ocr — 舞萌 DX 成绩图识别

从屏拍的单曲结算画面或公众号网页截图中识别曲目和分数。

## 技术栈

- **MobileNetV3-Small** (torchvision, 2.5MB) — 图片分类：屏拍/截图 + 版本识别
- **YOLO11s** (ultralytics, 18MB) — 目标检测，定位封面/分数/曲名等区域（每版本独立模型）
- **PaddleOCR v4** (PaddlePaddle, 15MB) — 文字识别（分数、曲名、DX Score 等）
- **imagehash** (pHash) — 封面匹配，通过封面图像指纹识别曲目
- **OpenCV** — 模板匹配（Rank/FC/FS 图标）、颜色检测（难度）
- **FastAPI** — REST API 服务

## 识别流程

```
输入图片
  │
  ▼
① MobileNetV3-Small 分类器 (~5ms)
  │  判断图片类型 + 版本
  │
  ├─ screenshot_net   → 公众号截图流程（固定坐标裁剪 + OCR）
  ├─ photo_dx2019     → yolo11_dx2019.pt
  ├─ photo_splash     → yolo11_splash.pt
  ├─ photo_universe   → yolo11_universe.pt
  ├─ photo_festival   → yolo11_festival.pt
  ├─ photo_buddies    → yolo11_buddies.pt
  ├─ photo_prism      → yolo11_prism.pt
  └─ photo_legacy     → yolo11_legacy.pt
  │
  ▼
② YOLO11 检测 / 坐标裁剪 → 各区域裁剪图
  │
  ▼
③ 分支识别
  ├─ 封面 → pHash 匹配封面库 → musicId
  ├─ 分数 → PaddleOCR → "100.1234%"
  ├─ 曲名 → PaddleOCR → 模糊匹配曲库（辅助）
  ├─ Rank/FC/FS → 模板匹配 → "SSS+", "ap", "fsd"
  ├─ 难度 → 颜色检测 → Basic/Advanced/Expert/Master/Re:Master
  ├─ DX Score → PaddleOCR → "2890/2895"（DX 版本）
  ├─ Note Counts → PaddleOCR → TAP/HOLD/SLIDE/TOUCH/BREAK（DX 2019）
  └─ Stars → 模板匹配/计数 → 1~5（DX 版本）
  │
  ▼
④ 结果组装 + musicId 查曲库补全信息
```

## 图片类型

| 类型             | 来源                      | 特点                            |
| ---------------- | ------------------------- | ------------------------------- |
| `screenshot_net` | 微信公众号网页截图        | 手机截图，布局固定，不需要 YOLO |
| `photo_dx2019`   | 屏拍 DX 初代              | 有 note counts 等独有元素       |
| `photo_splash`   | 屏拍 Splash / Splash+     |                                 |
| `photo_universe` | 屏拍 UNiVERSE / UNiVERSE+ |                                 |
| `photo_festival` | 屏拍 FESTiVAL / FESTiVAL+ |                                 |
| `photo_buddies`  | 屏拍 BUDDiES / BUDDiES+   |                                 |
| `photo_prism`    | 屏拍 PRiSM / PRiSM+       |                                 |
| `photo_legacy`   | 屏拍 旧框 (FiNALE 及之前) | 无 DX Score/Stars               |

## 项目结构

```
ocr/
├── README.md
├── requirements.txt
├── app.py                      # FastAPI 入口
├── config.py                   # 配置（模型路径、封面库路径等）
│
├── models/                     # 模型权重（gitignore）
│   ├── classifier.pt           # MobileNetV3-Small 版本分类器
│   ├── yolo11_dx2019.pt        # DX 2019 YOLO11
│   ├── yolo11_splash.pt        # Splash YOLO11
│   ├── yolo11_universe.pt      # UNiVERSE YOLO11
│   ├── yolo11_festival.pt      # FESTiVAL YOLO11
│   ├── yolo11_buddies.pt       # BUDDiES YOLO11
│   ├── yolo11_prism.pt         # PRiSM YOLO11
│   └── yolo11_legacy.pt        # 旧框 YOLO11
│
├── pipeline/                   # 识别流水线
│   ├── __init__.py
│   ├── classifier.py           # MobileNetV3 版本分类
│   ├── detector.py             # YOLO11 目标检测（按版本加载对应模型）
│   ├── screenshot_net.py       # 公众号截图专用流程（坐标裁剪）
│   ├── ocr.py                  # PaddleOCR 文字识别
│   ├── cover_matcher.py        # 封面 pHash 匹配
│   ├── icon_matcher.py         # Rank/FC/FS 图标模板匹配
│   ├── difficulty.py           # 难度颜色检测
│   └── recognizer.py           # 组装完整识别流程
│
├── data/                       # 静态数据
│   ├── covers/                 # 封面库（symlink 自 backend/covers/）
│   ├── cover_index.json        # 预计算的封面 pHash 索引
│   ├── templates/              # Rank/FC/FS 模板图
│   └── music_db.json           # 曲库快照（musicId → title/version 映射）
│
├── training/                   # 训练相关
│   ├── classifier/             # 版本分类器训练数据
│   │   ├── screenshot_net/     # 每类 30+ 张
│   │   ├── photo_dx2019/
│   │   ├── photo_splash/
│   │   ├── photo_universe/
│   │   ├── photo_festival/
│   │   ├── photo_buddies/
│   │   ├── photo_prism/
│   │   └── photo_legacy/
│   ├── train_classifier.py     # 分类器训练脚本
│   │
│   ├── yolo/                   # YOLO11 训练数据（按版本分组）
│   │   ├── dx2019/
│   │   │   ├── dataset.yaml
│   │   │   ├── images/
│   │   │   └── labels/
│   │   ├── splash/
│   │   ├── universe/
│   │   ├── festival/
│   │   ├── buddies/
│   │   ├── prism/
│   │   └── legacy/
│   └── train_yolo.py           # YOLO 训练脚本
│
├── scripts/                    # 工具脚本
│   ├── build_cover_index.py    # 预计算封面 pHash 索引
│   ├── export_music_db.py      # 从 MongoDB 导出曲库
│   └── prepare_templates.py    # 从 assets 裁剪模板图
│
└── tests/
    ├── test_images/            # 测试用图片（各类型各版本）
    └── test_pipeline.py        # 端到端测试
```

## 开发步骤

### 1. 环境搭建

```bash
cd ocr
pip install -r requirements.txt
```

### 2. 准备静态数据

```bash
python scripts/build_cover_index.py    # 封面 pHash 索引
python scripts/export_music_db.py      # 曲库快照
python scripts/prepare_templates.py    # Rank/FC/FS 模板图
```

### 3. 收集训练数据

- 各版本屏拍图 + 公众号截图
- 分类器：每类 30+ 张，放到 `training/classifier/{类名}/`
- YOLO11：每版本 50+ 张，用 Roboflow/CVAT 标注后放到 `training/yolo/{版本}/`

### 4. 训练分类器

```bash
python training/train_classifier.py
# 输出 models/classifier.pt
```

### 5. 训练 YOLO11（每版本）

```bash
python training/train_yolo.py --version prism
python training/train_yolo.py --version buddies
# ...
# 输出 models/yolo11_{version}.pt
```

### 6. 测试

```bash
python tests/test_pipeline.py
```

### 7. 启动服务

```bash
python app.py
# POST /api/recognize → 上传图片，返回识别结果
```

## API

### POST /api/recognize

上传成绩图，返回识别结果。

**Request**: `multipart/form-data`, field `image`

**Response**:

```json
{
  "imageType": "photo_prism",
  "musicId": "11479",
  "title": "Amplifier",
  "score": "100.1234%",
  "rank": "SSS+",
  "fc": "ap",
  "fs": "fsd",
  "difficulty": 3,
  "dxScore": "2890/2895",
  "stars": 5,
  "noteCounts": null,
  "confidence": {
    "classification": 0.98,
    "cover_match": 0.97,
    "score_ocr": 0.99,
    "title_ocr": 0.85
  }
}
```
