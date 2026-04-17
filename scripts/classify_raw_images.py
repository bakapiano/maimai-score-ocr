"""
Classify all raw images using the trained classifier and copy to output folders.

Usage:
    cd ocr
    python scripts/classify_raw_images.py
"""

import os
import shutil
import time
from pathlib import Path

import torch
from torchvision import transforms, models
from PIL import Image

RAW_DIR = Path(__file__).parent / "training" / "raw_images"
OUTPUT_DIR = Path(__file__).parent.parent / "classified_v2"
MODEL_PATH = Path(__file__).parent.parent / "models" / "classifier.pt"

IMAGE_SIZE = 224

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def main():
    # Load model
    checkpoint = torch.load(MODEL_PATH, weights_only=False, map_location="cpu")
    class_names = checkpoint["class_names"]
    num_classes = checkpoint["num_classes"]

    model = models.mobilenet_v3_small(num_classes=num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"Classes: {class_names}")
    print(f"Model val acc: {checkpoint.get('best_val_acc', '?')}%")

    # Create output dirs
    for cls in class_names:
        (OUTPUT_DIR / cls).mkdir(parents=True, exist_ok=True)

    # Classify
    files = sorted([f for f in RAW_DIR.iterdir() if f.suffix.lower() in ('.jpg', '.jpeg', '.png')])
    print(f"\nClassifying {len(files)} images...")

    counts = {cls: 0 for cls in class_names}
    start = time.time()

    for i, filepath in enumerate(files):
        try:
            img = Image.open(filepath).convert("RGB")
            x = transform(img).unsqueeze(0)

            with torch.no_grad():
                logits = model(x)
                probs = torch.softmax(logits, dim=1)
                idx = probs.argmax().item()
                conf = probs[0][idx].item()

            cls = class_names[idx]
            counts[cls] += 1

            # Copy to output
            dest = OUTPUT_DIR / cls / filepath.name
            shutil.copy2(filepath, dest)

            if (i + 1) % 200 == 0:
                elapsed = time.time() - start
                print(f"  {i+1}/{len(files)} ({elapsed:.1f}s)")

        except Exception as e:
            print(f"  Error {filepath.name}: {e}")

    elapsed = time.time() - start
    print(f"\nDone in {elapsed:.1f}s ({len(files)/elapsed:.0f} img/s)")
    print("\nResults:")
    for cls, count in sorted(counts.items()):
        print(f"  {cls}: {count}")


if __name__ == "__main__":
    main()
