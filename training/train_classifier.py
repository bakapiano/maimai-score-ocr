"""
Train MobileNetV3-Small classifier for maimai score image version detection.

Usage:
    cd ocr
    python training/train_classifier.py

Input:  training/classifier/{class_name}/*.jpg
Output: models/classifier.pt
"""

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models

# ====== Config ======
DATA_DIR = Path(__file__).parent / "classifier"
OUTPUT_DIR = Path(__file__).parent.parent / "models"
MODEL_PATH = OUTPUT_DIR / "classifier.pt"

EPOCHS = 30
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
IMAGE_SIZE = 224
TRAIN_SPLIT = 0.8
SEED = 42


def main():
    torch.manual_seed(SEED)

    if not DATA_DIR.exists():
        print(f"Error: {DATA_DIR} not found")
        sys.exit(1)

    # ====== Data ======
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    full_dataset = datasets.ImageFolder(str(DATA_DIR))
    class_names = full_dataset.classes
    num_classes = len(class_names)

    print(f"Classes ({num_classes}): {class_names}")
    print(f"Total images: {len(full_dataset)}")

    # Split train/val
    train_size = int(len(full_dataset) * TRAIN_SPLIT)
    val_size = len(full_dataset) - train_size
    train_subset, val_subset = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED),
    )

    # Apply transforms via wrapper
    class TransformSubset(torch.utils.data.Dataset):
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform

        def __len__(self):
            return len(self.subset)

        def __getitem__(self, idx):
            img, label = self.subset[idx]
            if self.transform:
                img = self.transform(img)
            return img, label

    train_dataset = TransformSubset(train_subset, train_transform)
    val_dataset = TransformSubset(val_subset, val_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # ====== Model ======
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    # Replace classifier head
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    # ====== Training ======
    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        # Train
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

        scheduler.step()

        # Validate
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        train_acc = 100.0 * train_correct / train_total
        val_acc = 100.0 * val_correct / val_total if val_total > 0 else 0
        train_avg_loss = train_loss / train_total
        val_avg_loss = val_loss / val_total if val_total > 0 else 0

        print(
            f"Epoch {epoch+1:2d}/{EPOCHS} | "
            f"Train Loss: {train_avg_loss:.4f} Acc: {train_acc:.1f}% | "
            f"Val Loss: {val_avg_loss:.4f} Acc: {val_acc:.1f}%"
        )

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "num_classes": num_classes,
                "best_val_acc": best_val_acc,
            }, MODEL_PATH)
            print(f"  → Saved best model (val acc: {val_acc:.1f}%)")

    print(f"\nTraining complete! Best val accuracy: {best_val_acc:.1f}%")
    print(f"Model saved to: {MODEL_PATH}")

    # ====== Final evaluation ======
    checkpoint = torch.load(MODEL_PATH, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"\n--- Per-class accuracy ---")
    class_correct = [0] * num_classes
    class_total = [0] * num_classes

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            for i in range(labels.size(0)):
                label = labels[i].item()
                class_total[label] += 1
                if predicted[i] == labels[i]:
                    class_correct[label] += 1

    for i, name in enumerate(class_names):
        acc = 100.0 * class_correct[i] / class_total[i] if class_total[i] > 0 else 0
        print(f"  {name}: {acc:.0f}% ({class_correct[i]}/{class_total[i]})")


if __name__ == "__main__":
    main()
