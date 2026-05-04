"""
train.py — Food Calorie Detector Model Training Script
=====================================================
Trains a ResNet18 model using transfer learning on the 10-class subset.
Uses PyTorch ImageFolder to load data.

Usage:
    python train.py
"""

import json
import os
import time
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
IMAGE_SIZE = 224
BATCH_SIZE = 32
MODEL_DIR = Path("./model")
DATA_DIR = Path("./data/10_food_classes_10_percent")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ──────────────────────────────────────────────────────────────
# Data Transforms
# ──────────────────────────────────────────────────────────────
train_transforms = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

val_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ──────────────────────────────────────────────────────────────
# Model Builder
# ──────────────────────────────────────────────────────────────
def build_model(num_classes):
    model = models.resnet18(weights="DEFAULT")
    # Freeze backbone
    for param in model.parameters():
        param.requires_grad = False
    
    # Replace head
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(num_features, num_classes),
    )
    return model.to(DEVICE)

# ──────────────────────────────────────────────────────────────
# Training Functions
# ──────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total

def evaluate(model, loader, criterion):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return running_loss / total, correct / total, np.array(all_preds), np.array(all_labels)

# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def main():
    if not DATA_DIR.exists():
        print(f"❌ Data directory not found at {DATA_DIR}. Please run download_data.py first.")
        return

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Load Data
    print("[1/4] Loading datasets...")
    train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=train_transforms)
    test_ds = datasets.ImageFolder(DATA_DIR / "test", transform=val_transforms)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    class_names = train_ds.classes
    num_classes = len(class_names)
    print(f"  Found {num_classes} classes: {class_names}")

    # Build Model
    print("[2/4] Building ResNet18 model...")
    model = build_model(num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

    # Train Phase A (Head only)
    print("[3/4] Training head (5 epochs)...")
    history = {"train_acc": [], "val_acc": []}
    best_acc = 0.0

    for epoch in range(1, 6):
        t_loss, t_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        v_loss, v_acc, _, _ = evaluate(model, test_loader, criterion)
        history["train_acc"].append(t_acc)
        history["val_acc"].append(v_acc)
        print(f"  Epoch {epoch}/5 | Train Acc: {t_acc:.4f} | Val Acc: {v_acc:.4f}")
        
        if v_acc > best_acc:
            best_acc = v_acc
            torch.save(model.state_dict(), MODEL_DIR / "food_model.pth")

    # Fine-tuning Phase B (Optional but recommended)
    print("[4/4] Fine-tuning (5 epochs)...")
    for param in model.layer4.parameters():
        param.requires_grad = True
    optimizer = optim.Adam([
        {"params": model.layer4.parameters(), "lr": 1e-4},
        {"params": model.fc.parameters(), "lr": 5e-4}
    ])

    for epoch in range(6, 11):
        t_loss, t_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        v_loss, v_acc, _, _ = evaluate(model, test_loader, criterion)
        history["train_acc"].append(t_acc)
        history["val_acc"].append(v_acc)
        print(f"  Epoch {epoch}/10 | Train Acc: {t_acc:.4f} | Val Acc: {v_acc:.4f}")
        
        if v_acc > best_acc:
            best_acc = v_acc
            torch.save(model.state_dict(), MODEL_DIR / "food_model.pth")

    # Save mapping
    mapping = {"class_names": class_names, "num_classes": num_classes}
    with open(MODEL_DIR / "class_names.json", "w") as f:
        json.dump(mapping, f, indent=2)

    print(f"\n✅ Training complete! Best Val Acc: {best_acc:.4f}")
    print(f"Model saved to {MODEL_DIR / 'food_model.pth'}")

if __name__ == "__main__":
    main()
