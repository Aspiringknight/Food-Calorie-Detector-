"""
utils.py — Utility Functions for Food Calorie Detector
======================================================
Provides model loading, image preprocessing, prediction, and nutrition lookup.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


# ──────────────────────────────────────────────────────────────
# Image Preprocessing
# ──────────────────────────────────────────────────────────────
def get_inference_transform():
    """Returns the transform pipeline for inference (same as validation)."""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def preprocess_image(image):
    """Preprocess a PIL Image for model inference.

    Args:
        image: PIL.Image object (any mode, any size)

    Returns:
        torch.Tensor of shape (1, 3, 224, 224)
    """
    # Ensure RGB
    if image.mode != "RGB":
        image = image.convert("RGB")

    transform = get_inference_transform()
    tensor = transform(image)
    return tensor.unsqueeze(0)  # Add batch dimension


# ──────────────────────────────────────────────────────────────
# Model Loading
# ──────────────────────────────────────────────────────────────
def load_model(model_path, class_names_path, device=None):
    """Load the trained food classification model and class mapping.

    Args:
        model_path: Path to the .pth model file
        class_names_path: Path to class_names.json
        device: torch.device (auto-detected if None)

    Returns:
        (model, class_names, device) tuple
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load class names
    with open(class_names_path, "r") as f:
        class_data = json.load(f)
    class_names = class_data["class_names"]
    num_classes = class_data["num_classes"]

    # Build model architecture (must match training)
    model = models.resnet18(weights=None)
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(num_features, num_classes),
    )

    # Load trained weights
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    return model, class_names, device


# ──────────────────────────────────────────────────────────────
# Prediction
# ──────────────────────────────────────────────────────────────
def predict(model, image, class_names, device):
    """Run prediction on a PIL Image.

    Args:
        model: Trained PyTorch model
        image: PIL.Image object
        class_names: List of class name strings
        device: torch.device

    Returns:
        dict with keys:
            - predicted_class: str (top prediction)
            - confidence: float (0-1)
            - top5: list of (class_name, confidence) tuples
    """
    # Preprocess
    input_tensor = preprocess_image(image).to(device)

    # Inference
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)

    probs = probabilities.cpu().numpy()[0]

    # Top-5 predictions
    top5_indices = np.argsort(probs)[::-1][:5]
    top5 = [(class_names[i], float(probs[i])) for i in top5_indices]

    predicted_class = top5[0][0]
    confidence = top5[0][1]

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "top5": top5,
    }


# ──────────────────────────────────────────────────────────────
# Nutrition Lookup
# ──────────────────────────────────────────────────────────────
def get_nutrition(class_name, csv_path="data/nutrition.csv"):
    """Look up nutritional information for a food class.

    Args:
        class_name: The predicted food class (e.g. "pizza")
        csv_path: Path to the nutrition CSV file

    Returns:
        dict with nutritional values, or None if not found
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return None

    df = pd.read_csv(csv_path)
    match = df[df["food_class"] == class_name]

    if match.empty:
        return None

    row = match.iloc[0]
    return {
        "food_class": row["food_class"],
        "calories": int(row["calories_kcal"]),
        "protein": float(row["protein_g"]),
        "carbs": float(row["carbs_g"]),
        "fats": float(row["fats_g"]),
        "fiber": float(row["fiber_g"]),
        "serving_size": row["serving_size"],
    }


def get_all_nutrition(csv_path="data/nutrition.csv"):
    """Load the full nutrition table as a DataFrame."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        return None
    return pd.read_csv(csv_path)
