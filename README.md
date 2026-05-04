# 🍽️ AI-Based Food Calorie Detector

An ML-powered application that identifies food items from images and estimates their calorie and nutritional values using deep learning.

## 🎯 Features

- 📸 **Food Image Classification** — Upload an image, get instant food identification
- 🔥 **Calorie Estimation** — Per-serving calorie count from nutrition database
- 🥗 **Macronutrient Breakdown** — Protein, Carbs, Fats, Fiber visualization
- 🏆 **Top-5 Predictions** — See confidence scores for top predictions
- 📊 **Daily Calorie Tracker** — Log meals and track daily intake
- ⚡ **Premium Dark UI** — Beautiful Streamlit interface with animations

## 🧠 Tech Stack

| Component | Technology |
|-----------|-----------|
| ML Framework | PyTorch |
| Model | ResNet18 (Transfer Learning) |
| Dataset | Food-101 (15-class subset) |
| Frontend | Streamlit |
| Image Processing | Pillow, OpenCV |
| Data Storage | SQLite |
| Visualization | Matplotlib |

## 🍕 Supported Food Categories (10 classes)

Chicken Curry • Chicken Wings • Fried Rice • Grilled Salmon • Hamburger • Ice Cream • Pizza • Ramen • Steak • Sushi

## 🛠️ Installation & Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Data

```bash
python download_data.py
```

This will download a 160MB 10-class subset of the Food-101 dataset.

### 3. Train the Model

```bash
python train.py
```

This will:
- Load the 10-class dataset.
- Train ResNet18 with transfer learning.
- Save model to `model/food_model.pth`.
- Generate `model/class_names.json`.

**Training time:** ~5-10 minutes.

### 4. Run the Application

```bash
streamlit run app.py
```

## 📁 Project Structure

```
food-calorie-detector/
├── .streamlit/
│   └── config.toml          # Dark theme config
├── model/
│   ├── food_model.pth       # Trained model weights
│   ├── class_names.json     # Class index mapping
│   ├── confusion_matrix.png # Evaluation plot
│   └── training_history.png # Training curves
├── data/
│   ├── nutrition.csv        # Nutrition lookup table
│   └── calorie_tracker.db   # SQLite DB (runtime)
├── app.py                   # Streamlit application
├── train.py                 # Model training script
├── utils.py                 # Helper functions
├── tracker.py               # Daily calorie tracking
├── requirements.txt         # Dependencies
└── README.md
```

## ⚙️ Model Details

- **Architecture:** ResNet18 with modified FC head
- **Training Strategy:** Two-phase transfer learning
  - Phase A: Frozen backbone, train FC head (5 epochs)
  - Phase B: Unfreeze layer4 + FC, fine-tune (10 epochs, early stopping)
- **Data Augmentation:** RandomResizedCrop, HorizontalFlip, Rotation, ColorJitter
- **Input Size:** 224×224 RGB images
- **Normalization:** ImageNet mean/std

## 👥 Team

- **Member 1:** ML Model (training, preprocessing, prediction)
- **Member 2:** UI Development (Streamlit, integration, testing)

## 🔮 Future Scope

- Multi-food detection using YOLOv8
- Portion size estimation with depth sensors
- Mobile application (Flutter/React Native)
- Voice-based food logging
