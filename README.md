# StreetAccess: Automated Street Accessibility Scoring via Computer Vision

A fully automated pipeline for scoring street-level accessibility from street-view imagery using semantic segmentation-guided transfer learning. **Zero manual annotation required.**

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)
![License](https://img.shields.io/badge/License-MIT-green)

## Overview

This project addresses the challenge of assessing street accessibility — typically an expensive manual audit process — by building an end-to-end computer vision pipeline that:

1. **Downloads** street-view images from [Mapillary](https://www.mapillary.com/) covering 12 cities across 6 continents
2. **Auto-labels** images using DeepLabV3 semantic segmentation + a rule-based accessibility scoring rubric
3. **Trains** a lightweight ResNet18 model via transfer learning to predict accessibility scores (0–1)

### Key Results

| Metric | Before (15 images) | After (315 images) |
|--------|--------------------|--------------------|
| **R²** | -0.68 | **0.70** |
| MAE | 0.127 | **0.030** |
| RMSE | 0.173 | **0.042** |

## Architecture

```
Street Image → DeepLabV3 (Segmentation) → Scoring Rubric → Auto-Label
                                                              ↓
Street Image → ResNet18 (Transfer Learning) → Accessibility Score (0–1)
```

The pipeline uses a **two-stage transfer learning** approach:
- **Stage 1 (Teacher):** Pretrained DeepLabV3-ResNet101 segments street scenes into semantic classes (person, car, bicycle, etc.)
- **Stage 2 (Student):** Pretrained ResNet18 learns to map raw images → accessibility scores using auto-generated labels

## Project Structure

```
street-accessibility/
├── config.py                          # Central configuration
├── requirements.txt                   # Dependencies
├── run_pipeline.sh                    # One-command pipeline runner
├── scripts/
│   ├── download_mapillary.py          # Phase 1: Image acquisition
│   ├── generate_labels.py             # Phase 2: Auto-labeling
│   └── train_model.py                 # Phase 3: Model training
├── data/
│   ├── images/                        # Sample images
│   ├── labels.csv                     # Original manual labels
│   └── mapillary/
│       ├── images/                    # Downloaded images (gitignored)
│       └── annotations/              # JSON labels
├── models/                            # Saved model weights (gitignored)
└── notebook/
    └── accessibility_model.ipynb      # Original exploration notebook
```

## Quick Start

### Prerequisites
- Python 3.10+
- Mapillary API access token ([get one here](https://www.mapillary.com/dashboard/developers))

### Setup

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/street-accessibility.git
cd street-accessibility

# Install dependencies
pip install -r requirements.txt

# Set your Mapillary token
export MAPILLARY_ACCESS_TOKEN="your_token_here"
# Or edit config.py directly
```

### Run the Full Pipeline

```bash
bash run_pipeline.sh
```

Or run each step individually:

```bash
# 1. Download images from 12 cities
python scripts/download_mapillary.py --per-location 25

# 2. Generate accessibility labels via segmentation
python scripts/generate_labels.py

# 3. Train the model
python scripts/train_model.py --epochs 20 --unfreeze-layers 1
```

### Inference (Score a New Image)

```python
import torch
from PIL import Image
from torchvision import transforms, models
from torchvision.models import ResNet18_Weights
import torch.nn as nn

# Load model
model = models.resnet18(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(0.3), nn.Linear(512, 128), nn.ReLU(),
    nn.Dropout(0.2), nn.Linear(128, 1), nn.Sigmoid()
)
checkpoint = torch.load("models/best_model.pth", map_location="cpu")
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Score an image
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
img = Image.open("your_image.jpg").convert("RGB")
score = model(transform(img).unsqueeze(0)).item()
print(f"Accessibility Score: {score:.4f}")
```

## Scoring Rubric

The auto-labeling system uses semantic segmentation to detect features and compute scores:

| Feature | Impact | Rationale |
|---------|--------|-----------|
| People walking | +positive | Indicates walkable area |
| Bicycles | +positive | Bike-friendly = accessible |
| Public transit | +positive | Transit access |
| Greenery | +positive | Pleasant walking environment |
| Cars dominant | −negative | Car-dominated = less accessible |
| Scene diversity | +bonus | More developed infrastructure |

## Data Coverage

Images from 12 cities across 6 continents:

| Region | Cities | Expected Accessibility |
|--------|--------|----------------------|
| Europe | Amsterdam, Copenhagen, London, Berlin | High–Mixed |
| North America | Portland, New York | High–Mixed |
| Asia-Pacific | Tokyo, Sydney, Mumbai | High–Lower |
| Africa | Cairo, Lagos | Lower |
| South America | Bogota | Lower |

## Technologies

- **PyTorch** / **torchvision** — Deep learning framework
- **DeepLabV3-ResNet101** — Semantic segmentation (auto-labeling)
- **ResNet18** — Accessibility score regression (transfer learning)
- **Mapillary API v4** — Street-view image source
- **Apple MPS / CUDA** — GPU acceleration

## Future Work

- [ ] Scale to 1000+ images for stronger generalization
- [ ] Accessibility-specific segmentation model (sidewalks, curb ramps, tactile paving)
- [ ] Interactive web map visualization
- [ ] Temporal tracking (how accessibility changes over time)
- [ ] Validation against official ADA compliance data

## License

MIT License

## Acknowledgments

- [Mapillary](https://www.mapillary.com/) for the street-level imagery API
- [PyTorch](https://pytorch.org/) for the deep learning framework
- [torchvision](https://pytorch.org/vision/) for pretrained models
