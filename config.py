"""
Configuration for the Street Accessibility Scoring System.

To get a Mapillary access token:
1. Go to https://www.mapillary.com/dashboard/developers
2. Create/register an application
3. Copy the client token
4. Paste it below or set the MAPILLARY_ACCESS_TOKEN environment variable
"""

import os
from pathlib import Path

# ── Project Paths ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
MAPILLARY_DIR = DATA_DIR / "mapillary"
MAPILLARY_IMAGES_DIR = MAPILLARY_DIR / "images"
MAPILLARY_ANNOTATIONS_DIR = MAPILLARY_DIR / "annotations"
MODELS_DIR = PROJECT_ROOT / "models"

# ── Mapillary API ──────────────────────────────────────────────
MAPILLARY_ACCESS_TOKEN = os.environ.get(
    "MAPILLARY_ACCESS_TOKEN",
    ""  # Set via: export MAPILLARY_ACCESS_TOKEN="your_token_here"
)
MAPILLARY_GRAPH_API = "https://graph.mapillary.com"
MAPILLARY_TILES_API = "https://tiles.mapillary.com/maps/vtp/mly1_public/2"

# ── Target cities/locations for image download ─────────────────
# Each entry: (name, west, south, east, north) bounding box
# These are curated locations with varied street accessibility conditions
DOWNLOAD_LOCATIONS = [
    # Well-accessible cities (expected high scores)
    ("amsterdam_center", 4.88, 52.36, 4.91, 52.38),
    ("copenhagen_center", 12.56, 55.67, 12.59, 55.69),
    ("tokyo_shibuya", 139.69, 35.65, 139.71, 35.67),
    ("portland_downtown", -122.69, 45.51, -122.67, 45.53),

    # Mixed accessibility
    ("new_york_manhattan", -73.99, 40.74, -73.97, 40.76),
    ("london_westminster", -0.14, 51.50, -0.12, 51.52),
    ("sydney_cbd", 151.20, -33.87, 151.22, -33.86),
    ("berlin_mitte", 13.38, 52.51, 13.40, 52.53),

    # Lower accessibility (developing areas, older infrastructure)
    ("mumbai_colaba", 72.82, 18.90, 72.84, 18.93),
    ("cairo_downtown", 31.23, 30.04, 31.25, 30.06),
    ("lagos_island", 3.38, 6.44, 3.41, 6.46),
    ("bogota_center", -74.09, 4.59, -74.07, 4.61),
]

# How many images to download per location
IMAGES_PER_LOCATION = 25

# ── Segmentation / Labeling Config ─────────────────────────────
# DeepLabV3 COCO-pretrained class names (21 classes, index = class id)
COCO_CLASSES = [
    "__background__", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair",
    "cow", "diningtable", "dog", "horse", "motorbike",
    "person", "pottedplant", "sheep", "sofa", "train",
    "tvmonitor"
]

# Accessibility-relevant COCO classes and their impact
# Positive = makes area more accessible/walkable, Negative = less accessible
ACCESSIBILITY_SIGNALS = {
    "person": +0.15,        # People walking = walkable area
    "bicycle": +0.05,       # Bike-friendly = often accessible
    "car": -0.05,           # Cars dominate = less pedestrian-friendly
    "bus": +0.02,           # Public transit access
    "motorbike": -0.03,     # Motor traffic
    "pottedplant": +0.03,   # Greenery = pleasant walking environment
    "chair": +0.02,         # Seating = rest opportunities
    "dog": +0.02,           # Dog walkers = walkable neighborhood
}

# Base score (neutral street)
BASE_ACCESSIBILITY_SCORE = 0.5

# ── Training Config ────────────────────────────────────────────
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
BATCH_SIZE = 8
NUM_EPOCHS = 20
LEARNING_RATE = 1e-3
IMAGE_SIZE = 224

# Ensure directories exist
for d in [IMAGES_DIR, MAPILLARY_IMAGES_DIR, MAPILLARY_ANNOTATIONS_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)
