"""
Phase 2: Generate accessibility labels for street-view images.

Uses a pretrained DeepLabV3 semantic segmentation model to detect
accessibility-relevant features in each image, then computes an
accessibility score based on a configurable rubric.

Usage:
    # Label all images in data/mapillary/images/
    python scripts/generate_labels.py

    # Label images from a specific directory
    python scripts/generate_labels.py --input data/images/

    # Also label your original hand-collected images
    python scripts/generate_labels.py --input data/images/ --output data/labels_generated.json

Output:
    JSON annotation files in data/mapillary/annotations/ (one per image)
    + a combined labels CSV for easy training
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.models.segmentation as seg_models
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    ACCESSIBILITY_SIGNALS,
    BASE_ACCESSIBILITY_SCORE,
    COCO_CLASSES,
    MAPILLARY_ANNOTATIONS_DIR,
    MAPILLARY_IMAGES_DIR,
    IMAGES_DIR,
)


def load_segmentation_model(device):
    """Load pretrained DeepLabV3 with ResNet101 backbone."""
    print("Loading DeepLabV3-ResNet101 segmentation model...")
    model = seg_models.deeplabv3_resnet101(pretrained=True)
    model.eval()
    model.to(device)
    print(f"  ✅ Model loaded on {device}")
    return model


def get_transform():
    """Preprocessing transform for the segmentation model."""
    return transforms.Compose([
        transforms.Resize((520, 520)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def segment_image(model, image_path, transform, device):
    """
    Run semantic segmentation on a single image.

    Returns:
        dict with class pixel percentages and raw segmentation map
    """
    # Load and preprocess
    img = Image.open(image_path).convert("RGB")
    original_size = img.size  # (W, H)
    input_tensor = transform(img).unsqueeze(0).to(device)

    # Run inference
    with torch.no_grad():
        output = model(input_tensor)["out"]

    # Get predictions (argmax over class dimension)
    pred = output.argmax(dim=1).squeeze().cpu().numpy()

    # Calculate pixel percentages for each class
    total_pixels = pred.size
    class_percentages = {}

    for class_idx, class_name in enumerate(COCO_CLASSES):
        if class_name == "__background__":
            continue
        pixel_count = int(np.sum(pred == class_idx))
        if pixel_count > 0:
            percentage = round(pixel_count / total_pixels, 4)
            class_percentages[class_name] = percentage

    return class_percentages, original_size


def compute_accessibility_score(class_percentages):
    """
    Compute accessibility score from segmentation results.

    Uses the scoring rubric defined in config.py:
    - Start with a base score of 0.5
    - Add/subtract based on detected features and their pixel coverage
    - Clamp to [0, 1]

    Additional heuristics:
    - High person percentage → walkable area
    - High car percentage → car-dominated, less accessible
    - Presence of diverse classes → more developed area
    """
    score = BASE_ACCESSIBILITY_SCORE
    detected_features = {}

    # Apply signal-based scoring
    for class_name, signal_weight in ACCESSIBILITY_SIGNALS.items():
        if class_name in class_percentages:
            coverage = class_percentages[class_name]
            # Scale impact by coverage (more coverage = stronger signal)
            # Use sqrt to dampen extreme values
            impact = signal_weight * np.sqrt(coverage) * 3
            score += impact
            detected_features[class_name] = {
                "coverage": round(coverage, 4),
                "impact": round(impact, 4),
            }

    # Heuristic: Diversity bonus
    # More detected classes = more developed/structured area
    num_classes = len(class_percentages)
    if num_classes >= 5:
        score += 0.05
        detected_features["diversity_bonus"] = {"num_classes": num_classes, "impact": 0.05}
    elif num_classes >= 3:
        score += 0.02
        detected_features["diversity_bonus"] = {"num_classes": num_classes, "impact": 0.02}

    # Heuristic: Heavy car dominance penalty
    car_coverage = class_percentages.get("car", 0) + class_percentages.get("motorbike", 0)
    if car_coverage > 0.3:
        penalty = -0.1
        score += penalty
        detected_features["car_dominance_penalty"] = {
            "total_vehicle_coverage": round(car_coverage, 4),
            "impact": penalty,
        }

    # Heuristic: Person presence bonus (walkable neighborhood)
    person_coverage = class_percentages.get("person", 0)
    if person_coverage > 0.05:
        bonus = 0.08
        score += bonus
        detected_features["high_pedestrian_bonus"] = {
            "person_coverage": round(person_coverage, 4),
            "impact": bonus,
        }

    # Clamp score to [0, 1]
    score = max(0.0, min(1.0, score))

    return round(score, 4), detected_features


def process_image(model, image_path, transform, device):
    """Process a single image: segment → score → return annotation."""
    class_percentages, original_size = segment_image(
        model, image_path, transform, device
    )

    score, features = compute_accessibility_score(class_percentages)

    annotation = {
        "image": image_path.name,
        "image_path": str(image_path),
        "image_size": {"width": original_size[0], "height": original_size[1]},
        "segmentation": class_percentages,
        "accessibility_score": score,
        "scoring_details": features,
        "model_used": "deeplabv3_resnet101_coco",
        "score_type": "auto_generated",
    }

    return annotation


def find_all_images(input_dirs):
    """Find all JPG/PNG images in the given directories (recursively)."""
    image_extensions = {".jpg", ".jpeg", ".png"}
    images = []

    for input_dir in input_dirs:
        input_path = Path(input_dir)
        if not input_path.exists():
            print(f"  ⚠️  Directory not found: {input_dir}")
            continue

        for ext in image_extensions:
            images.extend(input_path.rglob(f"*{ext}"))
            images.extend(input_path.rglob(f"*{ext.upper()}"))

    # Deduplicate
    seen = set()
    unique = []
    for img in images:
        if img.name not in seen and not img.name.startswith("."):
            seen.add(img.name)
            unique.append(img)

    return sorted(unique)


def main():
    parser = argparse.ArgumentParser(
        description="Generate accessibility labels using semantic segmentation"
    )
    parser.add_argument(
        "--input",
        nargs="+",
        default=[str(MAPILLARY_IMAGES_DIR), str(IMAGES_DIR)],
        help="Input directories containing images",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(MAPILLARY_ANNOTATIONS_DIR),
        help="Directory for JSON annotation files",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="Path for combined CSV labels file",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device: mps/cuda/cpu (auto-detected if not set)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size (currently processes one at a time)",
    )
    args = parser.parse_args()

    # Auto-detect device
    if args.device:
        device = torch.device(args.device)
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"🔧 Device: {device}")

    # Find images
    print(f"\n📂 Searching for images in: {args.input}")
    images = find_all_images(args.input)
    print(f"   Found {len(images)} images")

    if not images:
        print("\n❌ No images found! Make sure you have images in the input directories.")
        print("   Run Phase 1 first: python scripts/download_mapillary.py")
        sys.exit(1)

    # Load model
    model = load_segmentation_model(device)
    transform = get_transform()

    # Process images
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_annotations = []
    csv_rows = []

    print(f"\n🔬 Processing {len(images)} images...")
    for image_path in tqdm(images, desc="Labeling"):
        try:
            annotation = process_image(model, image_path, transform, device)
            all_annotations.append(annotation)

            # Save individual JSON annotation
            json_path = output_dir / f"{image_path.stem}.json"
            with open(json_path, "w") as f:
                json.dump(annotation, f, indent=2)

            # Collect CSV row
            csv_rows.append({
                "image": annotation["image"],
                "score": annotation["accessibility_score"],
                "source": "auto_segmentation",
            })

        except Exception as e:
            print(f"\n  ⚠️  Error processing {image_path.name}: {e}")
            continue

    # Save combined annotations
    combined_path = output_dir / "all_annotations.json"
    with open(combined_path, "w") as f:
        json.dump(all_annotations, f, indent=2)

    # Save CSV labels
    csv_path = args.output_csv or str(output_dir.parent / "labels_auto.csv")
    import csv
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "score", "source"])
        writer.writeheader()
        writer.writerows(csv_rows)

    # Print summary
    print(f"\n{'='*60}")
    print(f"🎉 Labeling complete!")
    print(f"   Processed: {len(all_annotations)} images")
    print(f"   JSON annotations: {output_dir}/")
    print(f"   Combined JSON: {combined_path}")
    print(f"   CSV labels: {csv_path}")

    if all_annotations:
        scores = [a["accessibility_score"] for a in all_annotations]
        print(f"\n📊 Score Distribution:")
        print(f"   Min:  {min(scores):.4f}")
        print(f"   Max:  {max(scores):.4f}")
        print(f"   Mean: {np.mean(scores):.4f}")
        print(f"   Std:  {np.std(scores):.4f}")

    print(f"\n   Next step: Train the model:")
    print(f"   python scripts/train_model.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
