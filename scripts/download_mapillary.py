"""
Phase 1: Download street-view images from Mapillary API v4.

Usage:
    # First, set your Mapillary access token:
    export MAPILLARY_ACCESS_TOKEN="your_token_here"

    # Then run:
    python scripts/download_mapillary.py

    # Or download from specific locations only:
    python scripts/download_mapillary.py --locations amsterdam_center tokyo_shibuya

    # Or download a specific number of images:
    python scripts/download_mapillary.py --per-location 50

To get a Mapillary access token:
    1. Go to https://www.mapillary.com/dashboard/developers
    2. Register an application
    3. Copy the client access token
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    DOWNLOAD_LOCATIONS,
    IMAGES_PER_LOCATION,
    MAPILLARY_ACCESS_TOKEN,
    MAPILLARY_GRAPH_API,
    MAPILLARY_TILES_API,
    MAPILLARY_IMAGES_DIR,
)


def get_image_ids_from_tiles(bbox, access_token, max_images=50):
    """
    Get image IDs from Mapillary vector tiles within a bounding box.

    Uses the vt2geojson library to parse Mapillary vector tiles.
    """
    try:
        import mercantile
        from vt2geojson.tools import vt_bytes_to_geojson
    except ImportError:
        print("ERROR: mercantile and vt2geojson are required.")
        print("Install with: pip install mercantile vt2geojson")
        sys.exit(1)

    west, south, east, north = bbox
    image_ids = []

    # Get tiles at zoom level 14 (good balance of coverage vs. detail)
    tiles = list(mercantile.tiles(west, south, east, north, zooms=14))
    print(f"  Querying {len(tiles)} tile(s)...")

    for tile in tiles:
        tile_url = (
            f"{MAPILLARY_TILES_API}/{tile.z}/{tile.x}/{tile.y}"
            f"?access_token={access_token}"
        )

        try:
            response = requests.get(tile_url, timeout=30)
            if response.status_code != 200:
                print(f"  Warning: Tile request failed (status {response.status_code})")
                continue

            # Parse the vector tile
            data = vt_bytes_to_geojson(
                response.content,
                tile.x, tile.y, tile.z,
                layer="image"
            )

            for feature in data.get("features", []):
                img_id = feature.get("properties", {}).get("id")
                if img_id:
                    image_ids.append(str(img_id))

                if len(image_ids) >= max_images:
                    return image_ids[:max_images]

        except Exception as e:
            print(f"  Warning: Error parsing tile: {e}")
            continue

        # Be nice to the API
        time.sleep(0.2)

    return image_ids[:max_images]


def get_image_url(image_id, access_token):
    """Get the download URL for a specific Mapillary image."""
    url = f"{MAPILLARY_GRAPH_API}/{image_id}"
    params = {"fields": "id,thumb_2048_url,captured_at,geometry,compass_angle"}
    headers = {"Authorization": f"OAuth {access_token}"}

    try:
        response = requests.get(url, params=params, headers=headers, timeout=30)
        if response.status_code == 200:
            return response.json()
        else:
            print(f"  Warning: Could not get metadata for image {image_id} "
                  f"(status {response.status_code})")
            return None
    except Exception as e:
        print(f"  Warning: Error fetching image metadata: {e}")
        return None


def download_image(url, save_path):
    """Download an image from a URL and save it."""
    try:
        response = requests.get(url, timeout=60, stream=True)
        if response.status_code == 200:
            with open(save_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            return True
        return False
    except Exception as e:
        print(f"  Warning: Download failed: {e}")
        return False


def download_from_location(name, bbox, access_token, max_images, output_dir):
    """Download images from a single location."""
    print(f"\n{'='*60}")
    print(f"📍 Location: {name}")
    print(f"   Bbox: {bbox}")
    print(f"   Target: {max_images} images")
    print(f"{'='*60}")

    # Create location subdirectory
    loc_dir = output_dir / name
    loc_dir.mkdir(parents=True, exist_ok=True)

    # Check how many images we already have
    existing = list(loc_dir.glob("*.jpg"))
    if len(existing) >= max_images:
        print(f"  ✅ Already have {len(existing)} images, skipping.")
        return len(existing)

    # Step 1: Get image IDs from tiles
    print("  Step 1: Finding images in area...")
    image_ids = get_image_ids_from_tiles(bbox, access_token, max_images * 2)
    print(f"  Found {len(image_ids)} image candidates")

    if not image_ids:
        print("  ⚠️  No images found in this area.")
        return 0

    # Step 2: Download images
    downloaded = 0
    metadata_list = []

    print("  Step 2: Downloading images...")
    for img_id in tqdm(image_ids, desc=f"  {name}"):
        if downloaded >= max_images:
            break

        save_path = loc_dir / f"{name}_{img_id}.jpg"
        if save_path.exists():
            downloaded += 1
            continue

        # Get image metadata and URL
        meta = get_image_url(img_id, access_token)
        if not meta or "thumb_2048_url" not in meta:
            continue

        # Download the image
        if download_image(meta["thumb_2048_url"], save_path):
            downloaded += 1
            metadata_list.append({
                "id": img_id,
                "filename": save_path.name,
                "location": name,
                "captured_at": meta.get("captured_at"),
                "geometry": meta.get("geometry"),
                "compass_angle": meta.get("compass_angle"),
            })

        # Rate limiting
        time.sleep(0.3)

    # Save metadata
    if metadata_list:
        meta_path = loc_dir / "metadata.json"
        with open(meta_path, "w") as f:
            json.dump(metadata_list, f, indent=2)

    print(f"  ✅ Downloaded {downloaded} images to {loc_dir}")
    return downloaded


def main():
    parser = argparse.ArgumentParser(
        description="Download street-view images from Mapillary API v4"
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Mapillary access token (or set MAPILLARY_ACCESS_TOKEN env var)",
    )
    parser.add_argument(
        "--locations",
        nargs="+",
        default=None,
        help="Specific location names to download (default: all)",
    )
    parser.add_argument(
        "--per-location",
        type=int,
        default=IMAGES_PER_LOCATION,
        help=f"Images per location (default: {IMAGES_PER_LOCATION})",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(MAPILLARY_IMAGES_DIR),
        help="Output directory for images",
    )
    args = parser.parse_args()

    # Get access token
    token = args.token or MAPILLARY_ACCESS_TOKEN
    if token == "YOUR_TOKEN_HERE" or not token:
        print("❌ ERROR: No Mapillary access token provided!")
        print()
        print("To get a token:")
        print("  1. Go to https://www.mapillary.com/dashboard/developers")
        print("  2. Register an application")
        print("  3. Copy the client access token")
        print()
        print("Then either:")
        print("  export MAPILLARY_ACCESS_TOKEN='your_token'")
        print("  OR")
        print("  python scripts/download_mapillary.py --token your_token")
        sys.exit(1)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Filter locations
    locations = DOWNLOAD_LOCATIONS
    if args.locations:
        loc_names = set(args.locations)
        locations = [loc for loc in locations if loc[0] in loc_names]
        if not locations:
            print(f"❌ No matching locations found. Available:")
            for loc in DOWNLOAD_LOCATIONS:
                print(f"  - {loc[0]}")
            sys.exit(1)

    # Download
    total_downloaded = 0
    print(f"🚀 Starting download from {len(locations)} locations")
    print(f"   Target: ~{len(locations) * args.per_location} images total")
    print(f"   Output: {output_dir}")

    for name, west, south, east, north in locations:
        count = download_from_location(
            name=name,
            bbox=(west, south, east, north),
            access_token=token,
            max_images=args.per_location,
            output_dir=output_dir,
        )
        total_downloaded += count

    print(f"\n{'='*60}")
    print(f"🎉 Done! Downloaded {total_downloaded} total images")
    print(f"   Saved to: {output_dir}")
    print(f"\n   Next step: Run label generation:")
    print(f"   python scripts/generate_labels.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
