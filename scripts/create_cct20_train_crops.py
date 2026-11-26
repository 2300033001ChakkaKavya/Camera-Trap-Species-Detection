
import json
import csv
import math
from pathlib import Path
from collections import Counter
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent

IMAGE_DIR = (
    PROJECT_DIR / "dataset" / "CCT20" / "eccv_18_all_images_sm"
)
ANNOTATION_DIR = (
    PROJECT_DIR / "dataset" / "CCT20" / "eccv_18_annotation_files"
)
ANNOTATION_FILE = ANNOTATION_DIR / "train_annotations.json"

# Save padded crops in a separate folder.
OUTPUT_DIR = (
    PROJECT_DIR / "dataset" / "CCT20" /
    "processed" / "train_crops_padded"
)
MANIFEST_FILE = OUTPUT_DIR / "train_crops_manifest.csv"

EXCLUDED_CLASSES = {"empty", "car", "unknown"}
PADDING_RATIO = 0.15


def main():
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        print("STOP: Output folder already contains files:")
        print(OUTPUT_DIR)
        print("Use a new empty output folder before running again.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with ANNOTATION_FILE.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)

    categories = {
        item["id"]: item["name"]
        for item in data["categories"]
    }
    images = {
        item["id"]: item
        for item in data["images"]
    }

    counts = Counter()
    skipped = Counter()
    manifest_rows = []
    dimension_cache = {}

    for annotation in data["annotations"]:
        category_id = annotation.get("category_id")
        species = categories.get(category_id, "unknown")

        if species in EXCLUDED_CLASSES:
            skipped["excluded_class"] += 1
            continue

        bbox = annotation.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            skipped["missing_bbox"] += 1
            continue

        try:
            x, y, width, height = map(float, bbox)

            if not all(
                math.isfinite(v) for v in (x, y, width, height)
            ):
                skipped["invalid_bbox"] += 1
                continue

            if width <= 0 or height <= 0:
                skipped["invalid_bbox"] += 1
                continue

            record = images.get(annotation.get("image_id"))
            if record is None:
                skipped["missing_image_record"] += 1
                continue

            filename = Path(record["file_name"]).name
            image_path = IMAGE_DIR / filename

            if not image_path.is_file():
                skipped["missing_image_file"] += 1
                continue

            meta_w = record.get("width")
            meta_h = record.get("height")

            if (
                not isinstance(meta_w, (int, float))
                or not isinstance(meta_h, (int, float))
                or meta_w <= 0
                or meta_h <= 0
            ):
                skipped["invalid_metadata_dimensions"] += 1
                continue

            if filename not in dimension_cache:
                with Image.open(image_path) as image:
                    dimension_cache[filename] = image.size

            image_w, image_h = dimension_cache[filename]

            # Scale annotation coordinates to actual image dimensions.
            scale_x = image_w / meta_w
            scale_y = image_h / meta_h

            x *= scale_x
            y *= scale_y
            width *= scale_x
            height *= scale_y

            # Add 15% padding on each side of the bounding box.
            pad_x = width * PADDING_RATIO
            pad_y = height * PADDING_RATIO

            # Expand the box and clip it to the image boundaries.
            left = max(
                0, min(image_w, math.floor(x - pad_x))
            )
            top = max(
                0, min(image_h, math.floor(y - pad_y))
            )
            right = max(
                0, min(image_w, math.ceil(x + width + pad_x))
            )
            bottom = max(
                0, min(image_h, math.ceil(y + height + pad_y))
            )

            if right <= left or bottom <= top:
                skipped["empty_crop_after_clipping"] += 1
                continue

            with Image.open(image_path) as image:
                image = image.convert("RGB")
                crop = image.crop((left, top, right, bottom))

            annotation_id = annotation.get("id")
            if annotation_id is None:
                annotation_id = len(manifest_rows)

            species_dir = OUTPUT_DIR / species
            species_dir.mkdir(parents=True, exist_ok=True)

            crop_name = (
                f"{Path(filename).stem}_ann{annotation_id}.jpg"
            )
            crop_path = species_dir / crop_name

            if crop_path.exists():
                skipped["duplicate_output"] += 1
                continue

            crop.save(crop_path, quality=95)

            manifest_rows.append({
                "crop_path": str(
                    crop_path.relative_to(PROJECT_DIR)
                ),
                "species": species,
                "source_image": filename,
                "image_id": record["id"],
                "annotation_id": annotation_id,
                "bbox_x": left,
                "bbox_y": top,
                "bbox_width": right - left,
                "bbox_height": bottom - top,
                "split": "train"
            })

            counts[species] += 1

        except (OSError, ValueError, TypeError) as error:
            skipped["image_processing_error"] += 1
            print(
                "Skipped annotation:",
                annotation.get("id"),
                error
            )

    fieldnames = [
        "crop_path", "species", "source_image", "image_id",
        "annotation_id", "bbox_x", "bbox_y", "bbox_width",
        "bbox_height", "split"
    ]

    with MANIFEST_FILE.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    print("\n" + "=" * 55)
    print("PADDED CCT20 TRAINING CROPS GENERATED")
    print("=" * 55)
    print("Crops created:", len(manifest_rows))
    print("Species represented:", len(counts))

    print("\nCrops per species:")
    for species, count in sorted(counts.items()):
        print(f"  {species}: {count}")

    print("\nSkipped records:")
    for reason, count in sorted(skipped.items()):
        print(f"  {reason}: {count}")

    print("\nCrop folder:", OUTPUT_DIR)
    print("Manifest file:", MANIFEST_FILE)
    print("Padding per side:", PADDING_RATIO * 100, "%")
    print("Only train_annotations.json was used.")
    print("Validation and test partitions were not modified.")


if __name__ == "__main__":
    main()
