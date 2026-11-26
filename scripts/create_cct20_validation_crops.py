
import csv
import json
from pathlib import Path
from collections import Counter
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent

ANNOTATION_DIR = (
    PROJECT_DIR / "dataset" / "CCT20" /
    "eccv_18_annotation_files"
)

IMAGE_DIR = (
    PROJECT_DIR / "dataset" / "CCT20" /
    "eccv_18_all_images_sm"
)

OUTPUT_DIR = (
    PROJECT_DIR / "dataset" / "CCT20" / "processed"
)

PADDING_RATIO = 0.15

# Keep the same classification categories as the training crops.
EXCLUDED_CLASSES = {"empty", "car", "unknown"}

PARTITIONS = {
    "cis_val": "cis_val_annotations.json",
    "trans_val": "trans_val_annotations.json",
}


def generate_crops(partition, annotation_file):
    annotation_path = ANNOTATION_DIR / annotation_file
    output_folder = OUTPUT_DIR / f"{partition}_crops"
    manifest_path = output_folder / "validation_crops_manifest.csv"

    if output_folder.exists() and any(output_folder.iterdir()):
        print(f"\nSkipping {partition}: output folder is not empty.")
        print("Review or rename this folder before rerunning:")
        print(output_folder)
        return

    output_folder.mkdir(parents=True, exist_ok=True)

    with annotation_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    categories = {
        item["id"]: item["name"]
        for item in data["categories"]
    }

    images = {
        str(item["id"]): item
        for item in data["images"]
    }

    counts = Counter()
    rows = []

    for annotation in data["annotations"]:
        image_id = str(annotation["image_id"])
        category_id = annotation["category_id"]
        species = categories.get(category_id, "unknown")

        if species.lower() in EXCLUDED_CLASSES:
            counts["excluded_class"] += 1
            continue

        bbox = annotation.get("bbox")

        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or bbox[2] <= 0
            or bbox[3] <= 0
        ):
            counts["missing_or_invalid_bbox"] += 1
            continue

        image_info = images.get(image_id)

        if image_info is None:
            counts["missing_image_metadata"] += 1
            continue

        image_path = IMAGE_DIR / image_info["file_name"]

        if not image_path.is_file():
            counts["missing_image_file"] += 1
            continue

        try:
            with Image.open(image_path) as original:
                image = original.convert("RGB")

            image_w, image_h = image.size
            meta_w = image_info["width"]
            meta_h = image_info["height"]

            # Convert annotation coordinates to actual image dimensions.
            scale_x = image_w / meta_w
            scale_y = image_h / meta_h

            x, y, w, h = bbox
            x1 = x * scale_x
            y1 = y * scale_y
            x2 = (x + w) * scale_x
            y2 = (y + h) * scale_y

            # Add 15% padding on each side.
            pad_x = (x2 - x1) * PADDING_RATIO
            pad_y = (y2 - y1) * PADDING_RATIO

            x1 = max(0, int(x1 - pad_x))
            y1 = max(0, int(y1 - pad_y))
            x2 = min(image_w, int(x2 + pad_x))
            y2 = min(image_h, int(y2 + pad_y))

            if x2 <= x1 or y2 <= y1:
                counts["invalid_crop"] += 1
                continue

            crop = image.crop((x1, y1, x2, y2))

            if crop.width < 2 or crop.height < 2:
                counts["invalid_crop"] += 1
                continue

            species_folder = output_folder / species
            species_folder.mkdir(parents=True, exist_ok=True)

            crop_name = (
                f"{image_id}_ann{annotation['id']}.jpg"
            )
            crop_path = species_folder / crop_name
            crop.save(crop_path, quality=95)

            rows.append({
                "crop_path": str(
                    crop_path.relative_to(PROJECT_DIR)
                ),
                "species": species,
                "source_image": image_info["file_name"],
                "image_id": image_id,
                "annotation_id": str(annotation["id"]),
                "bbox_x": x1,
                "bbox_y": y1,
                "bbox_width": x2 - x1,
                "bbox_height": y2 - y1,
                "split": partition,
            })

            counts[species] += 1

        except (OSError, ValueError, KeyError) as error:
            counts["processing_error"] += 1
            print(
                f"Could not process {image_path}: {error}"
            )

    fieldnames = [
        "crop_path", "species", "source_image", "image_id",
        "annotation_id", "bbox_x", "bbox_y",
        "bbox_width", "bbox_height", "split"
    ]

    with manifest_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    species_counts = {
        key: value
        for key, value in counts.items()
        if key not in {
            "excluded_class",
            "missing_or_invalid_bbox",
            "missing_image_metadata",
            "missing_image_file",
            "invalid_crop",
            "processing_error",
        }
    }

    print("\n" + "=" * 55)
    print(f"{partition.upper()} CROPS GENERATED")
    print("=" * 55)
    print("Crops created:", len(rows))
    print("Species represented:", len(species_counts))

    for species, count in sorted(species_counts.items()):
        print(f"  {species}: {count}")

    print("\nSkipped records:")
    print("  Excluded classes:", counts["excluded_class"])
    print("  Missing/invalid boxes:",
          counts["missing_or_invalid_bbox"])
    print("  Missing image metadata:",
          counts["missing_image_metadata"])
    print("  Missing image files:",
          counts["missing_image_file"])
    print("  Invalid crops:", counts["invalid_crop"])
    print("  Processing errors:", counts["processing_error"])

    print("\nCrop folder:", output_folder)
    print("Manifest:", manifest_path)


def main():
    for partition, filename in PARTITIONS.items():
        generate_crops(partition, filename)


if __name__ == "__main__":
    main()
