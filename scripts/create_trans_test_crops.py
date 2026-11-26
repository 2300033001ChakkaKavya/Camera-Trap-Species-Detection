
import json
import csv
import math
from pathlib import Path
from collections import Counter
from PIL import Image


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

IMAGE_DIR = (
    PROJECT_DIR / "dataset" / "CCT20" /
    "eccv_18_all_images_sm"
)

ANNOTATION_FILE = (
    PROJECT_DIR / "dataset" / "CCT20" /
    "eccv_18_annotation_files" /
    "trans_test_annotations.json"
)

OUTPUT_DIR = (
    PROJECT_DIR / "dataset" / "CCT20" /
    "processed" / "trans_test_crops"
)

MANIFEST_FILE = (
    OUTPUT_DIR / "trans_test_crops_manifest.csv"
)

LABELS_FILE = (
    PROJECT_DIR / "models" /
    "species_labels_improved.json"
)

PADDING_RATIO = 0.15

EXCLUDED_CLASSES = {"empty", "car", "unknown"}


# --------------------------------------------------
# 2. MAIN FUNCTION
# --------------------------------------------------

def main():

    print("=" * 65)
    print("TRANS TEST CROP GENERATION")
    print("=" * 65)

    # Prevent accidental overwriting.
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        print("\nSTOP: Output folder already contains files.")
        print("Review or rename the folder before rerunning:")
        print(OUTPUT_DIR)
        return

    if not ANNOTATION_FILE.is_file():
        raise FileNotFoundError(ANNOTATION_FILE)

    if not LABELS_FILE.is_file():
        raise FileNotFoundError(
            f"Model labels file not found: {LABELS_FILE}"
        )

    # Load the selected model's class labels.
    with LABELS_FILE.open("r", encoding="utf-8") as file:
        class_names = json.load(file)

    allowed_species = set(class_names)

    print("\nModel species classes:", len(class_names))
    print("Classes:", class_names)

    # Load TRANS test annotations.
    with ANNOTATION_FILE.open(
        "r", encoding="utf-8"
    ) as file:
        data = json.load(file)

    categories = {
        item["id"]: item["name"]
        for item in data["categories"]
    }

    images = {
        str(item["id"]): item
        for item in data["images"]
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    skipped = Counter()
    manifest_rows = []

    # --------------------------------------------------
    # 3. PROCESS ANNOTATIONS
    # --------------------------------------------------

    for index, annotation in enumerate(data["annotations"]):

        if index % 2000 == 0:
            print(
                f"Processing annotation "
                f"{index}/{len(data['annotations'])}"
            )

        image_id = str(annotation.get("image_id"))

        category_id = annotation.get("category_id")

        species = categories.get(category_id, "unknown")

        # Exclude non-animal classes.
        if species.lower() in EXCLUDED_CLASSES:
            skipped["excluded_class"] += 1
            continue

        # Keep only classes supported by the selected classifier.
        if species not in allowed_species:
            skipped["species_not_in_model"] += 1
            continue

        # Validate bounding box.
        bbox = annotation.get("bbox")

        if not isinstance(bbox, list) or len(bbox) != 4:
            skipped["missing_or_invalid_bbox"] += 1
            continue

        try:
            x, y, width, height = map(float, bbox)

            if not all(
                math.isfinite(v)
                for v in (x, y, width, height)
            ):
                skipped["invalid_bbox_values"] += 1
                continue

            if width <= 0 or height <= 0:
                skipped["invalid_bbox_values"] += 1
                continue

        except (ValueError, TypeError):
            skipped["invalid_bbox_values"] += 1
            continue

        # Find corresponding image information.
        image_info = images.get(image_id)

        if image_info is None:
            skipped["missing_image_metadata"] += 1
            continue

        filename = Path(image_info["file_name"]).name

        image_path = IMAGE_DIR / filename

        if not image_path.is_file():
            skipped["missing_image_file"] += 1
            continue

        try:

            # Read original image.
            with Image.open(image_path) as original:
                image = original.convert("RGB")

            image_w, image_h = image.size

            meta_w = float(image_info["width"])
            meta_h = float(image_info["height"])

            if meta_w <= 0 or meta_h <= 0:
                skipped["invalid_image_dimensions"] += 1
                continue

            # Reject original boxes outside metadata dimensions.
            tolerance = 1e-6

            if (
                x < -tolerance
                or y < -tolerance
                or x + width > meta_w + tolerance
                or y + height > meta_h + tolerance
            ):
                skipped["out_of_bounds_bbox"] += 1
                continue

            # Scale coordinates to actual image dimensions.
            scale_x = image_w / meta_w
            scale_y = image_h / meta_h

            x *= scale_x
            y *= scale_y
            width *= scale_x
            height *= scale_y

            # Add 15% padding on each side.
            pad_x = width * PADDING_RATIO
            pad_y = height * PADDING_RATIO

            left = max(
                0, math.floor(x - pad_x)
            )

            top = max(
                0, math.floor(y - pad_y)
            )

            right = min(
                image_w,
                math.ceil(x + width + pad_x)
            )

            bottom = min(
                image_h,
                math.ceil(y + height + pad_y)
            )

            # Validate final crop dimensions.
            if right <= left or bottom <= top:
                skipped["invalid_crop"] += 1
                continue

            crop = image.crop(
                (left, top, right, bottom)
            )

            if crop.width < 2 or crop.height < 2:
                skipped["small_crop"] += 1
                continue

            # Create species folder.
            species_folder = OUTPUT_DIR / species

            species_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            annotation_id = str(
                annotation.get("id", index)
            )

            crop_name = (
                f"{Path(filename).stem}"
                f"_ann{annotation_id}.jpg"
            )

            crop_path = species_folder / crop_name

            if crop_path.exists():
                skipped["duplicate_output"] += 1
                continue

            # Save crop without resizing.
            crop.save(crop_path, quality=95)

            # Add information to manifest.
            manifest_rows.append({
                "crop_path": str(
                    crop_path.relative_to(PROJECT_DIR)
                ),
                "species": species,
                "source_image": filename,
                "image_id": image_id,
                "annotation_id": annotation_id,
                "bbox_x": left,
                "bbox_y": top,
                "bbox_width": right - left,
                "bbox_height": bottom - top,
                "split": "trans_test"
            })

            counts[species] += 1

        except (OSError, ValueError, TypeError, KeyError) as error:

            skipped["processing_error"] += 1

            print(
                f"Error processing {filename}: {error}"
            )

    # --------------------------------------------------
    # 4. SAVE CSV MANIFEST
    # --------------------------------------------------

    fieldnames = [
        "crop_path",
        "species",
        "source_image",
        "image_id",
        "annotation_id",
        "bbox_x",
        "bbox_y",
        "bbox_width",
        "bbox_height",
        "split"
    ]

    with MANIFEST_FILE.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(manifest_rows)

    # --------------------------------------------------
    # 5. PRINT SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("TRANS TEST CROP GENERATION COMPLETED")
    print("=" * 65)

    print("Total annotations:", len(data["annotations"]))
    print("Successfully generated crops:", len(manifest_rows))
    print("Species represented:", len(counts))

    print("\nCrops per species:")

    for species, count in sorted(counts.items()):
        print(f"  {species}: {count}")

    print("\nSkipped records:")

    for reason, count in sorted(skipped.items()):
        print(f"  {reason}: {count}")

    print("\nOutput folder:", OUTPUT_DIR)
    print("Manifest file:", MANIFEST_FILE)
    print("Padding per side:", PADDING_RATIO * 100, "%")

    print("\nOriginal annotations and models were not modified.")
    print("Training and validation datasets were not modified.")


if __name__ == "__main__":
    main()
