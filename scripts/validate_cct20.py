
import json
from pathlib import Path
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parent.parent
CCT20_DIR = PROJECT_DIR / "dataset" / "CCT20"
IMAGE_DIR = CCT20_DIR / "eccv_18_all_images_sm"
ANNOTATION_DIR = CCT20_DIR / "eccv_18_annotation_files"

JSON_FILES = [
    "train_annotations.json",
    "cis_val_annotations.json",
    "trans_val_annotations.json",
    "cis_test_annotations.json",
    "trans_test_annotations.json",
]


def load_json(path):
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def main():
    print("=" * 65)
    print("CCT20 ANNOTATION VALIDATION")
    print("=" * 65)

    if not IMAGE_DIR.is_dir():
        print("ERROR: Image folder not found:", IMAGE_DIR)
        return

    if not ANNOTATION_DIR.is_dir():
        print("ERROR: Annotation folder not found:", ANNOTATION_DIR)
        return

    # Index image files using their filename and stem.
    image_names = set()
    image_stems = set()

    for path in IMAGE_DIR.iterdir():
        if path.is_file():
            image_names.add(path.name)
            image_stems.add(path.stem)

    print("Image files available:", len(image_names))

    all_split_ids = {}
    all_split_names = {}
    overall_errors = 0

    for filename in JSON_FILES:
        path = ANNOTATION_DIR / filename

        print("\n" + "-" * 65)
        print("FILE:", filename)

        if not path.is_file():
            print("ERROR: Annotation file not found.")
            overall_errors += 1
            continue

        try:
            data = load_json(path)
        except (OSError, json.JSONDecodeError, UnicodeError) as error:
            print("ERROR: Could not load JSON:", error)
            overall_errors += 1
            continue

        images = data.get("images", [])
        annotations = data.get("annotations", [])
        categories = data.get("categories", [])

        category_names = {
            category.get("id"): category.get("name", "UNKNOWN")
            for category in categories
        }

        print("Images listed:", len(images))
        print("Annotations listed:", len(annotations))
        print("Categories:", len(categories))
        print("Category ID -> name:")
        for category_id, name in sorted(
            category_names.items(),
            key=lambda item: str(item[0])
        ):
            print(f"  {category_id} -> {name}")

        # Check duplicate image IDs and filenames.
        image_ids = [
            item.get("id") for item in images
            if item.get("id") is not None
        ]
        filenames = [
            item.get("file_name") for item in images
            if item.get("file_name")
        ]

        duplicate_ids = len(image_ids) - len(set(image_ids))
        duplicate_names = len(filenames) - len(set(filenames))

        print("Duplicate image IDs within file:", duplicate_ids)
        print("Duplicate filenames within file:", duplicate_names)

        all_split_ids[filename] = set(image_ids)
        all_split_names[filename] = set(filenames)

        # Verify annotation references and species labels.
        image_by_id = {
            item.get("id"): item for item in images
            if item.get("id") is not None
        }

        missing_image_refs = 0
        missing_category_refs = 0
        missing_bbox = 0
        invalid_bbox = 0
        out_of_bounds_bbox = 0
        category_counts = Counter()

        for annotation in annotations:
            image_id = annotation.get("image_id")
            category_id = annotation.get("category_id")

            if image_id not in image_by_id:
                missing_image_refs += 1

            if category_id not in category_names:
                missing_category_refs += 1

            category_counts[
                category_names.get(category_id, "UNKNOWN")
            ] += 1

            bbox = annotation.get("bbox")

            # Some annotation files may not contain bounding boxes.
            if bbox is None:
                missing_bbox += 1
                continue

            if (
                not isinstance(bbox, list)
                or len(bbox) != 4
                or any(
                    not isinstance(value, (int, float))
                    for value in bbox
                )
            ):
                invalid_bbox += 1
                continue

            x, y, width, height = bbox

            if (
                width <= 0
                or height <= 0
                or x < 0
                or y < 0
            ):
                invalid_bbox += 1
                continue

            record = image_by_id.get(image_id)

            if record is not None:
                image_width = record.get("width")
                image_height = record.get("height")

                if (
                    isinstance(image_width, (int, float))
                    and isinstance(image_height, (int, float))
                    and (
                        x + width > image_width + 1
                        or y + height > image_height + 1
                    )
                ):
                    out_of_bounds_bbox += 1

        print("Annotations with missing image references:",
              missing_image_refs)
        print("Annotations with unknown category IDs:",
              missing_category_refs)
        print("Annotations without bbox:", missing_bbox)
        print("Malformed or invalid bboxes:", invalid_bbox)
        print("Bboxes outside image dimensions:", out_of_bounds_bbox)

        print("Annotation counts by category:")
        for name, count in sorted(category_counts.items()):
            print(f"  {name}: {count}")

        # Verify image files exist for the listed image records.
        missing_files = 0
        examples = []

        for record in images:
            name = record.get("file_name")

            if not name or Path(name).name not in image_names:
                missing_files += 1
                if len(examples) < 5:
                    examples.append(name)

        print("Image records with missing image files:", missing_files)

        if examples:
            print("Missing filename examples:", examples)

    # Compare supplied split memberships.
    print("\n" + "=" * 65)
    print("CROSS-SPLIT OVERLAP CHECK")
    print("=" * 65)

    filenames = list(all_split_ids.keys())

    for i in range(len(filenames)):
        for j in range(i + 1, len(filenames)):
            first = filenames[i]
            second = filenames[j]

            common_ids = all_split_ids[first] & all_split_ids[second]
            common_names = (
                all_split_names[first] & all_split_names[second]
            )

            print(f"{first} vs {second}")
            print("  Shared image IDs:", len(common_ids))
            print("  Shared filenames:", len(common_names))

    print("\nValidation report finished.")
    print("No dataset files were modified.")
    print("=" * 65)


if __name__ == "__main__":
    main()
