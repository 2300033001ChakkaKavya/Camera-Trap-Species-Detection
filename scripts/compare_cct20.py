
import json
from pathlib import Path
from collections import Counter
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "dataset" / "CCT20" / "eccv_18_all_images_sm"
ANN_FILE = (
    ROOT / "dataset" / "CCT20" /
    "eccv_18_annotation_files" / "train_annotations.json"
)


def main():
    with ANN_FILE.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)

    images = {item["id"]: item for item in data["images"]}
    categories = {
        item["id"]: item["name"]
        for item in data["categories"]
    }

    counts = Counter()
    examples = []
    checked_images = set()

    for ann in data["annotations"]:
        species = categories.get(ann.get("category_id"), "unknown")

        if species in {"empty", "car", "unknown"}:
            continue

        bbox = ann.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            counts["missing_bbox"] += 1
            continue

        record = images.get(ann.get("image_id"))
        if record is None:
            counts["missing_image_record"] += 1
            continue

        filename = Path(record["file_name"]).name
        path = IMAGE_DIR / filename

        if not path.is_file():
            counts["missing_image_file"] += 1
            continue

        try:
            with Image.open(path) as im:
                actual_w, actual_h = im.size

            meta_w = record.get("width")
            meta_h = record.get("height")

            if (meta_w, meta_h) != (actual_w, actual_h):
                counts["dimension_mismatch"] += 1

            x, y, w, h = bbox

            if not all(
                isinstance(v, (int, float))
                for v in (x, y, w, h)
            ) or w <= 0 or h <= 0:
                counts["invalid_bbox"] += 1
                continue

            if filename not in checked_images:
                checked_images.add(filename)
                counts["unique_images_checked"] += 1

            # Check coordinates without modifying them.
            if x < 0 or y < 0 or x + w > actual_w or y + h > actual_h:
                counts["outside_actual_image"] += 1

                if len(examples) < 10:
                    examples.append(
                        (filename, (actual_w, actual_h), bbox)
                    )
            else:
                counts["inside_actual_image"] += 1

        except (OSError, ValueError, TypeError) as error:
            counts["image_read_error"] += 1
            print("Image error:", filename, error)

    print("\nCURRENT COORDINATE DIAGNOSTICS")
    print("=" * 45)

    for name, value in sorted(counts.items()):
        print(f"{name}: {value}")

    print("\nExamples outside actual image:")
    for item in examples:
        print(item)

    print("\nNo annotation files or crops were modified.")


if __name__ == "__main__":
    main()
