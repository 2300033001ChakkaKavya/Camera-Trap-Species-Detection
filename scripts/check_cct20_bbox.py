
import json
from pathlib import Path
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parent.parent
ANNOTATION_FILE = (
    PROJECT_DIR / "dataset" / "CCT20" /
    "eccv_18_annotation_files" / "train_annotations.json"
)

def main():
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

    stats = Counter()
    examples = []

    for ann in data["annotations"]:
        category = categories.get(
            ann.get("category_id"), "unknown"
        )

        if category in {"empty", "car", "unknown"}:
            continue

        bbox = ann.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            stats["missing_bbox"] += 1
            continue

        image_record = images.get(ann.get("image_id"))
        if image_record is None:
            stats["missing_image_record"] += 1
            continue

        x, y, width, height = bbox
        image_width = image_record.get("width")
        image_height = image_record.get("height")

        if not all(
            isinstance(v, (int, float))
            for v in [x, y, width, height,
                      image_width, image_height]
        ):
            stats["invalid_values"] += 1
            continue

        if width <= 0 or height <= 0:
            stats["nonpositive_size"] += 1
            continue

        if x < 0 or y < 0:
            stats["negative_origin"] += 1
            continue

        if x + width > image_width or y + height > image_height:
            stats["outside_image"] += 1

        left = max(0, int(x))
        top = max(0, int(y))
        right = min(image_width, int(x + width))
        bottom = min(image_height, int(y + height))

        if right <= left or bottom <= top:
            stats["empty_after_clipping"] += 1
            if len(examples) < 10:
                examples.append({
                    "category": category,
                    "bbox": bbox,
                    "image_size": [
                        image_width, image_height
                    ],
                    "filename": image_record.get("file_name")
                })
        else:
            stats["valid_after_clipping"] += 1

    print("\nCCT20 BOUNDING-BOX DIAGNOSTICS")
    print("=" * 45)

    for name, count in sorted(stats.items()):
        print(f"{name}: {count}")

    print("\nExamples of empty crops:")
    for item in examples:
        print(item)

if __name__ == "__main__":
    main()
