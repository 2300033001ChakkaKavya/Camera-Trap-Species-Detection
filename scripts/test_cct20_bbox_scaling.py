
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


def inside_image(box, width, height):
    x, y, w, h = box
    return (
        w > 0 and h > 0
        and x >= 0 and y >= 0
        and x + w <= width
        and y + h <= height
    )


def main():
    with ANN_FILE.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)

    images = {im["id"]: im for im in data["images"]}
    categories = {c["id"]: c["name"] for c in data["categories"]}

    counts = Counter()
    examples = []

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

        path = IMAGE_DIR / Path(record["file_name"]).name
        if not path.is_file():
            counts["missing_image_file"] += 1
            continue

        try:
            with Image.open(path) as im:
                actual_w, actual_h = im.size

            meta_w = record.get("width")
            meta_h = record.get("height")

            x, y, w, h = map(float, bbox)

            if w <= 0 or h <= 0:
                counts["invalid_bbox"] += 1
                continue

            if not all(
                isinstance(v, (int, float))
                for v in bbox
            ):
                counts["invalid_bbox"] += 1
                continue

            if inside_image(bbox, actual_w, actual_h):
                counts["original_inside"] += 1
            else:
                counts["original_outside"] += 1

            if not meta_w or not meta_h:
                counts["missing_metadata_dimensions"] += 1
                continue

            # Scale coordinates from annotation dimensions
            # to the actual image dimensions.
            sx = actual_w / meta_w
            sy = actual_h / meta_h

            scaled_box = (
                x * sx,
                y * sy,
                w * sx,
                h * sy
            )

            if inside_image(scaled_box, actual_w, actual_h):
                counts["scaled_inside"] += 1
            else:
                counts["scaled_outside"] += 1

            if len(examples) < 8:
                examples.append((
                    Path(record["file_name"]).name,
                    (meta_w, meta_h),
                    (actual_w, actual_h),
                    tuple(round(v, 2) for v in bbox),
                    tuple(round(v, 2) for v in scaled_box)
                ))

        except (OSError, ValueError, TypeError) as error:
            counts["image_read_error"] += 1
            print("Error:", path.name, error)

    print("\nCCT20 BBOX SCALING TEST")
    print("=" * 45)

    for key, value in sorted(counts.items()):
        print(f"{key}: {value}")

    print("\nExamples:")
    for example in examples:
        print(example)

    print("\nDiagnostic only: no files were modified.")


if __name__ == "__main__":
    main()
