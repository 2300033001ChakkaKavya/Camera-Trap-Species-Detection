
import json
import csv
import os

ANNOTATION_FILE = (
    "dataset/CCT20/eccv_18_annotation_files/"
    "trans_test_annotations.json"
)

OUTPUT_DIR = "reports/O5_Validation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(ANNOTATION_FILE, "r") as f:
    data = json.load(f)

categories = {
    item["id"]: item["name"]
    for item in data["categories"]
}

images = {
    item["id"]: item
    for item in data["images"]
}

animal_categories = {
    name for name in categories.values()
    if name not in ["empty", "car"]
}

stats = {}

for name in categories.values():
    stats[name] = {
        "total": 0,
        "with_bbox": 0,
        "without_bbox": 0,
        "valid_bbox": 0,
        "outside_bbox": 0
    }

missing_animal_bbox = 0
valid_animal_bbox = 0
outside_animal_bbox = 0

for ann in data["annotations"]:

    category_name = categories.get(
        ann["category_id"], "Unknown"
    )

    stats[category_name]["total"] += 1

    bbox = ann.get("bbox")
    image = images.get(ann["image_id"])

    if not bbox:
        stats[category_name]["without_bbox"] += 1

        if category_name in animal_categories:
            missing_animal_bbox += 1

        continue

    stats[category_name]["with_bbox"] += 1

    if image is None:
        continue

    x, y, width, height = bbox

    valid = (
        width > 0
        and height > 0
        and x >= 0
        and y >= 0
    )

    inside = (
        x + width <= image["width"]
        and y + height <= image["height"]
    )

    if valid and inside:
        stats[category_name]["valid_bbox"] += 1

        if category_name in animal_categories:
            valid_animal_bbox += 1

    else:
        stats[category_name]["outside_bbox"] += 1

        if category_name in animal_categories:
            outside_animal_bbox += 1

print("\nTRANS TEST ANNOTATION AUDIT")
print("=" * 65)

print(
    f"{'Species':<15}"
    f"{'Total':>9}"
    f"{'With Box':>12}"
    f"{'No Box':>10}"
    f"{'Valid':>10}"
    f"{'Outside':>10}"
)

for name, values in stats.items():

    print(
        f"{name:<15}"
        f"{values['total']:>9}"
        f"{values['with_bbox']:>12}"
        f"{values['without_bbox']:>10}"
        f"{values['valid_bbox']:>10}"
        f"{values['outside_bbox']:>10}"
    )

print("\nANIMAL ANNOTATION SUMMARY")
print("=" * 65)

print("Animal annotations without bbox:", missing_animal_bbox)
print("Valid animal bounding boxes:", valid_animal_bbox)
print("Animal bounding boxes outside dimensions:", outside_animal_bbox)

csv_path = os.path.join(
    OUTPUT_DIR,
    "trans_test_annotation_audit.csv"
)

with open(csv_path, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "Species",
        "Total",
        "With_BBox",
        "Without_BBox",
        "Valid_BBox",
        "Outside_BBox"
    ])

    for name, values in stats.items():
        writer.writerow([
            name,
            values["total"],
            values["with_bbox"],
            values["without_bbox"],
            values["valid_bbox"],
            values["outside_bbox"]
        ])

print("\nAudit report saved:", csv_path)
print("\nAnnotation audit completed.")
