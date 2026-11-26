
import json
import os

base = r"C:\Capstone\Camera_Trap_Detection\dataset\CCT20\eccv_18_annotation_files"
target = "5858bf5d-23d2-11e8-a6a3-ec086b02610b"

path = os.path.join(base, "trans_test_annotations.json")

with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)

image = next(
    (img for img in data["images"] if img["id"] == target),
    None
)

if image is None:
    print("Image not found.")
else:
    print("Image found:", image["file_name"])

    annotations = [
        ann for ann in data["annotations"]
        if ann["image_id"] == target
    ]

    categories = {
        cat["id"]: cat["name"]
        for cat in data["categories"]
    }

    if not annotations:
        print("No animal annotations found for this image.")
    else:
        for ann in annotations:
            species = categories.get(
                ann["category_id"], "Unknown"
            )
            print("\nGround-truth species:", species)
            print("Ground-truth bounding box:", ann["bbox"])
