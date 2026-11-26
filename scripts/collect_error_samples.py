
import csv
import shutil
from pathlib import Path
from collections import defaultdict

PROJECT_DIR = Path(__file__).resolve().parent.parent

CSV_FILE = (
    PROJECT_DIR
    / "reports"
    / "model_evaluation"
    / "balanced_trans_misclassified_images.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "reports"
    / "model_evaluation"
    / "error_inspection"
)

MAX_IMAGES_PER_PAIR = 10

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

groups = defaultdict(list)
missing_images = 0
copied_images = 0

with open(CSV_FILE, "r", newline="", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)

    for row in reader:
        if row["correct"].strip().lower() == "true":
            continue

        actual = row["actual_species"].strip()
        predicted = row["predicted_species"].strip()
        image_path = Path(row["image_path"])

        if len(groups[(actual, predicted)]) >= MAX_IMAGES_PER_PAIR:
            continue

        if not image_path.is_file():
            missing_images += 1
            continue

        groups[(actual, predicted)].append(image_path)

for (actual, predicted), images in groups.items():
    pair_folder = OUTPUT_DIR / f"{actual}_to_{predicted}"
    pair_folder.mkdir(parents=True, exist_ok=True)

    for index, source in enumerate(images, start=1):
        destination = pair_folder / f"{index:02d}_{source.name}"
        shutil.copy2(source, destination)
        copied_images += 1

print("Error image collection completed.")
print(f"Images copied: {copied_images}")
print(f"Missing images: {missing_images}")
print(f"Output folder: {OUTPUT_DIR}")
print("\nFolders created:")

for pair in sorted(groups):
    print(f"{pair[0]} -> {pair[1]}: {len(groups[pair])} available images")
