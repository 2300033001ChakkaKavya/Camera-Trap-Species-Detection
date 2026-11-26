
import random
import shutil
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

# Find your existing CCT20 image folder.
possible_sources = [
    PROJECT_DIR / "dataset" / "CCT20" / "eccv_18_all_images_sm",
    PROJECT_DIR / "dataset_CCT20" / "eccv_18_all_images_sm",
    PROJECT_DIR / "dataset" / "dataset_CCT20" / "eccv_18_all_images_sm",
]

SOURCE_DIR = next(
    (path for path in possible_sources if path.is_dir()),
    None,
)

OUTPUT_DIR = PROJECT_DIR / "monitoring_uploads"

NUMBER_OF_FOLDERS = 20
IMAGES_PER_FOLDER = 75

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}

if SOURCE_DIR is None:
    print("ERROR: Could not find the CCT20 image folder.")
    print("Edit possible_sources in this script to match your path.")
    raise SystemExit(1)

# Collect actual image files recursively.
images = [
    path
    for path in SOURCE_DIR.rglob("*")
    if path.is_file()
    and path.suffix.lower() in IMAGE_EXTENSIONS
]

required_images = NUMBER_OF_FOLDERS * IMAGES_PER_FOLDER

print(f"Source folder: {SOURCE_DIR}")
print(f"Images found: {len(images)}")
print(f"Images required: {required_images}")

if len(images) < required_images:
    print(
        f"ERROR: Need {required_images} images, "
        f"but found only {len(images)}."
    )
    raise SystemExit(1)

# Randomly distribute images without reusing a source image.
random.seed(42)
random.shuffle(images)

# Refuse to overwrite previously generated folders.
if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
    print(f"ERROR: Output folder already contains files: {OUTPUT_DIR}")
    print("Rename or move that folder before running this script again.")
    raise SystemExit(1)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for folder_index in range(NUMBER_OF_FOLDERS):
    folder_name = f"Day_{folder_index + 1:02d}"
    destination_folder = OUTPUT_DIR / folder_name
    destination_folder.mkdir(parents=True, exist_ok=True)

    start = folder_index * IMAGES_PER_FOLDER
    end = start + IMAGES_PER_FOLDER
    selected_images = images[start:end]

    for image_index, source_image in enumerate(
        selected_images, start=1
    ):
        # Sequential filenames prevent duplicate-name conflicts.
        new_name = (
            f"image_{image_index:03d}"
            f"{source_image.suffix.lower()}"
        )

        shutil.copy2(
            source_image,
            destination_folder / new_name,
        )

    print(
        f"Created {folder_name}: "
        f"{len(selected_images)} images"
    )

print("\nAll 20 monitoring folders have been created.")
print(f"Output location: {OUTPUT_DIR}")
print("Your original dataset has not been moved or deleted.")
