
import json
from pathlib import Path
from collections import Counter

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
CCT20_DIR = PROJECT_DIR / "dataset" / "CCT20"

EXPECTED_IMAGE_DIR = (
    CCT20_DIR / "eccv_18_all_images_sm"
)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

MAX_JSON_SIZE_MB = 300


def show_json_structure(json_path):
    """Inspect a JSON file without printing the full contents."""
    size_mb = json_path.stat().st_size / (1024 * 1024)

    print(f"\nJSON file: {json_path.name}")
    print(f"Size: {size_mb:.2f} MB")

    if size_mb > MAX_JSON_SIZE_MB:
        print("Skipped automatic parsing because the file is large.")
        return

    try:
        with json_path.open("r", encoding="utf-8-sig") as file:
            data = json.load(file)

        print("Top-level type:", type(data).__name__)

        if isinstance(data, dict):
            print("Top-level keys:", list(data.keys()))

            for key, value in data.items():
                if isinstance(value, list):
                    print(f"  {key}: list with {len(value)} items")

                    if value:
                        first = value[0]

                        if isinstance(first, dict):
                            print(
                                "    First item keys:",
                                list(first.keys())
                            )
                            print(
                                "    First item sample:",
                                str(first)[:500]
                            )
                        else:
                            print(
                                "    First item:",
                                str(first)[:200]
                            )

                elif isinstance(value, dict):
                    print(
                        f"  {key}: dictionary with "
                        f"{len(value)} keys"
                    )

                else:
                    print(f"  {key}: {str(value)[:150]}")

        elif isinstance(data, list):
            print("Number of top-level items:", len(data))

            if data:
                first = data[0]
                if isinstance(first, dict):
                    print("First item keys:", list(first.keys()))
                print("First item sample:", str(first)[:500])

        print("JSON parsing: SUCCESS")

    except json.JSONDecodeError as error:
        print("JSON parsing failed:", error)

    except (OSError, UnicodeError) as error:
        print("Could not read JSON:", error)


def main():
    print("=" * 60)
    print("CCT20 DATASET INSPECTION")
    print("=" * 60)

    print("Project folder:", PROJECT_DIR)
    print("Dataset folder:", CCT20_DIR)

    if not CCT20_DIR.is_dir():
        print("\nERROR: Expected CCT20 folder was not found.")
        print("Check the dataset folder location.")
        return

    # Locate the image folder
    image_dir = EXPECTED_IMAGE_DIR

    if not image_dir.is_dir():
        matches = [
            path for path in CCT20_DIR.rglob("*")
            if path.is_dir()
            and path.name == "eccv_18_all_images_sm"
        ]

        if matches:
            image_dir = matches[0]
            print("\nFound image folder at:", image_dir)
        else:
            image_dir = None
            print("\nWARNING: Image folder not found.")

    # Count image files
    if image_dir is not None:
        print("\nImage folder:", image_dir)
        image_count = 0
        extensions = Counter()
        example_images = []

        for path in image_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                image_count += 1
                extensions[path.suffix.lower()] += 1

                if len(example_images) < 5:
                    example_images.append(path)

        print("Total image files:", image_count)
        print("Image extensions:", dict(extensions))
        print("Example image paths:")

        for path in example_images:
            print(" ", path)

    # Find JSON files within CCT20
    json_files = sorted(CCT20_DIR.rglob("*.json"))

    print("\nJSON files found:", len(json_files))

    for path in json_files:
        relative_path = path.relative_to(CCT20_DIR)
        print(" ", relative_path)

    # Inspect likely annotation and metadata files first
    keywords = (
        "bbox", "annot", "metadata", "train",
        "val", "caltech", "label", "camera"
    )

    candidates = [
        path for path in json_files
        if any(word in path.name.lower() for word in keywords)
    ]

    if not candidates:
        print("\nNo likely annotation JSON filenames found.")
        print("Review the JSON file list above.")
        return

    print("\n" + "=" * 60)
    print("ANNOTATION / METADATA STRUCTURE")
    print("=" * 60)

    for path in candidates:
        show_json_structure(path)

    print("\n" + "=" * 60)
    print("INSPECTION FINISHED")
    print("No dataset files were modified.")
    print("=" * 60)


if __name__ == "__main__":
    main()
