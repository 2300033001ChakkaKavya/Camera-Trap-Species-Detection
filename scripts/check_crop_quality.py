
import csv
from pathlib import Path
from collections import Counter
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_DIR / "dataset" / "CCT20" /
    "processed" / "train_crops_padded"
)

MANIFEST_FILE = DATASET_DIR / "train_crops_manifest.csv"
REPORT_FILE = DATASET_DIR / "crop_quality_report.csv"

# These are review thresholds, not automatic deletion rules.
MIN_WIDTH = 32
MIN_HEIGHT = 32
MIN_AREA = 1500
EXTREME_ASPECT_RATIO = 4.0


def main():
    if not MANIFEST_FILE.is_file():
        print("Manifest file not found:")
        print(MANIFEST_FILE)
        return

    species_counts = Counter()
    flag_counts = Counter()
    report_rows = []

    with MANIFEST_FILE.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            species = row["species"]
            species_counts[species] += 1

            crop_path = PROJECT_DIR / row["crop_path"]
            flags = []

            if not crop_path.is_file():
                flags.append("missing_crop_file")
                flag_counts["missing_crop_file"] += 1

                report_rows.append({
                    "crop_path": row["crop_path"],
                    "species": species,
                    "width": "",
                    "height": "",
                    "area": "",
                    "aspect_ratio": "",
                    "review_flags": "; ".join(flags)
                })
                continue

            try:
                with Image.open(crop_path) as image:
                    width, height = image.size

                area = width * height
                aspect_ratio = max(width / height, height / width)

                if width < MIN_WIDTH:
                    flags.append("very_narrow_or_small_width")

                if height < MIN_HEIGHT:
                    flags.append("very_short_or_small_height")

                if area < MIN_AREA:
                    flags.append("small_crop_area")

                if aspect_ratio > EXTREME_ASPECT_RATIO:
                    flags.append("extreme_aspect_ratio")

                for flag in flags:
                    flag_counts[flag] += 1

                report_rows.append({
                    "crop_path": row["crop_path"],
                    "species": species,
                    "width": width,
                    "height": height,
                    "area": area,
                    "aspect_ratio": round(aspect_ratio, 2),
                    "review_flags": "; ".join(flags)
                })

            except (OSError, ValueError) as error:
                flags.append("image_read_error")
                flag_counts["image_read_error"] += 1

                report_rows.append({
                    "crop_path": row["crop_path"],
                    "species": species,
                    "width": "",
                    "height": "",
                    "area": "",
                    "aspect_ratio": "",
                    "review_flags": "; ".join(flags)
                })

    fieldnames = [
        "crop_path",
        "species",
        "width",
        "height",
        "area",
        "aspect_ratio",
        "review_flags"
    ]

    with REPORT_FILE.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report_rows)

    print("\nCROP QUALITY CHECK COMPLETE")
    print("=" * 45)
    print("Total crops checked:", len(report_rows))
    print("Species represented:", len(species_counts))

    print("\nCrops per species:")
    for species, count in sorted(species_counts.items()):
        print(f"  {species}: {count}")

    print("\nReview flags:")
    if flag_counts:
        for flag, count in sorted(flag_counts.items()):
            print(f"  {flag}: {count}")
    else:
        print("  No suspicious dimensions detected.")

    print("\nReport saved to:")
    print(REPORT_FILE)
    print("\nNo crops were deleted or modified.")


if __name__ == "__main__":
    main()
