
import csv
import shutil
from pathlib import Path
from collections import defaultdict

from PIL import Image, ImageDraw, ImageFont


PROJECT_DIR = Path(__file__).resolve().parent.parent

ERRORS_CSV = (
    PROJECT_DIR / "reports" / "model_evaluation"
    / "improved_trans_misclassified_images.csv"
)

OUTPUT_DIR = (
    PROJECT_DIR / "reports" / "model_evaluation"
    / "improved_error_inspection"
)

PAIRS_TO_INSPECT = [
    ("bobcat", "squirrel"),
    ("bobcat", "dog"),
    ("bobcat", "coyote"),
    ("bobcat", "opossum"),
    ("bobcat", "rabbit"),
    ("opossum", "squirrel"),
    ("dog", "cat"),
    ("raccoon", "opossum"),
    ("rabbit", "bird"),
]

MAX_IMAGES_PER_PAIR = 12
THUMB_WIDTH = 240
THUMB_HEIGHT = 180
TEXT_HEIGHT = 55
COLUMNS = 3


def main():

    if not ERRORS_CSV.is_file():
        raise FileNotFoundError(
            f"Error report not found: {ERRORS_CSV}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    grouped = defaultdict(list)

    with ERRORS_CSV.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        for row in csv.DictReader(file):
            pair = (
                row["actual_species"].strip(),
                row["predicted_species"].strip()
            )

            if pair in PAIRS_TO_INSPECT:
                grouped[pair].append(row)

    try:
        font = ImageFont.truetype("arial.ttf", 13)
    except OSError:
        font = ImageFont.load_default()

    summary = []

    for actual, predicted in PAIRS_TO_INSPECT:

        pair = (actual, predicted)
        rows = grouped.get(pair, [])

        if not rows:
            print(f"No images found for {actual} -> {predicted}")
            continue

        # Show the highest-confidence mistakes first.
        rows.sort(
            key=lambda row: float(row.get("confidence", 0)),
            reverse=True
        )

        selected = rows[:MAX_IMAGES_PER_PAIR]

        pair_name = f"{actual}_to_{predicted}"
        pair_dir = OUTPUT_DIR / pair_name
        pair_dir.mkdir(parents=True, exist_ok=True)

        cards = []

        for number, row in enumerate(selected, start=1):

            image_path = Path(
                row.get("resolved_image_path", "")
            )

            if not image_path.is_absolute():
                image_path = PROJECT_DIR / image_path

            if not image_path.is_file():
                image_path = Path(row.get("crop_path", ""))

                if not image_path.is_absolute():
                    image_path = PROJECT_DIR / image_path

            if not image_path.is_file():
                print(f"Missing image: {image_path}")
                continue

            try:
                with Image.open(image_path) as source:
                    image = source.convert("RGB")
                    image.thumbnail((THUMB_WIDTH, THUMB_HEIGHT))

                card = Image.new(
                    "RGB",
                    (THUMB_WIDTH, THUMB_HEIGHT + TEXT_HEIGHT),
                    "white"
                )

                x = (THUMB_WIDTH - image.width) // 2
                y = (THUMB_HEIGHT - image.height) // 2
                card.paste(image, (x, y))

                draw = ImageDraw.Draw(card)

                confidence = float(
                    row.get("confidence", 0)
                ) * 100

                label = (
                    f"Actual: {actual}\n"
                    f"Predicted: {predicted}\n"
                    f"Confidence: {confidence:.1f}%"
                )

                draw.multiline_text(
                    (5, THUMB_HEIGHT + 3),
                    label,
                    fill="black",
                    font=font,
                    spacing=2
                )

                copy_path = pair_dir / (
                    f"{number:02d}_{image_path.name}"
                )

                shutil.copy2(image_path, copy_path)
                cards.append(card)

            except Exception as error:
                print(f"Could not process {image_path}: {error}")

        if not cards:
            continue

        rows_needed = (
            len(cards) + COLUMNS - 1
        ) // COLUMNS

        sheet = Image.new(
            "RGB",
            (
                COLUMNS * THUMB_WIDTH,
                rows_needed * (THUMB_HEIGHT + TEXT_HEIGHT)
            ),
            "lightgray"
        )

        for index, card in enumerate(cards):
            x = (index % COLUMNS) * THUMB_WIDTH
            y = (index // COLUMNS) * (
                THUMB_HEIGHT + TEXT_HEIGHT
            )
            sheet.paste(card, (x, y))

        sheet_path = pair_dir / "contact_sheet.jpg"
        sheet.save(sheet_path, quality=90)

        summary.append({
            "actual_species": actual,
            "predicted_species": predicted,
            "total_errors": len(rows),
            "images_in_contact_sheet": len(cards),
            "contact_sheet": str(sheet_path)
        })

        print(f"\n{actual} -> {predicted}")
        print(f"Total errors: {len(rows)}")
        print(f"Contact sheet: {sheet_path}")

    summary_path = OUTPUT_DIR / "inspection_summary.csv"

    with summary_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        fields = [
            "actual_species",
            "predicted_species",
            "total_errors",
            "images_in_contact_sheet",
            "contact_sheet"
        ]

        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)

    print("\nInspection preparation complete.")
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
