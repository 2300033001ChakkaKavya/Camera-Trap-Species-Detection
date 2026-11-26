
import pandas as pd
from pathlib import Path
from PIL import Image, ImageDraw
import shutil
import math

PROJECT_DIR = Path(__file__).resolve().parent.parent

REPORT_DIR = PROJECT_DIR / "reports" / "model_evaluation"
CSV_PATH = REPORT_DIR / "balanced_trans_misclassified_images.csv"
OUTPUT_DIR = REPORT_DIR / "error_inspection"

SAMPLES_PER_PAIR = 8
THUMBNAIL_SIZE = (180, 150)

ERROR_PAIRS = [
    ("bobcat", "squirrel"),
    ("bobcat", "rabbit"),
    ("bobcat", "opossum"),
    ("bobcat", "cat"),
    ("raccoon", "opossum"),
    ("dog", "cat"),
]


def main():
    if not CSV_PATH.exists():
        print("ERROR: Misclassified images CSV not found:")
        print(CSV_PATH)
        return

    df = pd.read_csv(CSV_PATH)

    required_columns = {
        "image_path",
        "actual_species",
        "predicted_species",
    }

    if not required_columns.issubset(df.columns):
        print("ERROR: CSV is missing required columns.")
        print("Available columns:", list(df.columns))
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = []

    for actual, predicted in ERROR_PAIRS:
        pair_df = df[
            (df["actual_species"] == actual)
            & (df["predicted_species"] == predicted)
        ].copy()

        pair_name = f"{actual}_to_{predicted}"
        pair_dir = OUTPUT_DIR / pair_name
        pair_dir.mkdir(parents=True, exist_ok=True)

        copied_images = []

        for _, row in pair_df.head(SAMPLES_PER_PAIR).iterrows():
            source = Path(str(row["image_path"]))

            if not source.exists():
                print("Missing image:", source)
                continue

            destination = pair_dir / source.name

            try:
                shutil.copy2(source, destination)
                copied_images.append(destination)
            except Exception as error:
                print("Could not copy:", source, error)

        summary.append({
            "actual_species": actual,
            "predicted_species": predicted,
            "total_errors": len(pair_df),
            "images_copied": len(copied_images),
        })

        if not copied_images:
            print(f"No images copied for {pair_name}")
            continue

        columns = 4
        rows = math.ceil(len(copied_images) / columns)
        cell_width = 220
        cell_height = 195

        sheet = Image.new(
            "RGB",
            (columns * cell_width, rows * cell_height),
            "white",
        )
        draw = ImageDraw.Draw(sheet)

        for index, image_path in enumerate(copied_images):
            try:
                with Image.open(image_path) as image:
                    image = image.convert("RGB")
                    image.thumbnail(THUMBNAIL_SIZE)

                x = (index % columns) * cell_width
                y = (index // columns) * cell_height

                image_x = x + (cell_width - image.width) // 2
                sheet.paste(image, (image_x, y + 5))

                draw.text(
                    (x + 8, y + 160),
                    f"{actual} -> {predicted}",
                    fill="black",
                )
                draw.text(
                    (x + 8, y + 178),
                    image_path.name[:28],
                    fill="black",
                )

            except Exception as error:
                print("Could not read image:", image_path, error)

        sheet_path = pair_dir / "contact_sheet.jpg"
        sheet.save(sheet_path, quality=90)
        print(f"Created: {sheet_path}")

    summary_path = OUTPUT_DIR / "inspection_summary.csv"
    pd.DataFrame(summary).to_csv(summary_path, index=False)

    print("\nInspection completed.")
    print("Output folder:", OUTPUT_DIR)
    print("Summary:", summary_path)
    print("\nOpen each contact_sheet.jpg and inspect the animals.")


if __name__ == "__main__":
    main()
