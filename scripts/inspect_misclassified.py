
import pandas as pd
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_FILE = PROJECT_DIR / "reports" / "model_evaluation" / "improved_trans_misclassified_images.csv"
OUTPUT_FILE = PROJECT_DIR / "reports" / "model_evaluation" / "bobcat_to_squirrel_contact_sheet.jpg"

df = pd.read_csv(CSV_FILE)

df = df[
    (df["actual_species"] == "bobcat") &
    (df["predicted_species"] == "squirrel")
].head(10)

if df.empty:
    print("No matching misclassified images found.")
    raise SystemExit

cell_width = 320
image_height = 220
label_height = 55
columns = 2
rows = (len(df) + columns - 1) // columns

sheet = Image.new(
    "RGB",
    (columns * cell_width, rows * (image_height + label_height)),
    "white"
)
draw = ImageDraw.Draw(sheet)

for i, row in enumerate(df.itertuples(index=False)):
    image_path = Path(row.image_path)

    try:
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            img.thumbnail((cell_width - 20, image_height - 20))

            cell = Image.new("RGB", (cell_width, image_height), "#eeeeee")
            x = (cell_width - img.width) // 2
            y = (image_height - img.height) // 2
            cell.paste(img, (x, y))

        col = i % columns
        r = i // columns
        left = col * cell_width
        top = r * (image_height + label_height)

        sheet.paste(cell, (left, top))
        draw.text(
            (left + 5, top + image_height + 5),
            f"Actual: bobcat | Predicted: squirrel",
            fill="black"
        )
        draw.text(
            (left + 5, top + image_height + 27),
            f"Confidence: {row.confidence:.2%}",
            fill="black"
        )

    except Exception as e:
        print(f"Could not open {image_path}: {e}")

sheet.save(OUTPUT_FILE)
print(f"Contact sheet saved to: {OUTPUT_FILE}")
