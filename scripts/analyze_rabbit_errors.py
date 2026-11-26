
import csv
from pathlib import Path
from collections import Counter

import torch
from PIL import Image, ImageDraw
from torchvision import models, transforms
import torch.nn as nn


PROJECT_DIR = Path(__file__).resolve().parent.parent
MANIFEST_PATH = (
    PROJECT_DIR / "dataset" / "CCT20" / "processed"
    / "trans_val_crops" / "validation_crops_manifest.csv"
)

MODEL_PATH = (
    PROJECT_DIR / "models"
    / "cct20_mobilenetv3_small_improved.pth"
)

OUTPUT_DIR = (
    PROJECT_DIR / "reports" / "model_evaluation"
    / "rabbit_error_inspection"
)

IMAGE_SIZE = 224
BATCH_SIZE = 32


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        MODEL_PATH, map_location=device, weights_only=False
    )

    class_names = checkpoint["class_names"]
    class_to_idx = {
        name: index for index, name in enumerate(class_names)
    }

    model = models.mobilenet_v3_small(weights=None)
    input_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(
        input_features, len(class_names)
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    with MANIFEST_PATH.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        rows = list(csv.DictReader(file))

    rabbit_idx = class_to_idx.get("rabbit")

    if rabbit_idx is None:
        raise ValueError("Rabbit is not present in the model classes.")

    rabbit_rows = [
        row for row in rows
        if row.get("species", "").strip() == "rabbit"
    ]

    if not rabbit_rows:
        raise ValueError("No TRANS rabbit rows were found.")

    results = []
    prediction_counts = Counter()

    print("Device:", device)
    print("TRANS rabbit images:", len(rabbit_rows))
    print("Inspecting rabbit predictions...")

    for start in range(0, len(rabbit_rows), BATCH_SIZE):
        batch_rows = rabbit_rows[start:start + BATCH_SIZE]
        batch_images = []
        valid_rows = []

        for row in batch_rows:
            image_path = PROJECT_DIR / row["crop_path"]

            if not image_path.is_file():
                print("Missing image:", image_path)
                continue

            try:
                with Image.open(image_path) as image:
                    image = image.convert("RGB")
                    batch_images.append(transform(image))
                    valid_rows.append(row)
            except Exception as error:
                print("Could not read image:", image_path, error)

        if not batch_images:
            continue

        images = torch.stack(batch_images).to(device)

        with torch.no_grad():
            probabilities = torch.softmax(model(images), dim=1)
            confidence, predictions = probabilities.max(dim=1)

        for row, prediction, score in zip(
            valid_rows,
            predictions.cpu().tolist(),
            confidence.cpu().tolist()
        ):
            predicted_species = class_names[prediction]
            prediction_counts[predicted_species] += 1

            results.append({
                "actual_species": "rabbit",
                "predicted_species": predicted_species,
                "confidence": round(score, 4),
                "correct": prediction == rabbit_idx,
                "crop_path": row["crop_path"],
                "source_image": row.get("source_image", "")
            })

    csv_path = OUTPUT_DIR / "trans_rabbit_predictions.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        fieldnames = [
            "actual_species",
            "predicted_species",
            "confidence",
            "correct",
            "crop_path",
            "source_image"
        ]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    errors = [
        row for row in results
        if not row["correct"]
    ]

    errors.sort(key=lambda row: row["confidence"], reverse=True)

    contact_sheet_path = OUTPUT_DIR / "rabbit_misclassified_contact_sheet.jpg"
    thumbnail_width = 180
    thumbnail_height = 210
    columns = 5
    rows_per_page = 5
    page_size = columns * rows_per_page

    for page_number in range(
        (len(errors) + page_size - 1) // page_size
    ):
        page_errors = errors[
            page_number * page_size:
            (page_number + 1) * page_size
        ]

        sheet = Image.new(
            "RGB",
            (columns * thumbnail_width,
             rows_per_page * thumbnail_height),
            "white"
        )
        draw = ImageDraw.Draw(sheet)

        for index, item in enumerate(page_errors):
            image_path = PROJECT_DIR / item["crop_path"]

            try:
                with Image.open(image_path) as image:
                    image = image.convert("RGB")
                    image.thumbnail((thumbnail_width - 10, 145))

                    cell_x = (index % columns) * thumbnail_width
                    cell_y = (index // columns) * thumbnail_height

                    sheet.paste(image, (cell_x + 5, cell_y + 5))

                    text = (
                        f"Pred: {item['predicted_species']}\n"
                        f"Conf: {item['confidence']:.2f}\n"
                        f"File: {Path(item['crop_path']).name[:22]}"
                    )
                    draw.text(
                        (cell_x + 5, cell_y + 153),
                        text,
                        fill="black"
                    )
            except Exception as error:
                print("Could not add image to sheet:", error)

        page_path = OUTPUT_DIR / (
            f"rabbit_errors_page_{page_number + 1}.jpg"
        )
        sheet.save(page_path, quality=90)
        print("Saved contact sheet:", page_path)

    print("\nPrediction counts for actual TRANS rabbits:")
    for species, count in prediction_counts.most_common():
        print(f"  Predicted as {species}: {count}")

    correct_count = sum(item["correct"] for item in results)
    total_count = len(results)

    print(f"\nCorrect: {correct_count}/{total_count}")
    print(f"Incorrect: {total_count - correct_count}/{total_count}")
    print("Prediction CSV:", csv_path)
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
