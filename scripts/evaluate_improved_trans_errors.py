
import csv
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_DIR / "models"
    / "cct20_mobilenetv3_small_improved.pth"
)

TRANS_MANIFEST = (
    PROJECT_DIR / "dataset" / "CCT20" / "processed"
    / "trans_val_crops" / "validation_crops_manifest.csv"
)

OUTPUT_DIR = PROJECT_DIR / "reports" / "model_evaluation"

PREDICTIONS_PATH = (
    OUTPUT_DIR / "improved_trans_image_predictions.csv"
)

ERRORS_PATH = (
    OUTPUT_DIR / "improved_trans_misclassified_images.csv"
)

IMAGE_SIZE = 224
BATCH_SIZE = 32


# --------------------------------------------------
# 2. TRANSFORM
# Must match the improved training script's
# validation transform.
# --------------------------------------------------

image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# 3. DATASET
# --------------------------------------------------

class TransDataset(Dataset):

    def __init__(self, manifest_path, class_to_idx):
        self.rows = []

        with manifest_path.open(
            "r", newline="", encoding="utf-8-sig"
        ) as file:
            for row in csv.DictReader(file):
                species = row["species"].strip()

                if species in class_to_idx:
                    self.rows.append(row)

        self.class_to_idx = class_to_idx

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        image_path = Path(row["crop_path"])

        if not image_path.is_absolute():
            image_path = PROJECT_DIR / image_path

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = image_transform(image)

        label = self.class_to_idx[row["species"].strip()]

        return image, label, index


# --------------------------------------------------
# 4. MAIN
# --------------------------------------------------

def main():

    print("=" * 60)
    print("IMPROVED MODEL - TRANS ERROR ANALYSIS")
    print("=" * 60)

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not TRANS_MANIFEST.is_file():
        raise FileNotFoundError(
            f"TRANS manifest not found: {TRANS_MANIFEST}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Load the trained checkpoint.
    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=device,
            weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=device
        )

    class_names = checkpoint["class_names"]

    class_to_idx = {
        name: index
        for index, name in enumerate(class_names)
    }

    # Recreate the same model architecture.
    model = models.mobilenet_v3_small(weights=None)

    input_features = model.classifier[3].in_features

    model.classifier[3] = nn.Linear(
        input_features, len(class_names)
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    dataset = TransDataset(
        TRANS_MANIFEST,
        class_to_idx
    )

    if len(dataset) == 0:
        raise ValueError("No valid TRANS samples were found.")

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("TRANS images:", len(dataset))
    print("Species classes:", len(class_names))

    prediction_rows = []
    error_rows = []

    total_correct = 0
    total_samples = 0

    # Run predictions.
    with torch.no_grad():

        for images, labels, indices in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)

            confidences, predictions = probabilities.max(dim=1)

            labels_list = labels.cpu().tolist()
            predictions_list = predictions.cpu().tolist()
            confidences_list = confidences.cpu().tolist()
            indices_list = indices.tolist()

            for actual_idx, pred_idx, confidence, row_idx in zip(
                labels_list,
                predictions_list,
                confidences_list,
                indices_list
            ):

                original_row = dataset.rows[row_idx]

                actual_species = class_names[actual_idx]
                predicted_species = class_names[pred_idx]

                image_path = Path(original_row["crop_path"])

                if not image_path.is_absolute():
                    image_path = PROJECT_DIR / image_path

                is_correct = actual_idx == pred_idx

                total_samples += 1

                if is_correct:
                    total_correct += 1

                result = {
                    **original_row,
                    "resolved_image_path": str(image_path),
                    "actual_species": actual_species,
                    "predicted_species": predicted_species,
                    "confidence": round(confidence, 6),
                    "correct": is_correct
                }

                prediction_rows.append(result)

                if not is_correct:
                    error_rows.append(result)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save all predictions.
    if prediction_rows:
        with PREDICTIONS_PATH.open(
            "w", newline="", encoding="utf-8-sig"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(prediction_rows[0].keys())
            )
            writer.writeheader()
            writer.writerows(prediction_rows)

    # Save misclassified images only.
    if error_rows:
        with ERRORS_PATH.open(
            "w", newline="", encoding="utf-8-sig"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(error_rows[0].keys())
            )
            writer.writeheader()
            writer.writerows(error_rows)

    elif prediction_rows:
        # Still create a valid report when there are no errors.
        with ERRORS_PATH.open(
            "w", newline="", encoding="utf-8-sig"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(prediction_rows[0].keys())
            )
            writer.writeheader()

    accuracy = (
        total_correct / total_samples
        if total_samples else 0
    )

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)

    print(f"Correct predictions: {total_correct}/{total_samples}")
    print(f"TRANS accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Misclassified images: {len(error_rows)}")

    print("\nAll predictions:")
    print(PREDICTIONS_PATH)

    print("\nMisclassified images:")
    print(ERRORS_PATH)

    print("\nMost common confusion pairs:")

    confusion_counts = {}

    for row in error_rows:
        pair = (
            row["actual_species"],
            row["predicted_species"]
        )
        confusion_counts[pair] = confusion_counts.get(pair, 0) + 1

    for (actual, predicted), count in sorted(
        confusion_counts.items(),
        key=lambda item: item[1],
        reverse=True
    )[:15]:
        print(f"{actual} -> {predicted}: {count}")

    print("\nUse these reports for the next error-inspection step.")


if __name__ == "__main__":
    main()
