
from pathlib import Path
from collections import Counter

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image


# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "models" / "cct20_mobilenetv3_small_320.pth"

MANIFEST_PATH = (
    PROJECT_DIR
    / "dataset"
    / "CCT20"
    / "processed"
    / "trans_val_crops"
    / "validation_crops_manifest.csv"
)

OUTPUT_DIR = PROJECT_DIR / "reports" / "model_evaluation" / "320_trans"

IMAGE_SIZE = 320
BATCH_SIZE = 16


def resolve_image_path(image_path):
    """Resolve an image path from the manifest."""

    path = Path(str(image_path))

    if path.is_absolute() and path.exists():
        return path

    candidates = [
        PROJECT_DIR / path,
        MANIFEST_PATH.parent / path,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Image not found: {image_path}"
    )


class TransDataset(Dataset):
    def __init__(self, dataframe, transform):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]

        image_path = resolve_image_path(row["crop_path"])

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = self.transform(image)

        return image, index


def main():
    # Check files
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"TRANS manifest not found: {MANIFEST_PATH}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load validation manifest
    dataframe = pd.read_csv(MANIFEST_PATH)

    required_columns = ["crop_path", "species"]
    for column in required_columns:
        if column not in dataframe.columns:
            raise ValueError(
                f"Required column '{column}' is missing "
                f"from {MANIFEST_PATH}"
            )

    dataframe = dataframe.dropna(
        subset=["crop_path", "species"]
    ).reset_index(drop=True)

    print("TRANS images:", len(dataframe))
    print("Loading 320-resolution model...")

    # Load trained checkpoint
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    class_names = checkpoint["class_names"]
    image_size = checkpoint.get("image_size", IMAGE_SIZE)

    print("Device:", device)
    print("Image size:", image_size)
    print("Number of classes:", len(class_names))

    # Preprocessing must match the model's validation preprocessing
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    dataset = TransDataset(dataframe, transform)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Rebuild MobileNetV3-Small
    model = models.mobilenet_v3_small(weights=None)

    model.classifier[3] = nn.Linear(
        model.classifier[3].in_features,
        len(class_names)
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    predictions = [None] * len(dataframe)

    print("\nEvaluating TRANS images...")

    with torch.no_grad():
        for batch_images, batch_indices in loader:
            batch_images = batch_images.to(device)

            outputs = model(batch_images)
            probabilities = torch.softmax(outputs, dim=1)

            confidences, predicted_indices = (
                probabilities.max(dim=1)
            )

            for i, dataframe_index in enumerate(
                batch_indices.tolist()
            ):
                predicted_class = class_names[
                    predicted_indices[i].item()
                ]

                predictions[dataframe_index] = {
                    "predicted_species": predicted_class,
                    "confidence": float(
                        confidences[i].item()
                    )
                }

    # Build prediction report
    results = dataframe.copy()

    results["predicted_species"] = [
        item["predicted_species"] for item in predictions
    ]

    results["confidence"] = [
        item["confidence"] for item in predictions
    ]

    results["correct"] = (
        results["species"].astype(str)
        == results["predicted_species"].astype(str)
    )

    results["confidence_percent"] = (
        results["confidence"] * 100
    ).round(2)

    # Save every prediction
    all_predictions_path = (
        OUTPUT_DIR / "trans_320_image_predictions.csv"
    )

    results.to_csv(all_predictions_path, index=False)

    # Save only incorrect predictions
    errors = results[~results["correct"]].copy()

    errors = errors.sort_values(
        by="confidence",
        ascending=False
    )

    errors_path = (
        OUTPUT_DIR / "trans_320_misclassified_images.csv"
    )

    errors.to_csv(errors_path, index=False)

    # Summarize actual species -> predicted species
    confusion_pairs = (
        errors.groupby(
            ["species", "predicted_species"]
        )
        .size()
        .reset_index(name="error_count")
        .sort_values(
            "error_count",
            ascending=False
        )
        .rename(columns={
            "species": "actual_species"
        })
    )

    confusion_path = (
        OUTPUT_DIR / "trans_320_confusion_pairs.csv"
    )

    confusion_pairs.to_csv(
        confusion_path,
        index=False
    )

    # Print summary
    total = len(results)
    correct_count = int(results["correct"].sum())
    error_count = total - correct_count
    accuracy = (
        correct_count / total * 100
        if total else 0
    )

    print("\n========== RESULTS ==========")
    print("Total images:", total)
    print("Correct predictions:", correct_count)
    print("Incorrect predictions:", error_count)
    print(f"TRANS accuracy: {accuracy:.2f}%")

    print("\nTop 15 confusion pairs:")
    if confusion_pairs.empty:
        print("No misclassified images.")
    else:
        print(
            confusion_pairs.head(15).to_string(
                index=False
            )
        )

    print("\nFiles saved:")
    print(all_predictions_path)
    print(errors_path)
    print(confusion_path)

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
