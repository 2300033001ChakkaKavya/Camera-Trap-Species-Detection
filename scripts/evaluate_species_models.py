
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageOps
from torchvision import models, transforms


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"
PROCESSED_DIR = PROJECT_DIR / "dataset" / "CCT20" / "processed"

CIS_MANIFEST = (
    PROCESSED_DIR / "cis_val_crops"
    / "validation_crops_manifest.csv"
)

TRANS_MANIFEST = (
    PROCESSED_DIR / "trans_val_crops"
    / "validation_crops_manifest.csv"
)

# NEW: TRANS_TEST manifest for final evaluation
TRANS_TEST_MANIFEST = (
    PROCESSED_DIR / "trans_test_crops"
    / "trans_test_crops_manifest.csv"
)

REPORT_DIR = PROJECT_DIR / "reports" / "model_evaluation"

MODELS_TO_EVALUATE = [
    {
        "name": "Baseline",
        "checkpoint": MODEL_DIR / "cct20_mobilenetv3_small.pth",
        "labels": MODEL_DIR / "species_labels.json",
        "image_size": 224,
        "preserve_aspect_ratio": False,
    },
    {
        "name": "Balanced",
        "checkpoint": MODEL_DIR / "cct20_mobilenetv3_small_balanced.pth",
        "labels": MODEL_DIR / "species_labels_balanced.json",
        "image_size": 224,
        "preserve_aspect_ratio": False,
    },
    {
        "name": "Improved",
        "checkpoint": MODEL_DIR / "cct20_mobilenetv3_small_improved.pth",
        "labels": MODEL_DIR / "species_labels_improved.json",
        "image_size": 224,
        "preserve_aspect_ratio": False,
    },
    {
        "name": "320",
        "checkpoint": MODEL_DIR / "cct20_mobilenetv3_small_320.pth",
        "labels": MODEL_DIR / "species_labels_320.json",
        "image_size": 320,
        "preserve_aspect_ratio": False,
    },
    {
        "name": "Aspect_Ratio",
        "checkpoint": MODEL_DIR / "cct20_mobilenetv3_small_aspect_ratio.pth",
        "labels": MODEL_DIR / "species_labels_aspect_ratio.json",
        "image_size": 224,
        "preserve_aspect_ratio": True,
    },
]

BATCH_SIZE = 32

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# 2. DATASET
# --------------------------------------------------

class CropDataset(Dataset):

    def __init__(self, manifest_path, class_names, model_info):
        self.rows = []

        self.class_to_idx = {
            name: index
            for index, name in enumerate(class_names)
        }

        with manifest_path.open(
            "r", newline="", encoding="utf-8-sig"
        ) as file:
            for row in csv.DictReader(file):
                species = row["species"].strip()

                if species in self.class_to_idx:
                    self.rows.append(row)

        image_size = model_info["image_size"]

        if model_info["preserve_aspect_ratio"]:
            self.transform = transforms.Compose([
                transforms.Lambda(
                    lambda image: ImageOps.pad(
                        image,
                        (image_size, image_size),
                        method=Image.Resampling.BILINEAR,
                        color=(0, 0, 0),
                        centering=(0.5, 0.5),
                    )
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        image_path = Path(row["crop_path"])

        if not image_path.is_absolute():
            image_path = PROJECT_DIR / image_path

        species = row["species"].strip()

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = self.transform(image)

        label = self.class_to_idx[species]

        return image, label, str(image_path), species


# --------------------------------------------------
# 3. LOAD MODEL AND LABELS
# --------------------------------------------------

def load_model(model_info):

    checkpoint_path = model_info["checkpoint"]
    labels_path = model_info["labels"]

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}"
        )

    if not labels_path.is_file():
        raise FileNotFoundError(
            f"Species labels file not found: {labels_path}"
        )

    with labels_path.open("r", encoding="utf-8") as file:
        class_names = json.load(file)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state_dict = checkpoint["model_state_dict"]
        class_names = checkpoint.get("class_names", class_names)

    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]

    else:
        state_dict = checkpoint

    model = models.mobilenet_v3_small(weights=None)

    input_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(
        input_features, len(class_names)
    )

    model.load_state_dict(state_dict)
    model = model.to(DEVICE)
    model.eval()

    print(f"\nLoaded {model_info['name']} model")
    print(f"Classes: {len(class_names)}")
    print(f"Input size: {model_info['image_size']}")

    if model_info["preserve_aspect_ratio"]:
        print("Preprocessing: aspect ratio preserved with padding")
    else:
        print("Preprocessing: direct resize")

    return model, class_names


# --------------------------------------------------
# 4. EVALUATE MODEL AND SAVE IMAGE PREDICTIONS
# --------------------------------------------------

def evaluate_model(
    model,
    class_names,
    manifest_path,
    split_name,
    model_name,
    model_info,
):

    dataset = CropDataset(
        manifest_path,
        class_names,
        model_info,
    )

    if len(dataset) == 0:
        raise ValueError(
            f"No matching samples found in {manifest_path}"
        )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    number_of_classes = len(class_names)

    confusion = np.zeros(
        (number_of_classes, number_of_classes),
        dtype=np.int64,
    )

    prediction_rows = []

    with torch.no_grad():
        for images, labels, image_paths, actual_species_names in loader:

            images = images.to(DEVICE)

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)

            confidence_values, prediction_tensor = probabilities.max(dim=1)

            predictions = prediction_tensor.cpu().numpy()
            actual_labels = labels.numpy()
            confidences = confidence_values.cpu().numpy()

            for actual, predicted, image_path, actual_name, confidence in zip(
                actual_labels,
                predictions,
                image_paths,
                actual_species_names,
                confidences,
            ):

                confusion[actual, predicted] += 1

                prediction_rows.append({
                    "model": model_name,
                    "split": split_name,
                    "image_path": image_path,
                    "actual_species": actual_name,
                    "predicted_species": class_names[predicted],
                    "correct": bool(actual == predicted),
                    "confidence": round(float(confidence), 4),
                })

    prediction_path = REPORT_DIR / (
        f"{model_name.lower()}_"
        f"{split_name.lower()}_image_predictions.csv"
    )

    save_csv(prediction_path, prediction_rows)

    misclassified_rows = [
        row for row in prediction_rows
        if not row["correct"]
    ]

    misclassified_path = REPORT_DIR / (
        f"{model_name.lower()}_"
        f"{split_name.lower()}_misclassified_images.csv"
    )

    save_csv(misclassified_path, misclassified_rows)

    print(f"Image predictions saved: {prediction_path.name}")
    print(f"Misclassified images saved: {misclassified_path.name}")
    print(f"Misclassified count: {len(misclassified_rows)}")

    total = int(confusion.sum())
    correct = int(np.trace(confusion))
    accuracy = correct / total if total else 0.0

    per_class_rows = []
    supported_f1 = []
    supported_precision = []
    supported_recall = []

    for index, species in enumerate(class_names):

        true_positive = int(confusion[index, index])
        actual_count = int(confusion[index, :].sum())
        predicted_count = int(confusion[:, index].sum())

        precision = (
            true_positive / predicted_count
            if predicted_count else 0.0
        )

        recall = (
            true_positive / actual_count
            if actual_count else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        per_class_rows.append({
            "model": model_name,
            "split": split_name,
            "species": species,
            "support": actual_count,
            "correct": true_positive,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
        })

        if actual_count > 0:
            supported_precision.append(precision)
            supported_recall.append(recall)
            supported_f1.append(f1)

    macro_precision = (
        float(np.mean(supported_precision))
        if supported_precision else 0.0
    )

    macro_recall = (
        float(np.mean(supported_recall))
        if supported_recall else 0.0
    )

    macro_f1 = (
        float(np.mean(supported_f1))
        if supported_f1 else 0.0
    )

    print("\n" + "=" * 60)
    print(f"{model_name} MODEL - {split_name}")
    print("=" * 60)
    print(f"Accuracy:        {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Macro precision: {macro_precision:.4f}")
    print(f"Macro recall:    {macro_recall:.4f}")
    print(f"Macro F1-score:  {macro_f1:.4f}")
    print(f"Correct:         {correct}/{total}")

    print("\nPer-species results:")

    for row in per_class_rows:
        print(
            f"{row['species']}: "
            f"P={row['precision']:.3f}, "
            f"R={row['recall']:.3f}, "
            f"F1={row['f1_score']:.3f}, "
            f"n={row['support']}"
        )

    summary = {
        "model": model_name,
        "split": split_name,
        "samples": total,
        "correct": correct,
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
    }

    return summary, per_class_rows, confusion, class_names


# --------------------------------------------------
# 5. SAVE CSV FILES
# --------------------------------------------------

def save_csv(path, rows):

    if not rows:
        return

    with path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------
# 6. MAIN
# --------------------------------------------------

def main():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not CIS_MANIFEST.is_file():
        raise FileNotFoundError(f"Missing: {CIS_MANIFEST}")

    if not TRANS_MANIFEST.is_file():
        raise FileNotFoundError(f"Missing: {TRANS_MANIFEST}")

    # NEW: Check TRANS_TEST manifest
    if not TRANS_TEST_MANIFEST.is_file():
        raise FileNotFoundError(
            f"Missing: {TRANS_TEST_MANIFEST}"
        )

    print("SPECIES CLASSIFIER EVALUATION")
    print(f"Device: {DEVICE}")
    print("No training will be performed.")
    print("Saved model checkpoints will not be modified.")

    all_summaries = []
    all_class_results = []

    for model_info in MODELS_TO_EVALUATE:

        model, class_names = load_model(model_info)

        # All models use CIS and TRANS validation.
        splits_to_evaluate = [
            ("CIS", CIS_MANIFEST),
            ("TRANS", TRANS_MANIFEST),
        ]

        # Only the final Improved model uses held-out TRANS_TEST.
        if model_info["name"] == "Improved":
            splits_to_evaluate.append(
                ("TRANS_TEST", TRANS_TEST_MANIFEST)
            )

        for split_name, manifest_path in splits_to_evaluate:

            summary, class_results, confusion, labels = evaluate_model(
                model,
                class_names,
                manifest_path,
                split_name,
                model_info["name"],
                model_info,
            )

            all_summaries.append(summary)
            all_class_results.extend(class_results)

            matrix_path = REPORT_DIR / (
                f"{model_info['name'].lower()}_"
                f"{split_name.lower()}_confusion_matrix.csv"
            )

            matrix_rows = []

            for index, species in enumerate(labels):
                row = {"actual_species": species}

                for predicted_index, predicted_species in enumerate(labels):
                    row[predicted_species] = int(
                        confusion[index, predicted_index]
                    )

                matrix_rows.append(row)

            save_csv(matrix_path, matrix_rows)

        del model

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

        print(f"\nCompleted evaluation for {model_info['name']}.")

    save_csv(
        REPORT_DIR / "model_comparison_summary.csv",
        all_summaries,
    )

    save_csv(
        REPORT_DIR / "per_species_metrics.csv",
        all_class_results,
    )

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)
    print(f"Models evaluated: {len(MODELS_TO_EVALUATE)}")
    print("CIS and TRANS validation: all models")
    print("TRANS_TEST final evaluation: Improved model only")
    print(f"Reports saved in:\n{REPORT_DIR}")
    print("Summary: model_comparison_summary.csv")
    print("Per-species metrics: per_species_metrics.csv")


if __name__ == "__main__":
    main()