
import csv
import json
import random
import copy
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image
from torchvision import models, transforms


# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "dataset" / "CCT20" / "processed"

TRAIN_MANIFEST = (
    PROCESSED_DIR / "train_crops_padded"
    / "train_crops_manifest.csv"
)

CIS_MANIFEST = (
    PROCESSED_DIR / "cis_val_crops"
    / "validation_crops_manifest.csv"
)

TRANS_MANIFEST = (
    PROCESSED_DIR / "trans_val_crops"
    / "validation_crops_manifest.csv"
)

MODEL_DIR = PROJECT_DIR / "models"

# Separate outputs: do not overwrite the baseline model.
MODEL_PATH = MODEL_DIR / "cct20_mobilenetv3_small_balanced.pth"
LABELS_PATH = MODEL_DIR / "species_labels_balanced.json"

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 8
SEED = 42

FEATURE_LEARNING_RATE = 0.0001
CLASSIFIER_LEARNING_RATE = 0.0005


# --------------------------------------------------
# 2. REPRODUCIBILITY
# --------------------------------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# --------------------------------------------------
# 3. DATASET CLASS
# --------------------------------------------------

class CropDataset(Dataset):

    def __init__(self, manifest_path, class_to_idx, training=False):
        self.rows = []

        with manifest_path.open(
            "r", newline="", encoding="utf-8-sig"
        ) as file:
            for row in csv.DictReader(file):
                species = row["species"].strip()

                if species in class_to_idx:
                    self.rows.append(row)

        self.class_to_idx = class_to_idx

        if training:
            self.transform = transforms.Compose([
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(
                    brightness=0.20,
                    contrast=0.20,
                    saturation=0.15
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image_path = PROJECT_DIR / row["crop_path"]

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = self.transform(image)

        label = self.class_to_idx[row["species"].strip()]

        return image, label


# --------------------------------------------------
# 4. MANIFEST HELPERS
# --------------------------------------------------

def load_manifest(manifest_path):

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Required manifest not found: {manifest_path}"
        )

    with manifest_path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        return list(csv.DictReader(file))


def check_no_source_overlap(train_rows, validation_rows, name):

    train_sources = {
        row["source_image"].strip().lower()
        for row in train_rows
        if row.get("source_image", "").strip()
    }

    validation_sources = {
        row["source_image"].strip().lower()
        for row in validation_rows
        if row.get("source_image", "").strip()
    }

    overlap = train_sources & validation_sources

    if overlap:
        raise ValueError(
            f"Source-image overlap with {name}: "
            f"{len(overlap)} images. "
            f"Examples: {sorted(overlap)[:5]}"
        )

    print(f"No source-image overlap detected with {name}.")


# --------------------------------------------------
# 5. EVALUATION
# --------------------------------------------------

def evaluate(model, loader, class_names, device, title):

    model.eval()

    correct_by_class = Counter()
    total_by_class = Counter()
    total_correct = 0
    total_samples = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            total_correct += (
                predictions == labels
            ).sum().item()

            total_samples += labels.size(0)

            for actual, predicted in zip(
                labels.cpu().tolist(),
                predictions.cpu().tolist()
            ):
                total_by_class[actual] += 1

                if actual == predicted:
                    correct_by_class[actual] += 1

    accuracy = (
        total_correct / total_samples
        if total_samples else 0.0
    )

    print(f"\n{title}")
    print("-" * 50)
    print(f"Overall accuracy: {accuracy:.4f}")
    print(f"Correct predictions: {total_correct}/{total_samples}")

    print("\nPer-species accuracy:")

    for index, species in enumerate(class_names):

        total = total_by_class[index]
        correct = correct_by_class[index]

        if total:
            score = correct / total
            print(
                f"  {species}: {score:.4f} "
                f"({correct}/{total})"
            )
        else:
            print(f"  {species}: no validation examples")

    return accuracy


# --------------------------------------------------
# 6. MAIN TRAINING FUNCTION
# --------------------------------------------------

def main():

    print("=" * 60)
    print("BALANCED MOBILENETV3-SMALL TRAINING")
    print("=" * 60)

    # Load the manifests.
    train_rows = load_manifest(TRAIN_MANIFEST)
    cis_rows = load_manifest(CIS_MANIFEST)
    trans_rows = load_manifest(TRANS_MANIFEST)

    # Check exact source-image overlap.
    check_no_source_overlap(
        train_rows, cis_rows, "CIS validation"
    )

    check_no_source_overlap(
        train_rows, trans_rows, "TRANS validation"
    )

    # Build class labels from training data only.
    class_names = sorted({
        row["species"].strip()
        for row in train_rows
        if row.get("species", "").strip()
    })

    if len(class_names) < 2:
        raise ValueError(
            "At least two training species classes are required."
        )

    class_to_idx = {
        name: index
        for index, name in enumerate(class_names)
    }

    print("\nTraining crops:", len(train_rows))
    print("CIS validation crops:", len(cis_rows))
    print("TRANS validation crops:", len(trans_rows))
    print("Number of classes:", len(class_names))
    print("Classes:", class_names)

    train_counts = Counter(
        row["species"].strip()
        for row in train_rows
        if row.get("species", "").strip() in class_to_idx
    )

    print("\nTraining samples per species:")

    for species in class_names:
        print(f"  {species}: {train_counts[species]}")

    # Create datasets.
    train_dataset = CropDataset(
        TRAIN_MANIFEST,
        class_to_idx,
        training=True
    )

    cis_dataset = CropDataset(
        CIS_MANIFEST,
        class_to_idx,
        training=False
    )

    trans_dataset = CropDataset(
        TRANS_MANIFEST,
        class_to_idx,
        training=False
    )

    if not train_dataset or not cis_dataset or not trans_dataset:
        raise ValueError(
            "A training or validation dataset is empty. "
            "Check the manifests and crop paths."
        )

    # Balanced sampling: rare classes are sampled more often.
    sample_counts = Counter(
        row["species"].strip()
        for row in train_dataset.rows
    )

    sample_weights = [
        1.0 / sample_counts[row["species"].strip()]
        for row in train_dataset.rows
    ]

    sampler_generator = torch.Generator()
    sampler_generator.manual_seed(SEED)

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
        generator=sampler_generator
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0
    )

    cis_loader = DataLoader(
        cis_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    trans_loader = DataLoader(
        trans_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Select CPU or GPU.
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nTraining device:", device)

    # Load pretrained MobileNetV3-Small.
    weights = models.MobileNet_V3_Small_Weights.DEFAULT

    model = models.mobilenet_v3_small(weights=weights)

    input_features = model.classifier[3].in_features

    model.classifier[3] = nn.Linear(
        input_features,
        len(class_names)
    )

    # Freeze feature layers initially.
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    # Fine-tune the final feature block.
    for parameter in model.features[-1].parameters():
        parameter.requires_grad = True

    model = model.to(device)

    # Use ordinary cross-entropy because the sampler balances classes.
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        [
            {
                "params": model.features[-1].parameters(),
                "lr": FEATURE_LEARNING_RATE
            },
            {
                "params": model.classifier.parameters(),
                "lr": CLASSIFIER_LEARNING_RATE
            }
        ],
        weight_decay=0.0001
    )

    best_accuracy = -1.0
    best_state = None
    best_epoch = 0

    # Training loop.
    for epoch in range(EPOCHS):

        model.train()
        running_loss = 0.0
        processed_samples = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            processed_samples += labels.size(0)

        average_loss = (
            running_loss / processed_samples
            if processed_samples else 0.0
        )

        cis_accuracy = evaluate(
            model,
            cis_loader,
            class_names,
            device,
            f"Epoch {epoch + 1}: CIS validation"
        )

        print(
            f"\nEpoch {epoch + 1}/{EPOCHS} "
            f"| Training loss: {average_loss:.4f} "
            f"| CIS accuracy: {cis_accuracy:.4f}"
        )

        if cis_accuracy > best_accuracy:
            best_accuracy = cis_accuracy
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())

            print("New best CIS checkpoint saved in memory.")

    if best_state is None:
        raise RuntimeError("Training did not produce a model.")

    # Restore the best CIS checkpoint.
    model.load_state_dict(best_state)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "image_size": IMAGE_SIZE,
            "architecture": "mobilenet_v3_small",
            "experiment": "balanced_sampling_finetuning",
            "best_cis_accuracy": best_accuracy,
            "best_epoch": best_epoch
        },
        MODEL_PATH
    )

    with LABELS_PATH.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(class_names, file, indent=2)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Best CIS validation accuracy: {best_accuracy:.4f}")
    print(f"Best epoch: {best_epoch}")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved labels: {LABELS_PATH}")

    # Evaluate TRANS only after selecting the best CIS checkpoint.
    evaluate(
        model,
        trans_loader,
        class_names,
        device,
        "Final TRANS validation"
    )

    print("\nBaseline model has not been overwritten.")


if __name__ == "__main__":
    main()
