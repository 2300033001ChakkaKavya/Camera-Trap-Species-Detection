
import csv
import json
import random
import copy
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import models, transforms


PROJECT_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_DIR / "dataset" / "CCT20" / "processed"

TRAIN_MANIFEST = (
    PROCESSED_DIR / "train_crops_padded" /
    "train_crops_manifest.csv"
)

CIS_MANIFEST = (
    PROCESSED_DIR / "cis_val_crops" /
    "validation_crops_manifest.csv"
)

TRANS_MANIFEST = (
    PROCESSED_DIR / "trans_val_crops" /
    "validation_crops_manifest.csv"
)

MODEL_DIR = PROJECT_DIR / "models"
MODEL_PATH = MODEL_DIR / "cct20_mobilenetv3_small.pth"
LABELS_PATH = MODEL_DIR / "species_labels.json"

IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.001
SEED = 42


random.seed(SEED)
torch.manual_seed(SEED)


class CropDataset(Dataset):
    def __init__(self, manifest_path, class_to_idx, training=False):
        self.rows = []

        with manifest_path.open(
            "r", newline="", encoding="utf-8-sig"
        ) as file:
            for row in csv.DictReader(file):
                if row["species"] in class_to_idx:
                    self.rows.append(row)

        self.class_to_idx = class_to_idx

        if training:
            self.transform = transforms.Compose([
                transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(
                    brightness=0.15,
                    contrast=0.15,
                    saturation=0.10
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

        label = self.class_to_idx[row["species"]]
        return image, label


def load_manifest(manifest_path):
    with manifest_path.open(
        "r", newline="", encoding="utf-8-sig"
    ) as file:
        return list(csv.DictReader(file))


def check_no_source_overlap(train_rows, validation_rows, name):
    train_sources = {
        row["source_image"] for row in train_rows
    }
    validation_sources = {
        row["source_image"] for row in validation_rows
    }

    overlap = train_sources & validation_sources

    if overlap:
        examples = sorted(overlap)[:5]
        raise ValueError(
            f"Source-image overlap with {name}: "
            f"{len(overlap)} images. Examples: {examples}"
        )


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

            total_correct += (predictions == labels).sum().item()
            total_samples += labels.size(0)

            for actual, predicted in zip(
                labels.cpu().tolist(),
                predictions.cpu().tolist()
            ):
                total_by_class[actual] += 1

                if actual == predicted:
                    correct_by_class[actual] += 1

    accuracy = (
        total_correct / total_samples if total_samples else 0
    )

    print(f"\n{title}")
    print("-" * 45)
    print(f"Overall accuracy: {accuracy:.4f}")
    print(f"Correct predictions: {total_correct}/{total_samples}")
    print("\nPer-species accuracy:")

    for index, species in enumerate(class_names):
        total = total_by_class[index]

        if total:
            score = correct_by_class[index] / total
            print(
                f"  {species}: {score:.4f} "
                f"({correct_by_class[index]}/{total})"
            )
        else:
            print(f"  {species}: no validation examples")

    return accuracy


def main():
    for path in [TRAIN_MANIFEST, CIS_MANIFEST, TRANS_MANIFEST]:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required manifest not found: {path}"
            )

    train_rows = load_manifest(TRAIN_MANIFEST)
    cis_rows = load_manifest(CIS_MANIFEST)
    trans_rows = load_manifest(TRANS_MANIFEST)

    # Prevent exact source images from appearing in both sets.
    check_no_source_overlap(train_rows, cis_rows, "cis validation")
    check_no_source_overlap(train_rows, trans_rows, "trans validation")

    class_names = sorted({
        row["species"] for row in train_rows
    })
    class_to_idx = {
        name: index for index, name in enumerate(class_names)
    }

    print("Training crops:", len(train_rows))
    print("Cis validation crops:", len(cis_rows))
    print("Trans validation crops:", len(trans_rows))
    print("Number of classes:", len(class_names))
    print("Classes:", class_names)

    train_counts = Counter(row["species"] for row in train_rows)
    print("\nTraining samples per species:")
    for species in class_names:
        print(f"  {species}: {train_counts[species]}")

    train_dataset = CropDataset(
        TRAIN_MANIFEST, class_to_idx, training=True
    )
    cis_dataset = CropDataset(
        CIS_MANIFEST, class_to_idx, training=False
    )
    trans_dataset = CropDataset(
        TRANS_MANIFEST, class_to_idx, training=False
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE,
        shuffle=True, num_workers=0
    )
    cis_loader = DataLoader(
        cis_dataset, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0
    )
    trans_loader = DataLoader(
        trans_dataset, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("\nTraining device:", device)

    # Download pretrained weights on the first run if needed.
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)

    input_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(
        input_features, len(class_names)
    )

    # Freeze pretrained feature extraction layers for this baseline.
    for parameter in model.features.parameters():
        parameter.requires_grad = False

    model = model.to(device)

    # Moderate class weighting to reduce domination by common classes.
    max_count = max(train_counts.values())
    class_weights = []

    for species in class_names:
        count = train_counts[species]
        weight = min((max_count / count) ** 0.5, 5.0)
        class_weights.append(weight)

    loss_weights = torch.tensor(
        class_weights, dtype=torch.float32, device=device
    )

    criterion = nn.CrossEntropyLoss(weight=loss_weights)

    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=LEARNING_RATE
    )

    best_accuracy = -1.0
    best_state = None

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)

        average_loss = running_loss / len(train_dataset)

        cis_accuracy = evaluate(
            model, cis_loader, class_names,
            device, f"Epoch {epoch + 1}: cis validation"
        )

        print(
            f"\nEpoch {epoch + 1}/{EPOCHS} "
            f"| Training loss: {average_loss:.4f} "
            f"| Cis accuracy: {cis_accuracy:.4f}"
        )

        if cis_accuracy > best_accuracy:
            best_accuracy = cis_accuracy
            best_state = copy.deepcopy(model.state_dict())

    if best_state is None:
        raise RuntimeError("Training did not produce a model.")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.load_state_dict(best_state)

    torch.save({
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "image_size": IMAGE_SIZE,
        "architecture": "mobilenet_v3_small",
    }, MODEL_PATH)

    with LABELS_PATH.open("w", encoding="utf-8") as file:
        json.dump(class_names, file, indent=2)

    print("\nBest cis validation accuracy:", best_accuracy)
    print("Saved model:", MODEL_PATH)
    print("Saved labels:", LABELS_PATH)

    # Evaluate trans validation once after selecting the best model.
    evaluate(
        model, trans_loader, class_names,
        device, "Final trans validation"
    )


if __name__ == "__main__":
    main()
