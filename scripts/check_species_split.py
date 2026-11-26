
import csv
from pathlib import Path
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parent.parent

MANIFESTS = {
    "train": PROJECT_DIR / "dataset" / "CCT20" / "processed" / "train_crops_padded" / "train_crops_manifest.csv",
    "cis_val": PROJECT_DIR / "dataset" / "CCT20" / "processed" / "cis_val_crops" / "validation_crops_manifest.csv",
    "trans_val": PROJECT_DIR / "dataset" / "CCT20" / "processed" / "trans_val_crops" / "validation_crops_manifest.csv",
}


def load_manifest(path):
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")

    with path.open("r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    return rows


datasets = {}
image_sets = {}
species_counts = {}

for split, path in MANIFESTS.items():
    rows = load_manifest(path)
    datasets[split] = rows

    # Use original image names to check for overlap.
    image_sets[split] = {
        row["source_image"].strip().lower()
        for row in rows
        if row.get("source_image", "").strip()
    }

    species_counts[split] = Counter(
        row["species"].strip().lower()
        for row in rows
        if row.get("species", "").strip()
    )

    print(f"\n{split.upper()}")
    print(f"Total crops: {len(rows)}")
    print(f"Unique source images: {len(image_sets[split])}")
    print("Species counts:")

    for species, count in sorted(species_counts[split].items()):
        print(f"  {species}: {count}")


print("\n" + "=" * 50)
print("SOURCE IMAGE OVERLAP CHECK")
print("=" * 50)

for validation_split in ["cis_val", "trans_val"]:
    overlap = image_sets["train"] & image_sets[validation_split]

    print(f"\nTrain vs {validation_split}: {len(overlap)} overlapping source images")

    if overlap:
        print("Examples:")
        for image_name in sorted(overlap)[:10]:
            print(f"  {image_name}")
    else:
        print("No source-image overlap detected.")


print("\n" + "=" * 50)
print("CLASS IMBALANCE CHECK")
print("=" * 50)

for split, counts in species_counts.items():
    if counts:
        smallest = min(counts.values())
        largest = max(counts.values())

        print(f"\n{split}:")
        print(f"Smallest class: {smallest} crops")
        print(f"Largest class: {largest} crops")
        print(f"Largest/smallest ratio: {largest / smallest:.1f}x")
