
from pathlib import Path

import pandas as pd
from PIL import Image, ImageStat
import matplotlib.pyplot as plt

ROOT = Path(r"C:\Capstone\Camera_Trap_Detection")

TRAIN_CSV = ROOT / "dataset/CCT20/processed/train_crops_padded/train_crops_manifest.csv"
TRANS_CSV = ROOT / "dataset/CCT20/processed/trans_val_crops/validation_crops_manifest.csv"

OUTPUT = ROOT / "reports/model_evaluation/bobcat_domain_comparison"
OUTPUT.mkdir(parents=True, exist_ok=True)

def find_column(df, candidates):
    for name in candidates:
        if name in df.columns:
            return name
    return None

def inspect_images(csv_path, split_name):
    df = pd.read_csv(csv_path)

    print(f"\n{split_name} columns:", list(df.columns))

    label_col = find_column(
        df, ["species", "label", "class_name", "category", "class"]
    )
    path_col = find_column(
        df, ["crop_path", "image_path", "filepath", "file_path", "path", "image"]
    )

    if label_col is None or path_col is None:
        raise ValueError(
            f"Could not identify label/path columns in {csv_path}. "
            "Check the printed column names."
        )

    bobcats = df[
        df[label_col].astype(str).str.strip().str.lower() == "bobcat"
    ].copy()

    rows = []

    for _, record in bobcats.iterrows():
        image_path = Path(str(record[path_col]))

        if not image_path.is_absolute():
            image_path = ROOT / image_path

        if not image_path.exists():
            matches = list(ROOT.rglob(image_path.name))
            if matches:
                image_path = matches[0]
            else:
                continue

        try:
            with Image.open(image_path) as img:
                rgb = img.convert("RGB")
                width, height = rgb.size
                brightness = sum(ImageStat.Stat(rgb).mean) / 3

                rows.append({
                    "split": split_name,
                    "image_path": str(image_path),
                    "width": width,
                    "height": height,
                    "aspect_ratio": width / height if height else 0,
                    "brightness": brightness,
                    "file_size_kb": image_path.stat().st_size / 1024,
                })
        except Exception as exc:
            print("Skipped:", image_path.name, "-", exc)

    result = pd.DataFrame(rows)
    print(f"{split_name}: inspected {len(result)} bobcat images")
    return result

train = inspect_images(TRAIN_CSV, "TRAIN")
trans = inspect_images(TRANS_CSV, "TRANS")

if train.empty or trans.empty:
    raise RuntimeError(
        "No bobcat images were inspected. Check the CSV column names and paths."
    )

combined = pd.concat([train, trans], ignore_index=True)
combined.to_csv(OUTPUT / "bobcat_image_statistics.csv", index=False)

metrics = ["width", "height", "aspect_ratio", "brightness", "file_size_kb"]

summary = combined.groupby("split")[metrics].agg(["count", "mean", "median", "std"])
summary.to_csv(OUTPUT / "bobcat_domain_summary.csv")

print("\n=== TRAIN vs TRANS BOBCAT SUMMARY ===")
print(summary.round(2).to_string())

# Draw a balanced random sample of up to 12 images from each split.
sample_size = min(12, len(train), len(trans))
train_sample = train.sample(sample_size, random_state=42)
trans_sample = trans.sample(sample_size, random_state=42)

fig, axes = plt.subplots(2, sample_size, figsize=(sample_size * 2, 5))
fig.suptitle("Training Bobcats (top) vs TRANS Bobcats (bottom)")

for row_index, sample in enumerate([train_sample, trans_sample]):
    for col_index, (_, item) in enumerate(sample.iterrows()):
        ax = axes[row_index, col_index] if sample_size > 1 else axes[row_index]
        with Image.open(item["image_path"]) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(
            f'{item["width"]}x{item["height"]}\n'
            f'Bright: {item["brightness"]:.0f}',
            fontsize=8
        )
        ax.axis("off")

plt.tight_layout()
sheet_path = OUTPUT / "bobcat_train_vs_trans_contact_sheet.jpg"
plt.savefig(sheet_path, dpi=150, bbox_inches="tight")
plt.close()

print("\nReports saved to:", OUTPUT)
print("Contact sheet:", sheet_path)
