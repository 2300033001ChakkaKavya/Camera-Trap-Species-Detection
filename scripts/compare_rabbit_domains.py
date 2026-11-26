
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image, ImageStat

ROOT = Path(r"C:\Capstone\Camera_Trap_Detection")

TRAIN_CSV = ROOT / "dataset/CCT20/processed/train_crops_padded/train_crops_manifest.csv"
TRANS_CSV = ROOT / "dataset/CCT20/processed/trans_val_crops/validation_crops_manifest.csv"

OUTPUT = ROOT / "reports/model_evaluation/rabbit_domain_comparison"
OUTPUT.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def find_column(df, candidates):
    columns = {str(c).lower().strip(): c for c in df.columns}
    for candidate in candidates:
        if candidate in columns:
            return columns[candidate]
    for name, original in columns.items():
        if any(candidate in name for candidate in candidates):
            return original
    return None

def resolve_image(value):
    if pd.isna(value):
        return None

    p = Path(str(value).strip().strip('"'))

    options = [p] if p.is_absolute() else [
        ROOT / p,
        ROOT / "dataset/CCT20/processed/train_crops_padded" / p,
        ROOT / "dataset/CCT20/processed/trans_val_crops" / p,
    ]

    for candidate in options:
        if candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTENSIONS:
            return candidate.resolve()

    return None

def inspect_manifest(csv_path, split):
    if not csv_path.exists():
        print(f"\nMISSING MANIFEST: {csv_path}")
        return None

    df = pd.read_csv(csv_path)
    print(f"\n{split} manifest columns: {list(df.columns)}")

    label_col = find_column(df, ["species", "label", "class_name", "class", "category"])
    path_col = find_column(
        df, ["crop_path", "image_path", "filepath", "file_path",
             "image", "filename", "path"]
    )

    if label_col is None or path_col is None:
        print("Could not identify label/path columns. Check the column names above.")
        return None

    labels = df[label_col].astype(str).str.strip().str.lower()
    rabbit = df[labels.isin(["rabbit", "rabbits", "hare"])].copy()

    print(f"{split} rabbit records: {len(rabbit)}")

    rows = []
    missing = 0

    for _, record in rabbit.iterrows():
        image_path = resolve_image(record[path_col])

        if image_path is None:
            missing += 1
            continue

        try:
            with Image.open(image_path) as image:
                rgb = image.convert("RGB")
                width, height = rgb.size
                gray = rgb.convert("L")
                brightness = float(ImageStat.Stat(gray).mean[0])
                gray_array = np.asarray(gray, dtype=np.float32)

                # Approximate sharpness: higher values often indicate more edges.
                # This is a proxy, not a definitive blur measurement.
                sharpness = float(
                    ((gray_array[2:, 1:-1] - gray_array[:-2, 1:-1]) ** 2).mean()
                    + ((gray_array[1:-1, 2:] - gray_array[1:-1, :-2]) ** 2).mean()
                ) if width > 2 and height > 2 else 0.0

            rows.append({
                "split": split,
                "label": "rabbit",
                "image_path": str(image_path),
                "width": width,
                "height": height,
                "pixels": width * height,
                "brightness_0_255": round(brightness, 2),
                "sharpness_proxy": round(sharpness, 2),
            })

        except Exception as exc:
            print(f"Could not read {image_path.name}: {exc}")

    print(f"{split} rabbit images measured: {len(rows)}")
    print(f"{split} unresolved image paths: {missing}")
    return rows

all_rows = []

for csv_path, split in [
    (TRAIN_CSV, "TRAIN"),
    (TRANS_CSV, "TRANS"),
]:
    result = inspect_manifest(csv_path, split)
    if result:
        all_rows.extend(result)

if not all_rows:
    print("\nNo images were measured. Check the printed manifest columns and paths.")
else:
    details = pd.DataFrame(all_rows)
    details.to_csv(OUTPUT / "rabbit_image_metrics.csv", index=False)

    summary = details.groupby("split").agg(
        measured_images=("image_path", "count"),
        mean_width=("width", "mean"),
        mean_height=("height", "mean"),
        median_pixels=("pixels", "median"),
        mean_brightness=("brightness_0_255", "mean"),
        median_brightness=("brightness_0_255", "median"),
        mean_sharpness_proxy=("sharpness_proxy", "mean"),
    ).round(2)

    summary.to_csv(OUTPUT / "rabbit_domain_summary.csv")

    print("\n===== RABBIT DOMAIN COMPARISON =====")
    print(summary.to_string())
    print(f"\nDetailed CSV: {OUTPUT / 'rabbit_image_metrics.csv'}")
    print(f"Summary CSV:  {OUTPUT / 'rabbit_domain_summary.csv'}")
