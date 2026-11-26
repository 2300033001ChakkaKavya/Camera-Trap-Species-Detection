
from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\Capstone\Camera_Trap_Detection")

FILES = {
    "TRAIN": ROOT / "dataset/CCT20/processed/train_crops_padded/train_crops_manifest.csv",
    "TRANS": ROOT / "dataset/CCT20/processed/trans_val_crops/validation_crops_manifest.csv",
}

for split, path in FILES.items():
    df = pd.read_csv(path)
    rabbit = df[df["species"].astype(str).str.lower().str.strip() == "rabbit"].copy()

    for col in ["bbox_width", "bbox_height"]:
        rabbit[col] = pd.to_numeric(rabbit[col], errors="coerce")

    rabbit["bbox_area"] = rabbit["bbox_width"] * rabbit["bbox_height"]
    print(f"\n{split} rabbit bounding boxes (pixels)")
    print("Images:", len(rabbit))
    print(rabbit[["bbox_width", "bbox_height", "bbox_area"]].describe().round(2))
