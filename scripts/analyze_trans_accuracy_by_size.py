
from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\Capstone\Camera_Trap_Detection")

PREDICTIONS_FILE = (
    ROOT / "reports" / "model_evaluation"
    / "balanced_trans_image_predictions.csv"
)

MANIFEST_FILE = (
    ROOT / "dataset" / "CCT20" / "processed"
    / "trans_val_crops" / "validation_crops_manifest.csv"
)

OUTPUT_FILE = (
    ROOT / "reports" / "model_evaluation"
    / "balanced_trans_accuracy_by_size.csv"
)

SIZE_LABELS = [
    "Smallest",
    "Small-Medium",
    "Medium-Large",
    "Largest"
]


def normalize_path(value):
    path = str(value).strip().replace("/", "\\").lower()
    prefix = str(ROOT).lower().replace("/", "\\") + "\\"

    if path.startswith(prefix):
        path = path[len(prefix):]

    return path


def main():
    if not PREDICTIONS_FILE.exists():
        print("Predictions file not found:", PREDICTIONS_FILE)
        return

    if not MANIFEST_FILE.exists():
        print("Manifest file not found:", MANIFEST_FILE)
        return

    predictions = pd.read_csv(PREDICTIONS_FILE)
    manifest = pd.read_csv(MANIFEST_FILE)

    predictions["path_key"] = predictions["image_path"].map(
        normalize_path
    )
    manifest["path_key"] = manifest["crop_path"].map(
        normalize_path
    )

    manifest["bbox_area"] = (
        manifest["bbox_width"] * manifest["bbox_height"]
    )

    data = predictions.merge(
        manifest[["path_key", "bbox_area"]],
        on="path_key",
        how="left",
        validate="many_to_one"
    )

    unmatched = data["bbox_area"].isna().sum()
    data = data.dropna(subset=["bbox_area"]).copy()

    print("Prediction records:", len(predictions))
    print("Matched records:", len(data))
    print("Unmatched records:", unmatched)

    if data.empty:
        print("No matching paths. Check the prediction and manifest files.")
        return

    data["correct"] = (
        data["correct"].astype(str).str.strip().str.lower()
        .isin(["true", "1", "yes"])
    )

    # Calculate crop-size quartiles separately for each species.
    data["size_rank"] = data.groupby(
        "actual_species"
    )["bbox_area"].rank(method="first", pct=True)

    data["size_group"] = pd.cut(
        data["size_rank"],
        bins=[0, 0.25, 0.50, 0.75, 1.0],
        labels=SIZE_LABELS,
        include_lowest=True
    )

    summary = (
        data.groupby(
            ["actual_species", "size_group"],
            observed=False
        )
        .agg(
            images=("correct", "size"),
            correct=("correct", "sum"),
            median_bbox_area=("bbox_area", "median")
        )
        .reset_index()
    )

    summary["accuracy_percent"] = (
        100 * summary["correct"] / summary["images"]
    )

    print("\nACCURACY BY SPECIES-SPECIFIC CROP SIZE")
    print(summary.to_string(index=False))

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_FILE, index=False)

    print("\nResults saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
