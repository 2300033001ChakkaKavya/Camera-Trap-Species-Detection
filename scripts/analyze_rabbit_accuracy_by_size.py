
from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\Capstone\Camera_Trap_Detection")

PREDICTIONS_FILE = (
    ROOT / "reports" / "model_evaluation"
    / "rabbit_error_inspection" / "trans_rabbit_predictions.csv"
)

MANIFEST_FILE = (
    ROOT / "dataset" / "CCT20" / "processed"
    / "trans_val_crops" / "validation_crops_manifest.csv"
)

OUTPUT_FILE = (
    ROOT / "reports" / "model_evaluation"
    / "rabbit_error_inspection" / "rabbit_accuracy_by_size.csv"
)


def normalize_path(value):
    return str(value).replace("/", "\\").strip().lower()


def main():
    predictions = pd.read_csv(PREDICTIONS_FILE)
    manifest = pd.read_csv(MANIFEST_FILE)

    predictions = predictions[
        predictions["actual_species"].str.lower() == "rabbit"
    ].copy()

    manifest = manifest[
        manifest["species"].str.lower() == "rabbit"
    ].copy()

    predictions["path_key"] = predictions["crop_path"].map(
        normalize_path
    )
    manifest["path_key"] = manifest["crop_path"].map(
        normalize_path
    )

    manifest["bbox_area"] = (
        manifest["bbox_width"] * manifest["bbox_height"]
    )

    data = predictions.merge(
        manifest[["path_key", "bbox_width", "bbox_height", "bbox_area"]],
        on="path_key",
        how="left"
    )

    data["correct"] = data["correct"].astype(str).str.lower().eq("true")
    data = data.dropna(subset=["bbox_area"])

    if data.empty:
        print("ERROR: No matching rabbit crops were found.")
        print("Check whether crop_path values match in both CSV files.")
        return

    data["size_group"] = pd.qcut(
        data["bbox_area"].rank(method="first"),
        q=4,
        labels=["Smallest", "Small-Medium", "Medium-Large", "Largest"]
    )

    print("\nRABBIT ACCURACY BY CROP SIZE")
    print("-" * 65)

    for group in ["Smallest", "Small-Medium", "Medium-Large", "Largest"]:
        subset = data[data["size_group"] == group]
        total = len(subset)
        correct = int(subset["correct"].sum())
        accuracy = correct / total * 100 if total else 0

        print(
            f"{group:15} | "
            f"Images: {total:2} | "
            f"Correct: {correct:2} | "
            f"Accuracy: {accuracy:6.2f}% | "
            f"Median bbox area: {subset['bbox_area'].median():.0f}"
        )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_FILE, index=False)

    print("\nMatched rabbit images:", len(data))
    print("Results saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
