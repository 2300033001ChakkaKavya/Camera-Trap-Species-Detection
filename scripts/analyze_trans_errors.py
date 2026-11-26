
import pandas as pd
from pathlib import Path

project_dir = Path(__file__).resolve().parent.parent

csv_path = (
    project_dir
    / "reports"
    / "model_evaluation"
    / "balanced_trans_misclassified_images.csv"
)

df = pd.read_csv(csv_path)

print("Total misclassified images:", len(df))

print("\nMost frequent actual-to-predicted errors:")
errors = (
    df.groupby(["actual_species", "predicted_species"])
    .size()
    .reset_index(name="error_count")
    .sort_values("error_count", ascending=False)
)

print(errors.head(20).to_string(index=False))

print("\nMost frequently misclassified actual species:")
species_errors = (
    df.groupby("actual_species")
    .size()
    .reset_index(name="misclassified_count")
    .sort_values("misclassified_count", ascending=False)
)

print(species_errors.to_string(index=False))

output_path = (
    project_dir
    / "reports"
    / "model_evaluation"
    / "balanced_trans_top_errors.csv"
)

errors.to_csv(output_path, index=False)
print("\nFull error analysis saved to:", output_path)
