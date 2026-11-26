
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_DIR / "reports" / "model_evaluation"

INPUT_FILE = REPORT_DIR / "balanced_trans_image_predictions.csv"
OUTPUT_FILE = REPORT_DIR / "balanced_trans_per_species_metrics.csv"

if not INPUT_FILE.exists():
    print("CSV file not found:")
    print(INPUT_FILE)
    print("\nCheck the filename inside reports/model_evaluation.")
    raise SystemExit(1)

df = pd.read_csv(INPUT_FILE)

print("Columns found:", df.columns.tolist())

# Adjust column names if necessary
actual_col = next(
    (c for c in df.columns if c.lower() in ["actual_species", "actual"]),
    None
)
predicted_col = next(
    (c for c in df.columns if c.lower() in ["predicted_species", "predicted"]),
    None
)

if actual_col is None or predicted_col is None:
    print("Could not identify actual and predicted species columns.")
    print("Please check the column names printed above.")
    raise SystemExit(1)

df["correct"] = (
    df[actual_col].astype(str).str.lower()
    == df[predicted_col].astype(str).str.lower()
)

rows = []

for species, group in df.groupby(actual_col):
    total = len(group)
    correct = int(group["correct"].sum())

    rows.append({
        "species": species,
        "total_images": total,
        "correct_predictions": correct,
        "incorrect_predictions": total - correct,
        "accuracy": round(correct / total, 4) if total else 0
    })

result = pd.DataFrame(rows)
result = result.sort_values("accuracy", ascending=True)
result.to_csv(OUTPUT_FILE, index=False)

print("\nPer-species metrics:")
print(result.to_string(index=False))
print("\nSaved report to:")
print(OUTPUT_FILE)
