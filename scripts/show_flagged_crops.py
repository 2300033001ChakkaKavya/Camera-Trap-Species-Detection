
import csv
from pathlib import Path
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parent.parent

REPORT = (
    PROJECT_DIR
    / "dataset" / "CCT20" / "processed"
    / "train_crops_padded" / "crop_quality_report.csv"
)

with REPORT.open("r", newline="", encoding="utf-8-sig") as file:
    rows = list(csv.DictReader(file))

flagged = [
    row for row in rows
    if row.get("review_flags", "").strip()
]

print("Total flagged crops:", len(flagged))
print("\nFlag counts:")

counts = Counter()
for row in flagged:
    for flag in row["review_flags"].split(";"):
        flag = flag.strip()
        if flag:
            counts[flag] += 1

for flag, count in counts.most_common():
    print(f"{flag}: {count}")

print("\nFlagged crop details:")
for row in flagged[:30]:
    print(
        f'{row["species"]:10} '
        f'{row["width"]:>4}x{row["height"]:<4} '
        f'AR={row["aspect_ratio"]:>5} '
        f'{row["review_flags"]} '
        f'{row["crop_path"]}'
    )
