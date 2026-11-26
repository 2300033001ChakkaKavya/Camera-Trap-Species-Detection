
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

ANNOTATION_DIR = (
    PROJECT_DIR / "dataset" / "CCT20" /
    "eccv_18_annotation_files"
)

FILES = [
    "train_annotations.json",
    "cis_val_annotations.json",
    "cis_test_annotations.json",
    "trans_val_annotations.json",
    "trans_test_annotations.json",
]


def main():
    for filename in FILES:
        path = ANNOTATION_DIR / filename
        print("\n" + "=" * 55)
        print(filename)
        print("=" * 55)

        if not path.exists():
            print("FILE NOT FOUND:", path)
            continue

        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        print("Top-level type:", type(data).__name__)

        if isinstance(data, dict):
            print("Top-level keys:", list(data.keys()))

            for key, value in data.items():
                if isinstance(value, list):
                    print(f"{key}: {len(value)} records")

                    if value:
                        first = value[0]
                        if isinstance(first, dict):
                            print("  First record keys:",
                                  list(first.keys()))
                            print("  First record sample:",
                                  str(first)[:500])

                elif isinstance(value, dict):
                    print(f"{key}: dictionary with "
                          f"{len(value)} entries")

        elif isinstance(data, list):
            print("Record count:", len(data))

            if data:
                print("First record sample:",
                      str(data[0])[:500])


if __name__ == "__main__":
    main()
