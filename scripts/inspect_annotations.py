
import json
import os

path = r"C:\Capstone\Camera_Trap_Detection\dataset\CCT20\eccv_18_annotation_files\trans_test_annotations.json"

with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)

print("Top-level type:", type(data).__name__)

if isinstance(data, dict):
    print("Top-level keys:", list(data.keys()))

    for key, value in data.items():
        print(f"\nKey: {key}")
        print("Type:", type(value).__name__)

        if isinstance(value, list):
            print("Number of items:", len(value))
            if value:
                print("First item:")
                print(json.dumps(value[0], indent=2)[:3000])

        elif isinstance(value, dict):
            print("Sample:")
            print(json.dumps(value, indent=2)[:3000])

elif isinstance(data, list):
    print("Number of items:", len(data))
    if data:
        print("First item:")
        print(json.dumps(data[0], indent=2)[:3000])
