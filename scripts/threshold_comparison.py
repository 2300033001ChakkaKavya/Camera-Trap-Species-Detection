import json
import os

INPUT_FILE = r"C:\Capstone\Camera_Trap_Detection\output\o1_50_validation\filtering_results.json"
OUTPUT_DIR = r"C:\Capstone\Camera_Trap_Detection\output\o1_50_validation"

with open(INPUT_FILE, "r") as f:
    results = json.load(f)

thresholds = [0.20, 0.30, 0.40, 0.50]

comparison = []

for threshold in thresholds:

    animal_detections = 0
    retained_animal_detections = 0
    removed_animal_detections = 0
    images_with_retained_animals = 0

    for item in results:

        retained_in_image = 0

        for detection in item.get("detections", []):

            if detection["class"] == "animal":

                animal_detections += 1

                if detection["confidence"] >= threshold:
                    retained_animal_detections += 1
                    retained_in_image += 1
                else:
                    removed_animal_detections += 1

        if retained_in_image > 0:
            images_with_retained_animals += 1

    comparison.append({
        "threshold": threshold,
        "total_animal_detections": animal_detections,
        "retained_animal_detections": retained_animal_detections,
        "removed_animal_detections": removed_animal_detections,
        "images_with_retained_animals": images_with_retained_animals
    })

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "threshold_comparison.json"
)

with open(OUTPUT_FILE, "w") as f:
    json.dump(comparison, f, indent=4)

print("Threshold comparison completed.")
print()

for row in comparison:
    print(
        f"Threshold: {row['threshold']:.2f} | "
        f"Retained animals: {row['retained_animal_detections']} | "
        f"Removed: {row['removed_animal_detections']} | "
        f"Images retained: {row['images_with_retained_animals']}"
    )

print()
print("Saved to:")
print(OUTPUT_FILE)