import json
import os

json_path = r"C:\Capstone\Camera_Trap_Detection\output\o1_50_validation\filtering_results.json"

with open(json_path, "r") as f:
    results = json.load(f)

animal_confidences = []
animal_detection_counts = []

no_detection = 0
vehicle_images = 0
person_images = 0
animal_images = 0

low_confidence = []
multiple_animal_images = []

for result in results:

    status = result["status"]

    if status == "ANIMAL":
        animal_images += 1

    elif status == "VEHICLE":
        vehicle_images += 1

    elif status == "PERSON":
        person_images += 1

    elif status == "NO_DETECTION":
        no_detection += 1

    animal_count = 0

    for detection in result["detections"]:

        if detection["class"] == "animal":

            confidence = detection["confidence"]

            animal_confidences.append(confidence)
            animal_count += 1

            if confidence < 0.50:
                low_confidence.append({
                    "image": result["image"],
                    "confidence": confidence
                })

    if animal_count > 1:
        multiple_animal_images.append({
            "image": result["image"],
            "animal_count": animal_count
        })


print("======================================")
print("50-IMAGE RESULT ANALYSIS")
print("======================================")

print("\nTotal images:", len(results))

print("Animal images:", animal_images)
print("Vehicle images:", vehicle_images)
print("Person images:", person_images)
print("No detection:", no_detection)

print("\nTotal animal detections:", len(animal_confidences))

if animal_confidences:

    average = sum(animal_confidences) / len(animal_confidences)

    print(
        "Average animal confidence:",
        round(average, 4)
    )

    print(
        "Minimum animal confidence:",
        round(min(animal_confidences), 4)
    )

    print(
        "Maximum animal confidence:",
        round(max(animal_confidences), 4)
    )

print("\nAnimal detections below 0.50:",
      len(low_confidence))

print("Images with multiple animals:",
      len(multiple_animal_images))

print("\n--------------------------------------")
print("LOW-CONFIDENCE ANIMAL DETECTIONS")
print("--------------------------------------")

for item in low_confidence:
    print(
        item["image"],
        "->",
        round(item["confidence"], 4)
    )

print("\n--------------------------------------")
print("IMAGES WITH MULTIPLE ANIMALS")
print("--------------------------------------")

for item in multiple_animal_images:
    print(
        item["image"],
        "->",
        item["animal_count"],
        "animals"
    )

print("\n======================================")
print("ANALYSIS COMPLETED")
print("======================================")