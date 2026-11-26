from PytorchWildlife.models import detection as pw_detection
import os
import json

# Dataset folder
dataset_folder = r"C:\Capstone\Camera_Trap_Detection\dataset\CCT20\eccv_18_all_images_sm"

# Output folder
output_folder = r"C:\Capstone\Camera_Trap_Detection\output\o1_50_validation"

os.makedirs(output_folder, exist_ok=True)

print("Loading MegaDetector...")

model = pw_detection.MegaDetectorV6(
    version="MDV6-yolov9-c"
)

print("MegaDetector loaded successfully.\n")

# Get images
images = [
    f for f in os.listdir(dataset_folder)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

images.sort()

# Select first 50 images
images = images[:50]

print("Total images selected:", len(images))
print("\nStarting 50-image validation...\n")

results = []

animal_images = 0
person_images = 0
vehicle_images = 0
no_detection_images = 0

total_animal_detections = 0
total_person_detections = 0
total_vehicle_detections = 0

animal_confidences = []

for index, image_name in enumerate(images, start=1):

    image_path = os.path.join(dataset_folder, image_name)

    print(f"[{index}/50] Processing: {image_name}")

    detection_result = model.single_image_detection(image_path)

    detections = detection_result["detections"]

    detected_classes = []
    detections_data = []

    for box, confidence, class_id in zip(
        detections.xyxy,
        detections.confidence,
        detections.class_id
    ):

        class_id = int(class_id)
        confidence = float(confidence)

        if class_id == 0:
            class_name = "animal"
            total_animal_detections += 1
            animal_confidences.append(confidence)

        elif class_id == 1:
            class_name = "person"
            total_person_detections += 1

        elif class_id == 2:
            class_name = "vehicle"
            total_vehicle_detections += 1

        else:
            class_name = "unknown"

        detected_classes.append(class_name)

        detections_data.append({
            "class": class_name,
            "confidence": confidence,
            "bounding_box": [
                float(x) for x in box
            ]
        })

    # Determine image status
    if "animal" in detected_classes:
        status = "ANIMAL"
        animal_images += 1

    elif "person" in detected_classes:
        status = "PERSON"
        person_images += 1

    elif "vehicle" in detected_classes:
        status = "VEHICLE"
        vehicle_images += 1

    else:
        status = "NO_DETECTION"
        no_detection_images += 1

    results.append({
        "image": image_name,
        "status": status,
        "number_of_detections": len(detections_data),
        "detected_classes": detected_classes,
        "detections": detections_data
    })

    print("Status:", status)
    print("Detected:", detected_classes)
    print()


# Calculate confidence statistics
if animal_confidences:
    average_animal_confidence = (
        sum(animal_confidences) / len(animal_confidences)
    )
    minimum_animal_confidence = min(animal_confidences)
    maximum_animal_confidence = max(animal_confidences)
else:
    average_animal_confidence = 0
    minimum_animal_confidence = 0
    maximum_animal_confidence = 0


# Save detailed results
results_path = os.path.join(
    output_folder,
    "filtering_results.json"
)

with open(results_path, "w") as f:
    json.dump(results, f, indent=4)


# Save summary
summary = {
    "total_images": len(images),
    "animal_images": animal_images,
    "person_images": person_images,
    "vehicle_images": vehicle_images,
    "no_detection_images": no_detection_images,
    "total_animal_detections": total_animal_detections,
    "total_person_detections": total_person_detections,
    "total_vehicle_detections": total_vehicle_detections,
    "average_animal_confidence": average_animal_confidence,
    "minimum_animal_confidence": minimum_animal_confidence,
    "maximum_animal_confidence": maximum_animal_confidence
}

summary_path = os.path.join(
    output_folder,
    "filtering_summary.json"
)

with open(summary_path, "w") as f:
    json.dump(summary, f, indent=4)


# Final output
print("======================================")
print("50-IMAGE VALIDATION COMPLETED")
print("======================================")

print("Total images:", len(images))
print("Animal images:", animal_images)
print("Person images:", person_images)
print("Vehicle images:", vehicle_images)
print("No detection:", no_detection_images)

print("\nTotal animal detections:", total_animal_detections)

print(
    "Average animal confidence:",
    round(average_animal_confidence, 4)
)

print(
    "Minimum animal confidence:",
    round(minimum_animal_confidence, 4)
)

print(
    "Maximum animal confidence:",
    round(maximum_animal_confidence, 4)
)

print("\nResults saved to:")
print(results_path)

print("\nSummary saved to:")
print(summary_path)