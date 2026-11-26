from PytorchWildlife.models import detection as pw_detection
import os
import json
import cv2
import shutil

# Dataset folder
dataset_folder = r"C:\Capstone\Camera_Trap_Detection\dataset\CCT20\eccv_18_all_images_sm"

# Output folders
output_folder = r"C:\Capstone\Camera_Trap_Detection\output\o1_filtering_5_images"
animal_folder = os.path.join(output_folder, "animal_images")
filtered_folder = os.path.join(output_folder, "filtered_images")
annotated_folder = os.path.join(output_folder, "annotated_images")

os.makedirs(animal_folder, exist_ok=True)
os.makedirs(filtered_folder, exist_ok=True)
os.makedirs(annotated_folder, exist_ok=True)

print("Loading MegaDetector...")

model = pw_detection.MegaDetectorV6(
    version="MDV6-yolov9-c"
)

print("MegaDetector loaded successfully.\n")

# Get first 5 images
images = [
    f for f in os.listdir(dataset_folder)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

images.sort()
images = images[:5]

results = []

animal_count = 0
person_count = 0
vehicle_count = 0
no_detection_count = 0

print("Starting filtering...\n")

for index, image_name in enumerate(images, start=1):

    image_path = os.path.join(dataset_folder, image_name)

    print(f"[{index}/5] Processing: {image_name}")

    detection_result = model.single_image_detection(image_path)

    detections = detection_result["detections"]

    image_classes = []

    for class_id in detections.class_id:
        class_id = int(class_id)

        if class_id == 0:
            image_classes.append("animal")

        elif class_id == 1:
            image_classes.append("person")

        elif class_id == 2:
            image_classes.append("vehicle")

    # Determine image status
    if "animal" in image_classes:
        status = "ANIMAL"
        animal_count += 1

        destination = os.path.join(animal_folder, image_name)
        shutil.copy2(image_path, destination)

    elif "person" in image_classes:
        status = "PERSON"
        person_count += 1

        destination = os.path.join(filtered_folder, image_name)
        shutil.copy2(image_path, destination)

    elif "vehicle" in image_classes:
        status = "VEHICLE"
        vehicle_count += 1

        destination = os.path.join(filtered_folder, image_name)
        shutil.copy2(image_path, destination)

    else:
        status = "NO_DETECTION"
        no_detection_count += 1

        destination = os.path.join(filtered_folder, image_name)
        shutil.copy2(image_path, destination)

    # Draw bounding boxes
    image = cv2.imread(image_path)

    for box, confidence, class_id in zip(
        detections.xyxy,
        detections.confidence,
        detections.class_id
    ):

        x1, y1, x2, y2 = map(int, box)

        class_id = int(class_id)

        if class_id == 0:
            label = f"animal {confidence:.2f}"

        elif class_id == 1:
            label = f"person {confidence:.2f}"

        elif class_id == 2:
            label = f"vehicle {confidence:.2f}"

        else:
            label = f"unknown {confidence:.2f}"

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    annotated_path = os.path.join(
        annotated_folder,
        image_name
    )

    cv2.imwrite(annotated_path, image)

    results.append({
        "image": image_name,
        "status": status,
        "detected_classes": image_classes,
        "number_of_detections": len(detections.xyxy)
    })

    print("Status:", status)
    print("Detected classes:", image_classes)
    print()

# Save JSON
json_path = os.path.join(
    output_folder,
    "filtering_results.json"
)

with open(json_path, "w") as f:
    json.dump(results, f, indent=4)

# Summary
summary = {
    "total_images": len(images),
    "animal_images": animal_count,
    "person_images": person_count,
    "vehicle_images": vehicle_count,
    "no_detection_images": no_detection_count
}

summary_path = os.path.join(
    output_folder,
    "filtering_summary.json"
)

with open(summary_path, "w") as f:
    json.dump(summary, f, indent=4)

print("================================")
print("5-IMAGE FILTERING COMPLETED")
print("================================")

print("Total images:", len(images))
print("Animal images:", animal_count)
print("Person images:", person_count)
print("Vehicle images:", vehicle_count)
print("No detection:", no_detection_count)

print("\nOutput folder:")
print(output_folder)