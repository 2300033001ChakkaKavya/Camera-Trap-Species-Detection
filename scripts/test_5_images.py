from PytorchWildlife.models import detection as pw_detection
import cv2
import json
import os

# Dataset folder
dataset_folder = r"C:\Capstone\Camera_Trap_Detection\dataset\CCT20\eccv_18_all_images_sm"

# Output folder
output_folder = r"C:\Capstone\Camera_Trap_Detection\output\megadetector_5_images"
os.makedirs(output_folder, exist_ok=True)

print("Loading MegaDetector...")

model = pw_detection.MegaDetectorV6(
    version="MDV6-yolov9-c"
)

print("MegaDetector loaded successfully.\n")

# Get JPG images
images = [
    file for file in os.listdir(dataset_folder)
    if file.lower().endswith((".jpg", ".jpeg", ".png"))
]

# Select first 5 images
images = sorted(images)[:5]

print("Images selected for testing:")
for image in images:
    print(image)

all_results = []

for index, image_name in enumerate(images, start=1):

    image_path = os.path.join(dataset_folder, image_name)

    print(f"\n[{index}/5] Processing: {image_name}")

    results = model.single_image_detection(image_path)

    detections = results["detections"]

    print(f"Detected objects: {len(detections.xyxy)}")

    image = cv2.imread(image_path)

    image_results = {
        "image": image_name,
        "number_of_detections": len(detections.xyxy),
        "detections": []
    }

    for box, confidence, class_id in zip(
        detections.xyxy,
        detections.confidence,
        detections.class_id
    ):

        x1, y1, x2, y2 = map(int, box)

        label = f"animal {confidence:.2f}"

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

        image_results["detections"].append({
            "class": "animal",
            "confidence": float(confidence),
            "bounding_box": [
                float(x1),
                float(y1),
                float(x2),
                float(y2)
            ]
        })

    # Save annotated image
    output_image = os.path.join(
        output_folder,
        f"{index}_{image_name}"
    )

    cv2.imwrite(output_image, image)

    all_results.append(image_results)


# Save all results to JSON
json_path = os.path.join(
    output_folder,
    "five_image_results.json"
)

with open(json_path, "w") as file:
    json.dump(all_results, file, indent=4)


print("\n================================")
print("5-IMAGE TEST COMPLETED")
print("================================")
print("Output folder:")
print(output_folder)
print("\nJSON result:")
print(json_path)