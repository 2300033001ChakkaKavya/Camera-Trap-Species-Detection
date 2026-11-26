from PytorchWildlife.models import detection as pw_detection
import cv2
import json
import os

image_path = r"C:\Capstone\Camera_Trap_Detection\dataset\CCT20\eccv_18_all_images_sm\5a0affad-23d2-11e8-a6a3-ec086b02610b.jpg"

output_folder = r"C:\Capstone\Camera_Trap_Detection\output\megadetector_test"
os.makedirs(output_folder, exist_ok=True)

print("Loading MegaDetector...")

model = pw_detection.MegaDetectorV6(version="MDV6-yolov9-c")

print("MegaDetector loaded successfully.")
print("Running detection...")

results = model.single_image_detection(image_path)

print("Detection completed.")

# Read original image
image = cv2.imread(image_path)

detections = results["detections"]

# Draw bounding boxes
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
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

# Save annotated image
annotated_path = os.path.join(
    output_folder,
    "image_with_detection.jpg"
)

cv2.imwrite(annotated_path, image)

# Save detection information
detection_data = {
    "image": image_path,
    "number_of_detections": len(detections.xyxy),
    "detections": []
}

for box, confidence, class_id in zip(
    detections.xyxy,
    detections.confidence,
    detections.class_id
):
    detection_data["detections"].append({
        "class": "animal",
        "confidence": float(confidence),
        "bounding_box": [float(x) for x in box]
    })

json_path = os.path.join(
    output_folder,
    "detection_result.json"
)

with open(json_path, "w") as f:
    json.dump(detection_data, f, indent=4)

print("\nResults saved successfully!")
print("Annotated image:", annotated_path)
print("JSON result:", json_path)