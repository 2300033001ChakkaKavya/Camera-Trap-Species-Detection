from PytorchWildlife.models import detection as pw_detection
import os
import json
import cv2

dataset_folder = r"C:\Capstone\Camera_Trap_Detection\dataset\CCT20\eccv_18_all_images_sm"

results_path = r"C:\Capstone\Camera_Trap_Detection\output\o1_50_validation\filtering_results.json"

output_folder = r"C:\Capstone\Camera_Trap_Detection\output\o1_50_validation\low_confidence_images"

os.makedirs(output_folder, exist_ok=True)

# Load previous results
with open(results_path, "r") as f:
    results = json.load(f)

print("Finding low-confidence animal detections...")

count = 0

for result in results:

    image_name = result["image"]
    image_path = os.path.join(dataset_folder, image_name)

    image = cv2.imread(image_path)

    has_low_confidence = False

    for detection in result["detections"]:

        if detection["class"] == "animal":

            confidence = detection["confidence"]

            if confidence < 0.50:

                has_low_confidence = True

                box = detection["bounding_box"]

                x1, y1, x2, y2 = map(int, box)

                label = f"animal {confidence:.2f}"

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    3
                )

                cv2.putText(
                    image,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

    if has_low_confidence:

        count += 1

        output_path = os.path.join(
            output_folder,
            image_name
        )

        cv2.imwrite(output_path, image)

        print(
            f"[{count}] Saved:",
            image_name
        )

print("\n================================")
print("INSPECTION IMAGES CREATED")
print("================================")

print("Images created:", count)

print("\nFolder:")
print(output_folder)