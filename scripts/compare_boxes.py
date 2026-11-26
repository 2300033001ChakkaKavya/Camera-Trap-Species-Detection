
import cv2

image_path = (
    r"C:\Capstone\Camera_Trap_Detection\dataset\CCT20"
    r"\eccv_18_all_images_sm"
    r"\5858bf5d-23d2-11e8-a6a3-ec086b02610b.jpg"
)

img = cv2.imread(image_path)

if img is None:
    raise FileNotFoundError(image_path)

# Ground truth: x, y, width, height
x, y, w, h = 1039.36, 560.64, 304.64, 261.12
cv2.rectangle(
    img, (round(x), round(y)),
    (round(x + w), round(y + h)), (0, 0, 255), 3
)
cv2.putText(img, "Ground Truth: Raccoon",
            (round(x), round(y) - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

# Detector: x1, y1, x2, y2
x1, y1, x2, y2 = 527, 289, 629, 404
cv2.rectangle(
    img, (x1, y1), (x2, y2), (0, 255, 0), 3
)
cv2.putText(img, "Detector",
            (x1, max(y1 - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

output = r"C:\Capstone\Camera_Trap_Detection\output\box_comparison.jpg"
cv2.imwrite(output, img)
print("Saved comparison:", output)
