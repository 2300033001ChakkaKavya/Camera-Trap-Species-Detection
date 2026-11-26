
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from PytorchWildlife.models import detection as pw_detection


PROJECT_DIR = Path(__file__).resolve().parent.parent

CLASSIFIER_PATH = (
    PROJECT_DIR
    / "models"
    / "cct20_mobilenetv3_small_improved.pth"
)

OUTPUT_DIR = PROJECT_DIR / "output" / "full_pipeline"

DETECTION_THRESHOLD = 0.20
NMS_IOU_THRESHOLD = 0.50
TOP_K = 5

ANIMAL_CLASS_ID = 0
PERSON_CLASS_ID = 1
VEHICLE_CLASS_ID = 2

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp"
}


def to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()

    return np.asarray(value)


def load_classifier():
    if not CLASSIFIER_PATH.is_file():
        raise FileNotFoundError(
            f"Classifier checkpoint not found: {CLASSIFIER_PATH}"
        )

    checkpoint = torch.load(
        CLASSIFIER_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    class_names = checkpoint["class_names"]
    image_size = checkpoint.get("image_size", 224)

    model = models.mobilenet_v3_small(weights=None)

    model.classifier[3] = nn.Linear(
        model.classifier[3].in_features,
        len(class_names)
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    image_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    print("\nSpecies classifier loaded.", flush=True)
    print("Checkpoint:", CLASSIFIER_PATH, flush=True)
    print("Architecture: MobileNetV3-Small", flush=True)
    print("Input size:", image_size, flush=True)
    print("Number of species:", len(class_names), flush=True)
    print("Device:", DEVICE, flush=True)

    return model, class_names, image_transform


def classify_animal(crop, model, class_names, image_transform):
    rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_crop)

    input_tensor = image_transform(pil_image).unsqueeze(0)
    input_tensor = input_tensor.to(DEVICE)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    top_count = min(TOP_K, len(class_names))

    top_probs, top_indices = torch.topk(
        probabilities, top_count
    )

    top_predictions = []

    for prob, idx in zip(top_probs, top_indices):
        top_predictions.append({
            "species": class_names[idx.item()],
            "confidence": float(prob.item())
        })

    return (
        top_predictions[0]["species"],
        top_predictions[0]["confidence"],
        top_predictions
    )


def boxes_are_nearby(box_a, box_b):
    """
    Geometry-based heuristic for adjacent fragments.
    Nearby boxes are not necessarily the same animal.
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    aw = max(1.0, ax2 - ax1)
    ah = max(1.0, ay2 - ay1)
    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)

    vertical_overlap = max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )

    horizontal_overlap = max(
        0.0, min(ax2, bx2) - max(ax1, bx1)
    )

    vertical_ratio = vertical_overlap / min(ah, bh)
    horizontal_ratio = horizontal_overlap / min(aw, bw)

    horizontal_gap = max(
        0.0, max(ax1, bx1) - min(ax2, bx2)
    )

    vertical_gap = max(
        0.0, max(ay1, by1) - min(ay2, by2)
    )

    gap_limit = 0.08 * min(aw, ah, bw, bh)

    side_by_side = (
        vertical_ratio >= 0.70
        and horizontal_gap <= gap_limit
    )

    stacked = (
        horizontal_ratio >= 0.70
        and vertical_gap <= gap_limit
    )

    return side_by_side or stacked


def remove_duplicate_boxes(
    boxes,
    confidences,
    class_ids,
    threshold=DETECTION_THRESHOLD,
    merge_nearby=False
):
    boxes = to_numpy(boxes).reshape(-1, 4).astype(float)
    confidences = to_numpy(confidences).reshape(-1)
    class_ids = to_numpy(class_ids).reshape(-1)

    if not (
        len(boxes) == len(confidences) == len(class_ids)
    ):
        raise ValueError(
            "Boxes, confidences, and class IDs have different lengths."
        )

    candidates = []

    for detector_class in np.unique(class_ids):
        class_indices = [
            i for i, cls in enumerate(class_ids)
            if cls == detector_class
            and confidences[i] >= threshold
        ]

        if not class_indices:
            continue

        nms_boxes = []
        nms_scores = []

        for i in class_indices:
            x1, y1, x2, y2 = boxes[i]

            nms_boxes.append([
                int(x1),
                int(y1),
                max(0, int(x2 - x1)),
                max(0, int(y2 - y1))
            ])

            nms_scores.append(float(confidences[i]))

        kept = cv2.dnn.NMSBoxes(
            nms_boxes,
            nms_scores,
            threshold,
            NMS_IOU_THRESHOLD
        )

        if len(kept) == 0:
            continue

        for local_index in np.asarray(kept).flatten():
            original_index = class_indices[int(local_index)]

            candidates.append({
                "box": boxes[original_index].copy(),
                "confidence": float(confidences[original_index]),
                "class_id": int(class_ids[original_index]),
                "source_indices": [int(original_index)]
            })

    if not merge_nearby or len(candidates) < 2:
        return sorted(
            candidates,
            key=lambda item: min(item["source_indices"])
        )

    candidates.sort(
        key=lambda item: item["confidence"],
        reverse=True
    )

    merged = []

    for candidate in candidates:
        current = {
            "box": candidate["box"].copy(),
            "confidence": candidate["confidence"],
            "class_id": candidate["class_id"],
            "source_indices": list(candidate["source_indices"])
        }

        while True:
            match_index = None

            for index, existing in enumerate(merged):
                if existing["class_id"] != current["class_id"]:
                    continue

                if boxes_are_nearby(
                    existing["box"], current["box"]
                ):
                    match_index = index
                    break

            if match_index is None:
                break

            existing = merged.pop(match_index)

            current["box"] = np.array([
                min(existing["box"][0], current["box"][0]),
                min(existing["box"][1], current["box"][1]),
                max(existing["box"][2], current["box"][2]),
                max(existing["box"][3], current["box"][3])
            ], dtype=float)

            current["confidence"] = max(
                existing["confidence"],
                current["confidence"]
            )

            current["source_indices"].extend(
                existing["source_indices"]
            )

        merged.append(current)

    return sorted(
        merged,
        key=lambda item: min(item["source_indices"])
    )


def process_image(
    image_path,
    detector,
    classifier,
    class_names,
    image_transform,
    output_dir,
    threshold=DETECTION_THRESHOLD,
    merge_nearby=False
):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"OpenCV could not read image: {image_path}"
        )

    annotated_image = image.copy()
    image_height, image_width = image.shape[:2]

    print("Running MegaDetector...", flush=True)

    results = detector.single_image_detection(str(image_path))

    print("MegaDetector finished.", flush=True)

    detections = results["detections"]

    boxes_np = to_numpy(detections.xyxy).reshape(-1, 4)
    confidences_np = to_numpy(detections.confidence).reshape(-1)

    if detections.class_id is None:
        raise ValueError("MegaDetector returned no class IDs.")

    class_ids_np = to_numpy(detections.class_id).reshape(-1)

    if not (
        len(boxes_np) == len(confidences_np) == len(class_ids_np)
    ):
        raise ValueError(
            "Detection boxes, confidence scores, and class IDs differ."
        )

    print("Filtering detections...", flush=True)

    selected_detections = remove_duplicate_boxes(
        boxes_np,
        confidences_np,
        class_ids_np,
        threshold=threshold,
        merge_nearby=merge_nearby
    )

    records = []
    animal_count = 0
    classified_count = 0

    for output_index, detection in enumerate(selected_detections):
        x1, y1, x2, y2 = map(
            int, np.round(detection["box"])
        )

        confidence = float(detection["confidence"])
        class_id = int(detection["class_id"])

        x1 = max(0, min(x1, image_width))
        x2 = max(0, min(x2, image_width))
        y1 = max(0, min(y1, image_height))
        y2 = max(0, min(y2, image_height))

        record = {
            "detector_class_id": class_id,
            "detector_confidence": confidence,
            "bounding_box_xyxy": [x1, y1, x2, y2],
            "source_detection_indices": detection["source_indices"],
            "boxes_merged": len(detection["source_indices"]) > 1,
            "species": None,
            "species_confidence": None,
            "top_species_predictions": []
        }

        if class_id == ANIMAL_CLASS_ID:
            animal_count += 1

            if x2 <= x1 or y2 <= y1:
                record["classification_status"] = "invalid_crop"
                records.append(record)
                continue

            crop = image[y1:y2, x1:x2]

            if crop.size == 0:
                record["classification_status"] = "empty_crop"
                records.append(record)
                continue

            crop_path = (
                output_dir
                / f"{image_path.stem}_animal_crop_{output_index}.jpg"
            )

            if not cv2.imwrite(str(crop_path), crop):
                raise RuntimeError(
                    f"Could not save crop: {crop_path}"
                )

            print("Classifying detected animal...", flush=True)

            species, species_confidence, top_predictions = (
                classify_animal(
                    crop,
                    classifier,
                    class_names,
                    image_transform
                )
            )

            record["species"] = species
            record["species_confidence"] = species_confidence
            record["top_species_predictions"] = top_predictions
            record["animal_crop_path"] = str(crop_path)
            record["classification_status"] = "classified"

            label = (
                f"{species} {species_confidence * 100:.1f}%"
            )
            color = (0, 255, 0)
            classified_count += 1

        elif class_id == PERSON_CLASS_ID:
            label = f"Person {confidence * 100:.1f}%"
            color = (255, 0, 0)
            record["classification_status"] = "not_applicable"

        elif class_id == VEHICLE_CLASS_ID:
            label = f"Vehicle {confidence * 100:.1f}%"
            color = (0, 165, 255)
            record["classification_status"] = "not_applicable"

        else:
            label = f"Unknown class {class_id}"
            color = (255, 255, 0)
            record["classification_status"] = "unknown_detector_class"

        cv2.rectangle(
            annotated_image,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        cv2.putText(
            annotated_image,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

        records.append(record)

    image_output = (
        output_dir / f"{image_path.stem}_classified.jpg"
    )

    json_output = (
        output_dir / f"{image_path.stem}_results.json"
    )

    if not cv2.imwrite(str(image_output), annotated_image):
        raise RuntimeError(
            f"Could not save annotated image: {image_output}"
        )

    result_data = {
        "source_image": str(image_path),
        "detector_model": "MDV6-yolov9-c",
        "classifier_model": CLASSIFIER_PATH.name,
        "detector_confidence_threshold": threshold,
        "nms_iou_threshold": NMS_IOU_THRESHOLD,
        "nearby_box_merging_enabled": merge_nearby,
        "detections_before_nms": len(boxes_np),
        "total_retained_detections": len(records),
        "animal_detections": animal_count,
        "animals_classified": classified_count,
        "detections": records
    }

    with json_output.open("w", encoding="utf-8") as file:
        json.dump(result_data, file, indent=4)

    return {
        "image": str(image_path),
        "status": "success",
        "animal_detections": animal_count,
        "animals_classified": classified_count,
        "annotated_image": str(image_output),
        "results_json": str(json_output)
    }


def find_images(input_path, limit):
    if input_path.is_file():
        images = (
            [input_path]
            if input_path.suffix.lower() in IMAGE_EXTENSIONS
            else []
        )

    elif input_path.is_dir():
        # Search through every nested directory.
        images = sorted(
            (
                path for path in input_path.rglob("*")
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            ),
            key=lambda path: str(path).lower()
        )

    else:
        raise FileNotFoundError(
            f"Input image or folder not found: {input_path}"
        )

    if limit > 0:
        images = images[:limit]

    return images


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run MegaDetector V6 and MobileNetV3-Small "
            "on an image or a folder of camera-trap images."
        )
    )

    parser.add_argument(
        "input_path",
        help="Path to an image or folder of images."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum number of images. Use 0 for all images."
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=DETECTION_THRESHOLD,
        help="Detector confidence threshold."
    )

    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional output directory."
    )

    parser.add_argument(
        "--merge-nearby",
        action="store_true",
        help="Merge adjacent same-class boxes; use cautiously."
    )

    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit must be 0 or greater.")

    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1.")

    input_path = Path(args.input_path)

    if not input_path.is_absolute():
        input_path = PROJECT_DIR / input_path

    input_path = input_path.resolve()

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else OUTPUT_DIR
    )

    if not output_dir.is_absolute():
        output_dir = PROJECT_DIR / output_dir

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 55, flush=True)
    print("CAMERA-TRAP SPECIES DETECTION PIPELINE", flush=True)
    print("=" * 55, flush=True)
    print("Input path:", input_path, flush=True)
    print("Output path:", output_dir, flush=True)
    print("Device:", DEVICE, flush=True)

    try:
        images = find_images(input_path, args.limit)
    except Exception as error:
        error_summary = {
            "input_path": str(input_path),
            "images_selected": 0,
            "images_succeeded": 0,
            "images_failed": 0,
            "image_results": [],
            "error": str(error)
        }

        summary_path = output_dir / "batch_summary.json"

        with summary_path.open("w", encoding="utf-8") as file:
            json.dump(error_summary, file, indent=4)

        print("ERROR:", error, file=sys.stderr, flush=True)
        print("Summary saved:", summary_path, flush=True)
        raise

    print("Images selected:", len(images), flush=True)

    if not images:
        error_message = (
            f"No supported images found in {input_path}. "
            "Supported formats: "
            + ", ".join(sorted(IMAGE_EXTENSIONS))
        )

        error_summary = {
            "input_path": str(input_path),
            "images_selected": 0,
            "images_succeeded": 0,
            "images_failed": 0,
            "image_results": [],
            "error": error_message
        }

        summary_path = output_dir / "batch_summary.json"

        with summary_path.open("w", encoding="utf-8") as file:
            json.dump(error_summary, file, indent=4)

        print("ERROR:", error_message, file=sys.stderr, flush=True)
        print("Summary saved:", summary_path, flush=True)

        raise FileNotFoundError(error_message)

    print("Nearby box merging:", args.merge_nearby, flush=True)
    print("Loading MegaDetector V6...", flush=True)

    detector = pw_detection.MegaDetectorV6(
        version="MDV6-yolov9-c"
    )

    print("Loading species classifier...", flush=True)

    classifier, class_names, image_transform = load_classifier()

    summaries = []
    failed = 0

    for index, image_path in enumerate(images, start=1):
        print(
            f"\n[{index}/{len(images)}] {image_path}",
            flush=True
        )

        try:
            summary = process_image(
                image_path,
                detector,
                classifier,
                class_names,
                image_transform,
                output_dir,
                threshold=args.threshold,
                merge_nearby=args.merge_nearby
            )

            summaries.append(summary)

            print(
                "Animal detections:",
                summary["animal_detections"],
                flush=True
            )

            print(
                "Animals classified:",
                summary["animals_classified"],
                flush=True
            )

            print(
                "Annotated image:",
                summary["annotated_image"],
                flush=True
            )

        except Exception as error:
            failed += 1

            summaries.append({
                "image": str(image_path),
                "status": "failed",
                "error": str(error)
            })

            print(
                f"ERROR processing {image_path}: {error}",
                file=sys.stderr,
                flush=True
            )

    batch_summary = {
        "input_path": str(input_path),
        "detector_model": "MDV6-yolov9-c",
        "classifier_model": CLASSIFIER_PATH.name,
        "detector_confidence_threshold": args.threshold,
        "nearby_box_merging_enabled": args.merge_nearby,
        "images_selected": len(images),
        "images_succeeded": len(images) - failed,
        "images_failed": failed,
        "image_results": summaries
    }

    summary_path = output_dir / "batch_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(batch_summary, file, indent=4)

    print("\n========== PIPELINE SUMMARY ==========", flush=True)
    print("Images selected:", len(images), flush=True)
    print("Images succeeded:", len(images) - failed, flush=True)
    print("Images failed:", failed, flush=True)
    print("Summary saved:", summary_path, flush=True)
    print("Output folder:", output_dir, flush=True)

    if failed == len(images):
        raise RuntimeError(
            "All images failed during processing. "
            "Check the error messages and batch_summary.json."
        )


if __name__ == "__main__":
    main()
