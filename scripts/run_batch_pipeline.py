
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
from PytorchWildlife.models import detection as pw_detection

from run_full_pipeline import (
    PROJECT_DIR,
    CLASSIFIER_PATH,
    DETECTION_THRESHOLD,
    ANIMAL_CLASS_ID,
    PERSON_CLASS_ID,
    VEHICLE_CLASS_ID,
    load_classifier,
    classify_animal,
)


OUTPUT_DIR = PROJECT_DIR / "output" / "batch_pipeline"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}


def process_image(
    image_path,
    detector,
    classifier,
    class_names,
    image_transform,
    threshold,
):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError("OpenCV could not read this image.")

    annotated = image.copy()
    height, width = image.shape[:2]

    results = detector.single_image_detection(str(image_path))
    detections = results["detections"]

    boxes = detections.xyxy
    confidences = detections.confidence
    class_ids = detections.class_id

    if class_ids is None:
        raise ValueError("MegaDetector returned no class IDs.")

    records = []
    species_counts = Counter()
    animal_count = 0
    classified_count = 0

    for box, confidence, class_id in zip(
        boxes, confidences, class_ids
    ):
        confidence = float(confidence)
        class_id = int(class_id)

        if confidence < threshold:
            continue

        x1, y1, x2, y2 = map(int, box)

        x1 = max(0, min(x1, width))
        x2 = max(0, min(x2, width))
        y1 = max(0, min(y1, height))
        y2 = max(0, min(y2, height))

        record = {
            "detector_class_id": class_id,
            "detector_confidence": confidence,
            "bounding_box_xyxy": [x1, y1, x2, y2],
            "species": None,
            "species_confidence": None,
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

            species, species_confidence = classify_animal(
                crop,
                classifier,
                class_names,
                image_transform,
            )

            record["species"] = species
            record["species_confidence"] = species_confidence
            record["classification_status"] = "classified"

            label = (
                f"{species} {species_confidence * 100:.1f}%"
            )
            color = (0, 255, 0)

            classified_count += 1
            species_counts[species] += 1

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
            annotated, (x1, y1), (x2, y2), color, 2
        )
        cv2.putText(
            annotated,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

        records.append(record)

    image_output = OUTPUT_DIR / f"{image_path.stem}_classified.jpg"
    json_output = OUTPUT_DIR / f"{image_path.stem}_results.json"

    if not cv2.imwrite(str(image_output), annotated):
        raise RuntimeError("Could not save annotated image.")

    result_data = {
        "source_image": str(image_path),
        "detector_model": "MDV6-yolov9-c",
        "classifier_model": CLASSIFIER_PATH.name,
        "detector_confidence_threshold": threshold,
        "total_retained_detections": len(records),
        "animal_detections": animal_count,
        "animals_classified": classified_count,
        "detections": records,
    }

    with json_output.open("w", encoding="utf-8") as file:
        json.dump(result_data, file, indent=4)

    return {
        "image": str(image_path),
        "status": "success",
        "animal_detections": animal_count,
        "animals_classified": classified_count,
        "species_counts": dict(species_counts),
        "annotated_image": str(image_output),
        "results_json": str(json_output),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Batch camera-trap detection and species classification."
    )
    parser.add_argument(
        "input_folder",
        help="Folder containing camera-trap images.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum images to process; use 0 for all images (default: 20).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DETECTION_THRESHOLD,
        help="Detector confidence threshold (default: 0.20).",
    )
    args = parser.parse_args()

    folder = Path(args.input_folder)
    if not folder.is_absolute():
        folder = PROJECT_DIR / folder

    if not folder.is_dir():
        raise NotADirectoryError(f"Input folder not found: {folder}")

    if args.limit < 0:
        parser.error("--limit must be 0 or greater.")

    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1.")

    images = sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if args.limit:
        images = images[:args.limit]

    if not images:
        print("No supported images found in:", folder)
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Images selected: {len(images)}")
    print("Loading MegaDetector once...")

    detector = pw_detection.MegaDetectorV6(
        version="MDV6-yolov9-c"
    )

    print("Loading species classifier once...")
    classifier, class_names, image_transform = load_classifier()

    summaries = []
    total_species_counts = Counter()
    total_animals = 0
    total_classified = 0
    failed = 0

    for index, image_path in enumerate(images, start=1):
        print(f"\n[{index}/{len(images)}] {image_path.name}")

        try:
            summary = process_image(
                image_path,
                detector,
                classifier,
                class_names,
                image_transform,
                args.threshold,
            )
            summaries.append(summary)
            total_animals += summary["animal_detections"]
            total_classified += summary["animals_classified"]
            total_species_counts.update(summary["species_counts"])

            print(
                f"Animals: {summary['animal_detections']} | "
                f"Classified: {summary['animals_classified']} | "
                f"Species: {summary['species_counts']}"
            )

        except Exception as error:
            failed += 1
            summaries.append({
                "image": str(image_path),
                "status": "failed",
                "error": str(error),
            })
            print("ERROR:", error)

    batch_summary = {
        "input_folder": str(folder),
        "detector_model": "MDV6-yolov9-c",
        "classifier_model": CLASSIFIER_PATH.name,
        "detector_confidence_threshold": args.threshold,
        "images_selected": len(images),
        "images_succeeded": len(images) - failed,
        "images_failed": failed,
        "animal_detections": total_animals,
        "animals_classified": total_classified,
        "species_counts": dict(total_species_counts),
        "image_results": summaries,
    }

    summary_path = OUTPUT_DIR / "batch_summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(batch_summary, file, indent=4)

    print("\n========== BATCH SUMMARY ==========")
    print("Images selected:", len(images))
    print("Images succeeded:", len(images) - failed)
    print("Images failed:", failed)
    print("Animal detections:", total_animals)
    print("Animals classified:", total_classified)
    print("Species counts:", dict(total_species_counts))
    print("Summary saved:", summary_path)
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
