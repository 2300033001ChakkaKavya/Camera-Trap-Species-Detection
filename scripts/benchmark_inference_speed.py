
import csv
import time
import statistics
from pathlib import Path

import numpy as np
import torch

import evaluate_species_models as evaluation


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

MANIFEST = (
    PROJECT_DIR / "dataset" / "CCT20" / "processed"
    / "cis_val_crops" / "validation_crops_manifest.csv"
)

REPORT_DIR = PROJECT_DIR / "reports" / "model_evaluation"

NUMBER_OF_IMAGES = 100
WARMUP_IMAGES = 10


# --------------------------------------------------
# DEVICE SYNCHRONIZATION
# --------------------------------------------------

def synchronize():

    if evaluation.DEVICE.type == "cuda":
        torch.cuda.synchronize()


# --------------------------------------------------
# CALCULATE METRICS
# --------------------------------------------------

def calculate_metrics(times):

    average = statistics.mean(times)
    median = statistics.median(times)
    p95 = float(np.percentile(times, 95))

    return {
        "average_ms": average * 1000,
        "median_ms": median * 1000,
        "p95_ms": p95 * 1000,
        "images_per_second": 1 / average,
    }


# --------------------------------------------------
# BENCHMARK ONE MODEL
# --------------------------------------------------

def benchmark_model(model_info, indices):

    model, class_names = evaluation.load_model(model_info)

    dataset = evaluation.CropDataset(
        MANIFEST,
        class_names,
        model_info
    )

    # Load the same selected images for each model.
    images = [
        dataset[index][0]
        for index in indices
    ]

    # --------------------------------------------------
    # A. MODEL-ONLY INFERENCE TIME
    # Preprocessing is excluded.
    # --------------------------------------------------

    inference_times = []

    with torch.inference_mode():

        # Warm-up
        for image in images[:WARMUP_IMAGES]:

            batch = image.unsqueeze(0).to(evaluation.DEVICE)

            output = model(batch)

            synchronize()

            del output, batch

        # Actual measurement
        for image in images:

            batch = image.unsqueeze(0)

            synchronize()
            start = time.perf_counter()

            batch = batch.to(evaluation.DEVICE)
            output = model(batch)

            synchronize()
            end = time.perf_counter()

            inference_times.append(end - start)

            del output, batch

    # --------------------------------------------------
    # B. END-TO-END TIME
    # Includes image loading, preprocessing and inference.
    # --------------------------------------------------

    pipeline_times = []

    with torch.inference_mode():

        # Warm-up
        for index in indices[:WARMUP_IMAGES]:

            image, _, _, _ = dataset[index]

            batch = image.unsqueeze(0).to(evaluation.DEVICE)

            output = model(batch)

            synchronize()

            del output, batch

        # Actual measurement
        for index in indices:

            synchronize()
            start = time.perf_counter()

            image, _, _, _ = dataset[index]

            batch = image.unsqueeze(0).to(evaluation.DEVICE)

            output = model(batch)

            synchronize()
            end = time.perf_counter()

            pipeline_times.append(end - start)

            del output, batch

    inference_metrics = calculate_metrics(inference_times)
    pipeline_metrics = calculate_metrics(pipeline_times)

    print("\n" + "=" * 55)
    print(f"MODEL: {model_info['name']}")
    print("=" * 55)

    print("\nModel-only inference:")
    print(f"Average: {inference_metrics['average_ms']:.2f} ms")
    print(f"Median:  {inference_metrics['median_ms']:.2f} ms")
    print(f"P95:     {inference_metrics['p95_ms']:.2f} ms")
    print(f"Speed:   {inference_metrics['images_per_second']:.2f} images/sec")

    print("\nEnd-to-end processing:")
    print(f"Average: {pipeline_metrics['average_ms']:.2f} ms")
    print(f"Median:  {pipeline_metrics['median_ms']:.2f} ms")
    print(f"P95:     {pipeline_metrics['p95_ms']:.2f} ms")
    print(f"Speed:   {pipeline_metrics['images_per_second']:.2f} images/sec")

    result = {
        "model": model_info["name"],
        "image_size": model_info["image_size"],
        "number_of_images": len(indices),
        "device": str(evaluation.DEVICE),

        "inference_average_ms": inference_metrics["average_ms"],
        "inference_median_ms": inference_metrics["median_ms"],
        "inference_p95_ms": inference_metrics["p95_ms"],
        "inference_images_per_second": inference_metrics["images_per_second"],

        "pipeline_average_ms": pipeline_metrics["average_ms"],
        "pipeline_median_ms": pipeline_metrics["median_ms"],
        "pipeline_p95_ms": pipeline_metrics["p95_ms"],
        "pipeline_images_per_second": pipeline_metrics["images_per_second"],
    }

    del model
    del dataset
    del images

    if evaluation.DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    return result


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Load manifest once to determine available samples.
    with MANIFEST.open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        rows = list(csv.DictReader(file))

    if len(rows) < NUMBER_OF_IMAGES:
        raise ValueError(
            f"Only {len(rows)} images available. "
            f"Need at least {NUMBER_OF_IMAGES}."
        )

    # Select the same evenly spaced samples for every model.
    indices = np.linspace(
        0,
        len(rows) - 1,
        NUMBER_OF_IMAGES,
        dtype=int
    ).tolist()

    print("=" * 55)
    print("MODEL INFERENCE SPEED BENCHMARK")
    print("=" * 55)

    print(f"Device: {evaluation.DEVICE}")
    print(f"Images: {NUMBER_OF_IMAGES}")
    print(f"Warm-up images: {WARMUP_IMAGES}")
    print("Batch size: 1")
    print("Training: Not performed")
    print("Checkpoints: Read-only")

    results = []

    for model_info in evaluation.MODELS_TO_EVALUATE:

        result = benchmark_model(
            model_info,
            indices
        )

        results.append(result)

    output_path = REPORT_DIR / "inference_speed_comparison.csv"

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 55)
    print("BENCHMARK COMPLETED")
    print("=" * 55)

    print(f"Models tested: {len(results)}")
    print(f"Results saved to:\n{output_path}")


if __name__ == "__main__":
    main()
