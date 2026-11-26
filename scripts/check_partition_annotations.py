
import json
from pathlib import Path
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parent.parent
ANNOTATION_DIR = (
    PROJECT_DIR / "dataset" / "CCT20" /
    "eccv_18_annotation_files"
)

FILES = [
    "train_annotations.json",
    "cis_val_annotations.json",
    "cis_test_annotations.json",
    "trans_val_annotations.json",
    "trans_test_annotations.json",
]


def main():
    for filename in FILES:
        path = ANNOTATION_DIR / filename

        print("\n" + "=" * 60)
        print(filename)
        print("=" * 60)

        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        categories = {
            item["id"]: item["name"]
            for item in data.get("categories", [])
        }

        images = data.get("images", [])
        annotations = data.get("annotations", [])

        image_ids = {str(img["id"]) for img in images}
        annotations_by_species = Counter()
        bbox_by_species = Counter()
        missing_bbox_by_species = Counter()

        for annotation in annotations:
            species = categories.get(
                annotation.get("category_id"),
                f"unknown_category_{annotation.get('category_id')}"
            )

            annotations_by_species[species] += 1

            bbox = annotation.get("bbox")
            if (
                isinstance(bbox, list)
                and len(bbox) == 4
                and bbox[2] > 0
                and bbox[3] > 0
            ):
                bbox_by_species[species] += 1
            else:
                missing_bbox_by_species[species] += 1

        annotation_image_ids = {
            str(annotation.get("image_id"))
            for annotation in annotations
        }

        print("Images:", len(images))
        print("Annotations:", len(annotations))
        print("Images referenced by annotations:",
              len(annotation_image_ids))
        print("Annotation image IDs absent from image list:",
              len(annotation_image_ids - image_ids))
        print("Annotations with valid bbox:",
              sum(bbox_by_species.values()))
        print("Annotations without valid bbox:",
              sum(missing_bbox_by_species.values()))

        print("\nSpecies annotation counts:")
        for species, count in sorted(annotations_by_species.items()):
            valid = bbox_by_species[species]
            missing = missing_bbox_by_species[species]
            print(
                f"  {species}: total={count}, "
                f"valid_bbox={valid}, missing_bbox={missing}"
            )


if __name__ == "__main__":
    main()
