from PytorchWildlife.models import detection as pw_detection

print("Loading MegaDetector...")

model = pw_detection.MegaDetectorV6(
    version="MDV6-yolov9-c"
)

print("\nMegaDetector loaded.")

print("\nSearching for class information...\n")

for name in dir(model):
    if "model" in name.lower() or "class" in name.lower() or "name" in name.lower():
        try:
            value = getattr(model, name)
            print(name, "=", value)
        except Exception:
            pass