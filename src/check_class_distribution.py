from pathlib import Path
import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = PROJECT_DIR / "Dataaset" / "DeepGlobe" / "train"

IMAGE_SIZE = 256

CLASS_NAMES = [
    "Urban land",
    "Agriculture land",
    "Rangeland",
    "Forest land",
    "Water",
    "Barren land",
    "Unknown"
]

CLASS_COLORS = [
    (0, 255, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 255),
    (0, 0, 0)
]

pixel_counts = np.zeros(7, dtype=np.int64)
unknown_pixels = 0
processed_images = 0

mask_paths = sorted(TRAIN_DIR.glob("*_mask.png"))

print("Checking DeepGlobe mask distribution...")

for mask_path in mask_paths:

    mask = cv2.imread(str(mask_path))

    if mask is None:
        continue

    mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)

    mask = cv2.resize(
        mask,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_NEAREST
    )

    matched = np.zeros(mask.shape[:2], dtype=bool)

    for class_id, color in enumerate(CLASS_COLORS):

        pixels = np.all(mask == color, axis=-1)

        pixel_counts[class_id] += np.sum(pixels)
        matched |= pixels

    unknown_pixels += np.sum(~matched)
    processed_images += 1

print("\nImages processed:", processed_images)
print("\nCLASS DISTRIBUTION")

total_pixels = pixel_counts.sum() + unknown_pixels

for class_id, class_name in enumerate(CLASS_NAMES):

    percentage = (
        pixel_counts[class_id] / total_pixels
    ) * 100

    print(
        f"{class_name}: "
        f"{pixel_counts[class_id]} pixels "
        f"({percentage:.2f}%)"
    )

print("\nUnmapped pixels:", unknown_pixels)