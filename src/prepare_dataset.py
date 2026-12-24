from pathlib import Path

import cv2
import numpy as np

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "Dataset" / "DeepGlobe"
TRAIN_DIR = DATASET_DIR / "train"

IMAGE_SIZE = 256


def load_image_and_mask(image_path):
    """Load a satellite image and its matching segmentation mask."""

    mask_path = TRAIN_DIR / f"{image_path.stem.replace('_sat', '')}_mask.png"

    if not mask_path.exists():
        raise FileNotFoundError(f"Matching mask not found: {mask_path}")

    # Load satellite image
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(
        image, (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    # Load mask without changing its class colours
    mask = cv2.imread(str(mask_path))
    if mask is None:
        raise ValueError(f"Unable to read mask: {mask_path}")

    mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
    mask = cv2.resize(
        mask, (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_NEAREST
    )

    # Normalize image pixels to [0, 1]
    image = image.astype(np.float32) / 255.0

    return image, mask

def convert_mask_to_labels(mask):
    """Convert RGB land-cover masks into integer class labels."""

    color_to_class = {
        (0, 255, 255): 0,  # Urban land
        (255, 255, 0): 1,  # Agriculture land
        (255, 0, 255): 2,  # Rangeland
        (0, 255, 0): 3,    # Forest land
        (0, 0, 255): 4,    # Water
        (255, 255, 255): 5,  # Barren land
        (0, 0, 0): 6       # Unknown
    }

    labels = np.full(mask.shape[:2], 6, dtype=np.uint8)

    for color, class_id in color_to_class.items():
        matches = np.all(mask == color, axis=-1)
        labels[matches] = class_id

    return labels

def main():
    image_paths = sorted(TRAIN_DIR.glob("*_sat.jpg"))

    if not image_paths:
        print(f"No satellite images found in: {TRAIN_DIR}")
        return

    print(f"Training images found: {len(image_paths)}")

    for image_path in image_paths[:5]:
        image, mask = load_image_and_mask(image_path)

        labels = convert_mask_to_labels(mask)

        print(f"\nImage: {image_path.name}")
        print("Image shape:", image.shape)
        print("Mask shape:", mask.shape)
        print("Label shape:", labels.shape)
        print("Image range:", image.min(), "to", image.max())
        print("Class IDs found:", np.unique(labels))


if __name__ == "__main__":
    main()