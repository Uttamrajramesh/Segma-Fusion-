"""U-Net inference for SegmaFusion Lite.

The model predicts at 256 x 256. Pixel statistics are calculated on that
model output, while the visual mask and overlay are upscaled to the
original uploaded image size so the results page can show them at full
resolution.
"""

from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "segmafusion_unet_weighted_final.keras"

IMAGE_SIZE = 256

CLASS_NAMES = [
    "Urban land",
    "Agriculture land",
    "Rangeland",
    "Forest land",
    "Water",
    "Barren land",
    "Unknown",
]

CLASS_COLORS = np.array(
    [
        [0, 255, 255],    # Urban land — cyan
        [255, 255, 0],    # Agriculture land — yellow
        [255, 0, 255],    # Rangeland — magenta
        [0, 255, 0],      # Forest land — green
        [0, 0, 255],      # Water — blue
        [255, 255, 255],  # Barren land — white
        [0, 0, 0],        # Unknown — black
    ],
    dtype=np.uint8,
)


def load_trained_model():
    """Load the trained U-Net once per process."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def predict_image(image_path, model=None):
    """Predict land-cover classes for an uploaded satellite image."""

    image_path = Path(image_path)

    original = cv2.imread(str(image_path))

    if original is None:
        raise ValueError("Unable to read the uploaded image.")

    original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    original_height, original_width = original.shape[:2]

    resized = cv2.resize(
        original,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_LINEAR,
    )

    normalized = resized.astype(np.float32) / 255.0

    if model is None:
        model = load_trained_model()

    predictions = model.predict(
        np.expand_dims(normalized, axis=0),
        verbose=0,
    )

    if predictions.shape[-1] != len(CLASS_NAMES):
        raise ValueError(
            "The loaded model does not output the expected "
            f"{len(CLASS_NAMES)} land-cover classes."
        )

    class_map = np.argmax(predictions[0], axis=-1).astype(np.uint8)

    # Colour mask at model resolution, then upscale without blending colours.
    mask_small = CLASS_COLORS[class_map]
    segmentation_mask = cv2.resize(
        mask_small,
        (original_width, original_height),
        interpolation=cv2.INTER_NEAREST,
    )

    overlay = cv2.addWeighted(
        original,
        0.55,
        segmentation_mask,
        0.45,
        0,
    )

    total_pixels = int(class_map.size)
    statistics = {}
    class_counts = {}

    for class_id, class_name in enumerate(CLASS_NAMES):
        pixel_count = int(np.sum(class_map == class_id))
        class_counts[class_name] = pixel_count
        statistics[class_name] = round((pixel_count / total_pixels) * 100, 2)

    return {
        "original": original,
        "mask": segmentation_mask,
        "overlay": overlay,
        "statistics": statistics,
        "class_counts": class_counts,
        "total_pixels": total_pixels,
    }


if __name__ == "__main__":
    print("SegmaFusion prediction module ready.")
